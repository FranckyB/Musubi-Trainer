"""Qwen3-VL image captions.

4B and 8B caption with the text-encoder file already set for training when one
is on disk. The public Instruct checkpoint is only downloaded when it is not.
"""
from __future__ import annotations

from pathlib import Path
import logging
import time
from typing import Any

from .common import empty_cuda_cache, model_ref, with_trigger
from .qwen_files import find_text_encoder
from .qwen_profiles import resolve_instruction

MODELS = {
    "qwen3-vl-4b": ("Qwen/Qwen3-VL-4B-Instruct", "Qwen3-VL-4B-Instruct"),
    "qwen3-vl-8b": ("Qwen/Qwen3-VL-8B-Instruct", "Qwen3-VL-8B-Instruct"),
}

_TEXT = {
    "attention_bias": False,
    "attention_dropout": 0.0,
    "bos_token_id": 151643,
    "eos_token_id": 151645,
    "head_dim": 128,
    "hidden_act": "silu",
    "initializer_range": 0.02,
    "max_position_embeddings": 262144,
    "model_type": "qwen3_vl_text",
    "num_hidden_layers": 36,
    "rms_norm_eps": 1e-06,
    "rope_scaling": {"mrope_interleaved": True, "mrope_section": [24, 20, 20], "rope_type": "default"},
    "rope_theta": 5000000,
    "use_cache": True,
    "vocab_size": 151936,
}
_VISION = {
    "hidden_act": "gelu_pytorch_tanh",
    "in_channels": 3,
    "initializer_range": 0.02,
    "model_type": "qwen3_vl",
    "num_position_embeddings": 2304,
    "patch_size": 16,
    "spatial_merge_size": 2,
    "temporal_patch_size": 2,
}
CONFIGS = {
    "qwen3-vl-4b": {
        "architectures": ["Qwen3VLForConditionalGeneration"],
        "image_token_id": 151655,
        "model_type": "qwen3_vl",
        "text_config": {
            **_TEXT,
            "hidden_size": 2560,
            "intermediate_size": 9728,
            "num_attention_heads": 32,
            "num_key_value_heads": 8,
            "tie_word_embeddings": True,
        },
        "tie_word_embeddings": True,
        "video_token_id": 151656,
        "vision_config": {
            **_VISION,
            "deepstack_visual_indexes": [5, 11, 17],
            "depth": 24,
            "hidden_size": 1024,
            "intermediate_size": 4096,
            "num_heads": 16,
            "out_hidden_size": 2560,
        },
        "vision_end_token_id": 151653,
        "vision_start_token_id": 151652,
    },
    "qwen3-vl-8b": {
        "architectures": ["Qwen3VLForConditionalGeneration"],
        "image_token_id": 151655,
        "model_type": "qwen3_vl",
        "text_config": {
            **_TEXT,
            "hidden_size": 4096,
            "intermediate_size": 12288,
            "num_attention_heads": 32,
            "num_key_value_heads": 8,
            "tie_word_embeddings": False,
        },
        "tie_word_embeddings": False,
        "video_token_id": 151656,
        "vision_config": {
            **_VISION,
            "deepstack_visual_indexes": [8, 16, 24],
            "depth": 27,
            "hidden_size": 1152,
            "intermediate_size": 4304,
            "num_heads": 16,
            "out_hidden_size": 4096,
        },
        "vision_end_token_id": 151653,
        "vision_start_token_id": 151652,
    },
}
# Qwen3-VL's preprocessor keeps a picture up to 16,777,216 pixels (longest_edge in
# preprocessor_config.json). A 16 MP frame is about 16,000 vision tokens after the
# 32x32 merge, and every generated word attends over that whole sequence. Fizgig
# downscales to 1 megapixel first, which lands near 1,000 vision tokens. That cap
# is what makes a caption take seconds instead of minutes. The model is already
# kept loaded between pictures; attention here is already SDPA.
CAPTION_MEGAPIXELS = 1.0
_VISION_PIXELS = 1024 * 1024

_loaded: dict[str, Any] = {"ref": "", "model": None, "processor": None}
_logger = logging.getLogger(__name__)


def _processor_source(repo_id: str) -> str:
    folder = Path.home() / ".cache" / "huggingface" / "hub" / f"models--{repo_id.replace('/', '--')}" / "snapshots"
    if folder.is_dir():
        for snapshot in folder.iterdir():
            if (snapshot / "preprocessor_config.json").is_file() and (snapshot / "tokenizer_config.json").is_file():
                return str(snapshot)
    sibling = "Qwen/Qwen3-VL-4B-Instruct"
    if repo_id != sibling:
        other = _processor_source(sibling)
        if other != sibling:
            return other
    return repo_id


def base_model_id(model_id: str) -> str:
    return model_id.removesuffix("-convrot") if model_id.endswith("-convrot") else model_id


def _load_local(model_id: str, path: Path) -> Any:
    import torch
    from accelerate import init_empty_weights
    from transformers import Qwen3VLConfig, Qwen3VLForConditionalGeneration

    from .qwen_files import load_state_dict

    config = Qwen3VLConfig.from_dict(CONFIGS[base_model_id(model_id)])
    with init_empty_weights():
        model = Qwen3VLForConditionalGeneration._from_config(config)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    _logger.info("Loading %s: converting local weights on %s", model_id, device)
    info = model.load_state_dict(load_state_dict(path, device=device), strict=False, assign=True)
    model.tie_weights()
    missing = [key for key in info.missing_keys if key != "lm_head.weight"]
    if missing or info.unexpected_keys:
        raise RuntimeError(
            f"{path.name} does not match {model_id}: missing={missing[:8]}, unexpected={list(info.unexpected_keys)[:8]}"
        )
    dtype = torch.bfloat16 if device == "cuda" else torch.float32
    return model.to(device=device, dtype=dtype).eval()


def _load(model_id: str) -> tuple[Any, Any]:
    base_id = base_model_id(model_id)
    repo_id, folder_name = MODELS[base_id]
    weights = find_text_encoder(model_id)
    if model_id.endswith("-convrot") and weights is None:
        raise RuntimeError(f"No converted Qwen3-VL { '8B' if base_id.endswith('8b') else '4B' } text encoder is on disk.")
    ref = str(weights) if weights is not None else model_ref(repo_id, folder_name)
    if _loaded["model"] is not None and _loaded["ref"] == ref:
        return _loaded["model"], _loaded["processor"]
    if _loaded["model"] is not None:
        unload_model()

    import torch
    from transformers import AutoProcessor

    started = time.perf_counter()
    processor = AutoProcessor.from_pretrained(_processor_source(repo_id))
    if weights is not None:
        model = _load_local(model_id, weights)
    else:
        try:
            from transformers import Qwen3VLForConditionalGeneration as Model
        except ImportError:
            from transformers import AutoModelForImageTextToText as Model
        if torch.cuda.is_available():
            model = Model.from_pretrained(ref, torch_dtype=torch.bfloat16, device_map="auto").eval()
        else:
            model = Model.from_pretrained(ref, torch_dtype=torch.float32).eval()
    _loaded.update(ref=ref, model=model, processor=processor)
    placement = getattr(model, "hf_device_map", None) or {"model": str(model.device)}
    _logger.warning("%s loaded in %.1fs; placement: %s", model_id, time.perf_counter() - started, placement)
    if any(str(device) in {"cpu", "disk"} for device in placement.values()):
        _logger.warning("%s has CPU/disk placement; caption generation may be slow.", model_id)
    return model, processor


def unload_model() -> None:
    model = _loaded.get("model")
    _loaded.update(ref="", model=None, processor=None)
    if model is not None:
        del model
    empty_cuda_cache()


def cap_image(image: Any, megapixels: float = CAPTION_MEGAPIXELS) -> Any:
    """RGB, and downscale so the pixel area is at most ``megapixels`` (never upscale)."""
    from PIL import Image

    image = image.convert("RGB")
    cap = int(megapixels * 1024 * 1024)
    width, height = image.size
    if width * height > cap and width > 0 and height > 0:
        scale = (cap / (width * height)) ** 0.5
        image = image.resize((max(1, round(width * scale)), max(1, round(height * scale))), Image.Resampling.LANCZOS)
    return image


def limit_vision_pixels(processor: Any, pixels: int = _VISION_PIXELS) -> None:
    """Keep the processor from expanding a picture back toward its 16 MP default."""
    image_processor = getattr(processor, "image_processor", None)
    size = getattr(image_processor, "size", None)
    if not isinstance(size, dict):
        return
    updated = dict(size)
    updated["longest_edge"] = pixels
    short = int(updated.get("shortest_edge") or 0)
    if short > pixels:
        updated["shortest_edge"] = pixels
    image_processor.size = updated


def _strip_preamble(text: str) -> str:
    """Drop a leading 'This image shows…'. The instruction asks; 4B still writes one."""
    import re

    pattern = re.compile(
        r"^\s*(?:"
        r"(?:in|within)\s+th(?:is|e)\s+(?:image|photo|photograph|picture|shot)\s*,?\s*|"
        r"th(?:is|e)\s+(?:image|photo|photograph|picture|shot)\s+"
        r"(?:shows?|depicts?|features?|captures?|presents?|displays?|is\s+of)\s+|"
        r"here\s+(?:is|we\s+see)\s+|"
        r"we\s+see\s+|"
        r"the\s+(?:image|photo)\s+is\s+a\s+"
        r")",
        re.IGNORECASE,
    )
    out = text
    for _ in range(3):
        stripped = pattern.sub("", out, count=1)
        if stripped == out:
            break
        out = stripped
    out = out.strip()
    return out if out else text.strip()


def caption_file(
    model_id: str,
    image_path: Path,
    task: str,
    trigger: str = "",
    max_tokens: int = 120,
    instruction: str = "",
    concept: str = "",
) -> str:
    if base_model_id(model_id) not in MODELS:
        raise ValueError(f"Unknown Qwen3-VL model {model_id}")
    # Resolve before any weight load so an unknown profile cannot start a download.
    prompt = resolve_instruction(task, instruction, concept)

    from PIL import Image
    import torch

    started = time.perf_counter()
    model, processor = _load(model_id)
    loaded_at = time.perf_counter()
    limit_vision_pixels(processor)
    with Image.open(image_path) as opened:
        source_size = opened.size
        image = cap_image(opened)
        messages = [{
            "role": "user",
            "content": [
                {"type": "image", "image": image},
                {"type": "text", "text": prompt},
            ],
        }]
        inputs = processor.apply_chat_template(
            messages, tokenize=True, add_generation_prompt=True, return_dict=True, return_tensors="pt"
        )
        inputs = inputs.to(model.device)
        prepared_at = time.perf_counter()
        with torch.inference_mode():
            generated = model.generate(
                **inputs, max_new_tokens=max(16, min(1024, int(max_tokens))), do_sample=False, use_cache=True
            )
        trimmed = generated[:, inputs["input_ids"].shape[1]:]
        text = processor.batch_decode(trimmed, skip_special_tokens=True, clean_up_tokenization_spaces=False)[0]
    text = _strip_preamble(" ".join(str(text).split()))
    _logger.warning(
        "%s caption timing: image %sx%s -> %sx%s (%.2f MP cap), load %.2fs, preprocess %.2fs, "
        "generate/decode %.2fs; input tokens %s, output tokens %s",
        model_id, source_size[0], source_size[1], image.size[0], image.size[1], CAPTION_MEGAPIXELS,
        loaded_at - started, prepared_at - loaded_at, time.perf_counter() - prepared_at,
        inputs["input_ids"].shape[1], trimmed.shape[1],
    )
    return with_trigger(text, trigger)
