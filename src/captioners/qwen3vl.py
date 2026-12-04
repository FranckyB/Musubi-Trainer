"""Qwen3-VL image captions.

4B and 8B caption with the text-encoder file already set for training when one
is on disk. The public Instruct checkpoint is only downloaded when it is not.
"""
from __future__ import annotations

from pathlib import Path
from typing import Any

from .common import empty_cuda_cache, model_ref, with_trigger
from .qwen_files import find_text_encoder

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
TASKS = {
    "Detailed": "Write a detailed description for this image.",
    "Short": "Write a short caption for this image.",
}

_loaded: dict[str, Any] = {"ref": "", "model": None, "processor": None}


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


def _load_local(model_id: str, path: Path) -> Any:
    import torch
    from accelerate import init_empty_weights
    from transformers import Qwen3VLConfig, Qwen3VLForConditionalGeneration

    from .qwen_files import load_state_dict

    config = Qwen3VLConfig.from_dict(CONFIGS[model_id])
    with init_empty_weights():
        model = Qwen3VLForConditionalGeneration._from_config(config)
    info = model.load_state_dict(load_state_dict(path), strict=False, assign=True)
    model.tie_weights()
    missing = [key for key in info.missing_keys if key != "lm_head.weight"]
    if missing or info.unexpected_keys:
        raise RuntimeError(
            f"{path.name} does not match {model_id}: missing={missing[:8]}, unexpected={list(info.unexpected_keys)[:8]}"
        )
    device = "cuda" if torch.cuda.is_available() else "cpu"
    dtype = torch.bfloat16 if device == "cuda" else torch.float32
    return model.to(device=device, dtype=dtype).eval()


def _load(model_id: str) -> tuple[Any, Any]:
    repo_id, folder_name = MODELS[model_id]
    weights = find_text_encoder(model_id)
    ref = str(weights) if weights is not None else model_ref(repo_id, folder_name)
    if _loaded["model"] is not None and _loaded["ref"] == ref:
        return _loaded["model"], _loaded["processor"]
    if _loaded["model"] is not None:
        unload_model()

    import torch
    from transformers import AutoProcessor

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
    return model, processor


def unload_model() -> None:
    model = _loaded.get("model")
    _loaded.update(ref="", model=None, processor=None)
    if model is not None:
        del model
    empty_cuda_cache()


def caption_file(model_id: str, image_path: Path, task: str, trigger: str = "", max_tokens: int = 120) -> str:
    pair = MODELS.get(model_id)
    instruction = TASKS.get(task)
    if pair is None:
        raise ValueError(f"Unknown Qwen3-VL model {model_id}")
    if not instruction:
        raise ValueError(f"Unknown Qwen3-VL task {task}")

    from PIL import Image

    model, processor = _load(model_id)
    with Image.open(image_path) as opened:
        image = opened.convert("RGB")
        messages = [{
            "role": "user",
            "content": [
                {"type": "image", "image": image},
                {"type": "text", "text": instruction},
            ],
        }]
        inputs = processor.apply_chat_template(
            messages, tokenize=True, add_generation_prompt=True, return_dict=True, return_tensors="pt"
        )
        inputs = inputs.to(model.device)
        generated = model.generate(
            **inputs, max_new_tokens=max(16, min(1024, int(max_tokens))), do_sample=False
        )
        trimmed = generated[:, inputs["input_ids"].shape[1]:]
        text = processor.batch_decode(trimmed, skip_special_tokens=True, clean_up_tokenization_spaces=False)[0]
    return with_trigger(str(text).strip(), trigger)
