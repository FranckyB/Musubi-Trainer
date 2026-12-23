"""Qwen3.5-9B captions from the text encoder set in Preferences.

MOSS-Image stores the full Qwen3.5-9B checkpoint, vision tower included, as
``qwen3.5_9b_bf16`` or ``qwen3.5_9b_int8_convrot``. Captioning loads that file.
The tokenizer still comes from the public Qwen3.5-9B repo, because a Comfy
file has no tokenizer of its own.
"""
from __future__ import annotations

from pathlib import Path
import logging
import time
from typing import Any

from .common import release_loaded
from .qwen_files import find_text_encoder
from .qwen3vl import _generate

REPO_ID = "Qwen/Qwen3.5-9B"
MODEL_ID = "qwen3.5-9b"
_LAYERS = ("linear_attention", "linear_attention", "linear_attention", "full_attention") * 8
CONFIG = {
    "architectures": ["Qwen3_5ForConditionalGeneration"],
    "image_token_id": 248056,
    "model_type": "qwen3_5",
    "text_config": {
        "attention_bias": False,
        "attention_dropout": 0.0,
        "attn_output_gate": True,
        "eos_token_id": 248044,
        "full_attention_interval": 4,
        "head_dim": 256,
        "hidden_act": "silu",
        "hidden_size": 4096,
        "initializer_range": 0.02,
        "intermediate_size": 12288,
        "layer_types": list(_LAYERS),
        "linear_conv_kernel_dim": 4,
        "linear_key_head_dim": 128,
        "linear_num_key_heads": 16,
        "linear_num_value_heads": 32,
        "linear_value_head_dim": 128,
        "max_position_embeddings": 262144,
        "mlp_only_layers": [],
        "model_type": "qwen3_5_text",
        "mtp_num_hidden_layers": 1,
        "mtp_use_dedicated_embeddings": False,
        "num_attention_heads": 16,
        "num_hidden_layers": 32,
        "num_key_value_heads": 4,
        "rms_norm_eps": 1e-06,
        "use_cache": True,
        "vocab_size": 248320,
        "rope_parameters": {
            "mrope_interleaved": True,
            "mrope_section": [11, 11, 10],
            "rope_type": "default",
            "rope_theta": 10000000,
            "partial_rotary_factor": 0.25,
        },
    },
    "tie_word_embeddings": False,
    "video_token_id": 248057,
    "vision_config": {
        "deepstack_visual_indexes": [],
        "depth": 27,
        "hidden_act": "gelu_pytorch_tanh",
        "hidden_size": 1152,
        "in_channels": 3,
        "initializer_range": 0.02,
        "intermediate_size": 4304,
        "model_type": "qwen3_5",
        "num_heads": 16,
        "num_position_embeddings": 2304,
        "out_hidden_size": 4096,
        "patch_size": 16,
        "spatial_merge_size": 2,
        "temporal_patch_size": 2,
    },
    "vision_end_token_id": 248054,
    "vision_start_token_id": 248053,
}

_loaded: dict[str, Any] = {"ref": "", "model": None, "processor": None}
_logger = logging.getLogger(__name__)


def _processor_source() -> str:
    folder = Path.home() / ".cache" / "huggingface" / "hub" / "models--Qwen--Qwen3.5-9B" / "snapshots"
    if folder.is_dir():
        for snapshot in folder.iterdir():
            if (snapshot / "preprocessor_config.json").is_file() and (snapshot / "tokenizer_config.json").is_file():
                return str(snapshot)
    return REPO_ID


def _load_local(path: Path) -> Any:
    import torch
    from accelerate import init_empty_weights

    try:
        from transformers import Qwen3_5Config, Qwen3_5ForConditionalGeneration
    except ImportError as exc:
        raise RuntimeError("Captioning with Qwen3.5 9B needs a transformers build that includes Qwen3.5.") from exc

    from .qwen_files import load_state_dict

    config = Qwen3_5Config.from_dict(CONFIG)
    with init_empty_weights():
        model = Qwen3_5ForConditionalGeneration._from_config(config)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    _logger.info("Loading %s: converting local weights on %s", MODEL_ID, device)
    info = model.load_state_dict(load_state_dict(path, device=device), strict=False, assign=True)
    missing = [key for key in info.missing_keys if not key.startswith("mtp")]
    unexpected = [key for key in info.unexpected_keys if not key.startswith("mtp")]
    if missing or unexpected:
        raise RuntimeError(
            f"{path.name} does not match Qwen3.5 9B: missing={missing[:8]}, unexpected={unexpected[:8]}"
        )
    dtype = torch.bfloat16 if device == "cuda" else torch.float32
    return model.to(device=device, dtype=dtype).eval()


def _load() -> tuple[Any, Any]:
    weights = find_text_encoder(MODEL_ID)
    if weights is None:
        raise RuntimeError("No Qwen3.5 9B text encoder is set in Preferences.")
    ref = str(weights)
    if _loaded["model"] is not None and _loaded["ref"] == ref:
        return _loaded["model"], _loaded["processor"]
    if _loaded["model"] is not None:
        unload_model()

    from transformers import AutoProcessor

    started = time.perf_counter()
    processor = AutoProcessor.from_pretrained(_processor_source())
    model = _load_local(weights)
    _loaded.update(ref=ref, model=model, processor=processor)
    placement = getattr(model, "hf_device_map", None) or {"model": str(getattr(model, "device", "cpu"))}
    _logger.warning("%s loaded in %.1fs; placement: %s", MODEL_ID, time.perf_counter() - started, placement)
    return model, processor


def unload_model() -> None:
    release_loaded(_loaded, "model", "processor")
    _loaded["ref"] = ""


def caption_file(
    model_id: str,
    image_path: Path,
    task: str,
    trigger: str = "",
    max_tokens: int = 120,
    instruction: str = "",
    concept: str = "",
) -> str:
    del model_id
    from .qwen_profiles import resolve_instruction

    resolve_instruction(task, instruction, concept)
    model, processor = _load()
    return _generate(
        model, processor, MODEL_ID, image_path, task, trigger, max_tokens, instruction, concept
    )
