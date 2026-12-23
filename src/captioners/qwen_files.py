"""Turn a Qwen text-encoder file into weights.

Captioning loads the file set in Preferences. Torch stays out of
``find_text_encoder`` so opening the Captions sheet does not init CUDA.
"""
from __future__ import annotations

import json
from pathlib import Path
from typing import Any


def find_text_encoder(model_id: str) -> Path | None:
    """The Preferences file for this caption model, bf16 or ConvRot."""
    from .encoder_choices import path_for

    return path_for(model_id)


def _quant_spec(tensor: Any) -> dict[str, object]:
    try:
        text = bytes(tensor.detach().cpu().contiguous().numpy()).decode("utf-8")
        spec = json.loads(text)
    except (UnicodeError, json.JSONDecodeError, ValueError):
        return {}
    return spec if isinstance(spec, dict) else {}


def _hadamard(size: int) -> Any:
    import torch

    if size < 4 or (size & (size - 1)) != 0:
        raise ValueError(f"ConvRot group size must be a power of 4, got {size}")
    block = torch.tensor(
        [[1, 1, 1, -1], [1, 1, -1, 1], [1, -1, 1, 1], [-1, 1, 1, 1]],
        dtype=torch.float32,
    )
    matrix = block
    while matrix.shape[0] < size:
        matrix = torch.kron(matrix, block)
    return matrix / (size**0.5)


def _unrotate(weight: Any, group_size: int) -> Any:
    import torch

    out_features, in_features = weight.shape
    if in_features % group_size != 0:
        raise ValueError(f"in_features {in_features} is not divisible by {group_size}")
    groups = in_features // group_size
    hadamard = _hadamard(group_size).T.to(device=weight.device, dtype=weight.dtype)
    rotated = torch.matmul(weight.reshape(out_features, groups, group_size), hadamard)
    return rotated.reshape(out_features, in_features)


def _dequantize(weight: Any, scale: Any, spec: dict[str, object]) -> Any:
    import torch

    factor = scale.to(dtype=torch.float32)
    if factor.ndim == 1 and weight.ndim == 2 and factor.shape[0] == weight.shape[0]:
        factor = factor[:, None]
    values = weight.to(dtype=torch.float32) * factor
    if spec.get("convrot"):
        values = _unrotate(values, int(spec.get("convrot_groupsize") or 256))
    return values.to(dtype=torch.bfloat16)


def _hf_key(key: str) -> str:
    if key.startswith("model.language_model.") or key.startswith("model.visual.") or key.startswith("lm_head."):
        return key
    if key.startswith("visual."):
        return "model." + key
    if key.startswith("language_model."):
        return "model." + key
    if key.startswith("model."):
        rest = key[len("model.") :]
        if rest.startswith("visual."):
            return key
        return "model.language_model." + rest
    return key


def load_state_dict(path: Path, device: str = "cpu") -> dict[str, Any]:
    """Read a ComfyUI or Hugging Face Qwen3-VL file and drop its quantization keys."""
    import torch
    from safetensors.torch import load_file

    raw = load_file(str(path))
    specs = {
        key[: -len(".comfy_quant")]: _quant_spec(value)
        for key, value in raw.items()
        if key.endswith(".comfy_quant")
    }
    weights: dict[str, Any] = {}
    for key, value in raw.items():
        if key.endswith(".comfy_quant") or key.endswith(".weight_scale"):
            continue
        tensor = value.to(device=device)
        if key.endswith(".weight") and value.dtype == torch.int8:
            module = key[: -len(".weight")]
            scale = raw.get(module + ".weight_scale")
            if scale is None:
                scale = raw.get(module + ".scale_weight")
            if scale is None:
                raise RuntimeError(f"{path.name} is missing the scale for {key}.")
            spec = dict(specs.get(module, {}))
            spec.setdefault("format", "int8_tensorwise")
            tensor = _dequantize(tensor, scale.to(device=device), spec)
        weights[_hf_key(key)] = tensor
    return weights
