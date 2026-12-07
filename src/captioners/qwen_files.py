"""Locate the Qwen3-VL text encoder already set for training and turn it into weights.

Captioning uses that file. A 4B or 8B ``.safetensors`` from Settings, or one sitting
in the text-encoder folder, is the same checkpoint the trainer conditions on.

Finding a file on disk must stay light: the Captions sheet and ``/api/captioners`` call
``find_text_encoder`` only to show a hint. Torch stays out of that path so opening the
sheet does not init CUDA/triton or pull transformers.
"""
from __future__ import annotations

import json
import os
from pathlib import Path
from typing import Any

from .. import app_settings

_SIZES = {
    "qwen3-vl-4b": "4b",
    "qwen3-vl-8b": "8b",
    "qwen3-vl-4b-convrot": "4b",
    "qwen3-vl-8b-convrot": "8b",
}


def _size_token(name: str) -> str:
    lowered = name.lower().replace("_", "").replace("-", "")
    if "qwen3vl" not in lowered or "32b" in lowered:
        return ""
    if "8b" in lowered:
        return "8b"
    if "4b" in lowered:
        return "4b"
    return ""


def is_converted(path: Path) -> bool:
    """Comfy / Krea int8 ConvRot text encoders. Fizgig's captioner will not load these."""
    name = path.name.lower().replace("_", "").replace("-", "")
    return "convrot" in name or "int8" in name


def _rank(path: Path) -> tuple[int, int, int]:
    name = path.name.lower()
    if is_converted(path):
        quality = 1
    elif any(mark in name for mark in ("fp8", "nvfp4", "awq", "gptq")):
        quality = 2
    else:
        quality = 0
    # A file whose name says convrot wins over a plain int8 export of the same size.
    convrot = 0 if "convrot" in name else 1
    return quality, convrot, len(str(path))


def _configured_encoder(size: str) -> Path | None:
    raw = app_settings.load_settings().get(app_settings.MODEL_PATHS_KEY, "")
    try:
        paths = json.loads(raw) if raw.strip() else {}
    except json.JSONDecodeError:
        return None
    if not isinstance(paths, dict):
        return None
    for components in paths.values():
        if not isinstance(components, dict):
            continue
        candidate = Path(str(components.get("text_encoder", "") or "")).expanduser()
        if _size_token(candidate.name) == size and candidate.is_file():
            return candidate
    return None


def _search_roots() -> list[Path]:
    roots: list[Path] = []
    settings = app_settings.load_settings()
    raw_paths = settings.get(app_settings.MODEL_PATHS_KEY, "")
    try:
        paths = json.loads(raw_paths) if raw_paths.strip() else {}
    except json.JSONDecodeError:
        paths = {}
    if isinstance(paths, dict):
        for components in paths.values():
            if not isinstance(components, dict):
                continue
            for value in components.values():
                parent = Path(str(value or "")).expanduser().parent
                if parent.is_dir():
                    roots.append(parent)
    raw_extra = settings.get(app_settings.EXTRA_SEARCH_PATHS_KEY, "")
    try:
        extra = json.loads(raw_extra) if raw_extra.strip() else []
    except json.JSONDecodeError:
        extra = []
    if isinstance(extra, list):
        roots.extend(Path(str(item)).expanduser() for item in extra if str(item).strip())
    roots.append(app_settings._workspace_root() / "Models")
    unique: list[Path] = []
    seen: set[str] = set()
    for root in roots:
        key = str(root)
        if key not in seen:
            seen.add(key)
            unique.append(root)
    return unique


def _iter_encoders(root: Path):
    if not root.is_dir():
        return
    bases: list[Path] = []
    if root.name == "text_encoders" or root.name == "Models":
        bases.append(root)
    nested = root / "text_encoders"
    if nested.is_dir():
        bases.append(nested)
    for base in bases:
        for dirpath, dirnames, filenames in os.walk(base):
            dirnames[:] = [name for name in dirnames if not name.startswith(".")]
            for name in filenames:
                if name.endswith(".safetensors") and _size_token(name):
                    yield Path(dirpath) / name


def _encoders(size: str) -> list[Path]:
    found = [path for root in _search_roots() for path in _iter_encoders(root) if _size_token(path.name) == size]
    configured = _configured_encoder(size)
    if configured is not None and all(path.resolve() != configured.resolve() for path in found):
        found.append(configured)
    return found


def find_text_encoder(model_id: str) -> Path | None:
    """The 4B or 8B text encoder to caption with, or None when none is on disk.

    ``qwen3-vl-4b-convrot`` and ``qwen3-vl-8b-convrot`` are the converted
    int8 ConvRot files. The plain ids keep a bf16 file when one is set, and
    fall back to a converted file only when that is all that is on disk.
    """
    size = _SIZES.get(model_id, "")
    if not size:
        return None
    found = _encoders(size)
    converted = [path for path in found if is_converted(path)]
    if model_id.endswith("-convrot"):
        if not converted:
            return None
        return min(converted, key=_rank)
    plain = [path for path in found if not is_converted(path)]
    if plain:
        configured = _configured_encoder(size)
        if configured is not None and not is_converted(configured):
            return configured
        return min(plain, key=_rank)
    if not found:
        return None
    return min(found, key=_rank)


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
