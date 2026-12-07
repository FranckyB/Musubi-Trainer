"""Caption models taken from text-encoder paths in Preferences.

A file is offered only when some model's text-encoder path is set. Two files
of the same family (a bf16 checkpoint and a ConvRot int8 checkpoint) are one
choice: the path that is set is the file that loads.
"""
from __future__ import annotations

import json
import os
import re
from pathlib import Path

from .. import app_settings

# Families this package can caption. Anything else is still listed when its
# path is set, and the caption call explains that it cannot caption images.
RUNNABLE = frozenset({"qwen3-vl-4b", "qwen3-vl-8b", "qwen3.5-9b"})
KNOWN_RUNNABLE = {
    "qwen3-vl-4b": "Qwen3-VL 4B",
    "qwen3-vl-8b": "Qwen3-VL 8B",
    "qwen3.5-9b": "Qwen3.5 9B",
}
_QUANT = ("bf16", "fp16", "fp32", "fp8", "int8", "convrot", "converted", "awq", "gptq", "nvfp4", "w4a8")


def _compact(name: str) -> str:
    return name.lower().replace("_", "").replace("-", "").replace(".", "")


def identify(path: Path) -> tuple[str, str]:
    """Stable id and dropdown label for one text-encoder file."""
    stem = path.name.lower()
    if stem.endswith(".safetensors") or stem.endswith(".pth") or stem.endswith(".pt"):
        stem = Path(stem).stem
    compact = _compact(stem)
    if "qwen35" in compact:
        if "9b" in compact:
            return "qwen3.5-9b", "Qwen3.5 9B"
        return "qwen3.5", "Qwen3.5"
    if "qwen3vl" in compact:
        if "32b" in compact:
            return "qwen3-vl-32b", "Qwen3-VL 32B"
        if "8b" in compact:
            return "qwen3-vl-8b", "Qwen3-VL 8B"
        if "4b" in compact:
            return "qwen3-vl-4b", "Qwen3-VL 4B"
        return "qwen3-vl", "Qwen3-VL"
    if "qwen25vl" in compact or "qwen2vl" in compact:
        return "qwen2.5-vl-7b", "Qwen2.5 VL 7B"
    if "gemma" in compact:
        return "gemma3-12b", "Gemma 3 12B"
    if "umt5" in compact or "t5xxl" in compact:
        return "umt5-xxl", "UMT5-XXL"
    if "qwen" in compact:
        if "8b" in compact:
            return "qwen3-8b", "Qwen3 8B"
        if "4b" in compact:
            return "qwen3-4b", "Qwen3 4B"
    slug = re.sub(r"[^a-z0-9]+", "-", stem.lower()).strip("-")
    for token in _QUANT:
        slug = re.sub(rf"(^|-){token}(?=-|$)", "", slug)
    slug = re.sub(r"-+", "-", slug).strip("-") or "text-encoder"
    return slug, slug.replace("-", " ").title()


def _resolve(raw: str) -> tuple[Path, bool] | None:
    text = str(raw or "").strip()
    if len(text) >= 2 and text[0] == text[-1] and text[0] in {'"', "'"}:
        text = text[1:-1].strip()
    if not text:
        return None
    candidate = Path(os.path.expandvars(text)).expanduser()
    if candidate.is_file():
        return candidate, True
    if not candidate.is_absolute():
        from ..download_models import workspace_root

        alt = workspace_root() / candidate
        if alt.is_file():
            return alt, True
    return candidate, candidate.is_file()


def configured_encoders(settings: dict[str, str] | None = None) -> list[dict[str, object]]:
    """One row per text-encoder family whose path is set in Preferences."""
    current = settings if settings is not None else app_settings.load_settings()
    raw = current.get(app_settings.MODEL_PATHS_KEY, "")
    try:
        paths = json.loads(raw) if str(raw).strip() else {}
    except json.JSONDecodeError:
        paths = {}
    if not isinstance(paths, dict):
        return []
    chosen: dict[str, dict[str, object]] = {}
    order: list[str] = []
    for components in paths.values():
        if not isinstance(components, dict):
            continue
        resolved = _resolve(str(components.get("text_encoder", "") or ""))
        if resolved is None:
            continue
        path, exists = resolved
        family, label = identify(path)
        row = {"id": family, "label": label, "path": path, "exists": exists}
        previous = chosen.get(family)
        if previous is None:
            chosen[family] = row
            order.append(family)
        elif not previous["exists"] and exists:
            chosen[family] = row
    return [chosen[key] for key in order]


def path_for(model_id: str, settings: dict[str, str] | None = None) -> Path | None:
    """The file Preferences set for this caption model, bf16 or ConvRot."""
    family = str(model_id or "")
    if family.endswith("-convrot"):
        family = family[: -len("-convrot")]
    for row in configured_encoders(settings):
        if row["id"] == family and row["exists"]:
            path = row["path"]
            return path if isinstance(path, Path) else None
    return None


def known_ids(settings: dict[str, str] | None = None) -> set[str]:
    found = {str(row["id"]) for row in configured_encoders(settings)}
    return set(KNOWN_RUNNABLE) | found
