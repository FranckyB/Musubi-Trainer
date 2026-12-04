"""Caption dialog choices, kept in settings so the next visit opens on them."""
from __future__ import annotations

import json

from .. import app_settings
from ..captioners.qwen_files import find_text_encoder

CHOICES_KEY = "caption_choices"
_TASKS = {
    "florence-promptgen": {"Caption", "Detailed caption", "More detailed caption", "Tags"},
    "florence-large": {"Caption", "Detailed caption", "More detailed caption"},
    "qwen3-vl-8b": {"Detailed", "Short"},
    "qwen3-vl-4b": {"Detailed", "Short"},
    "joycaption": {"Descriptive", "Straightforward", "Stable Diffusion prompt", "Art critic"},
    "wd-eva02": {"Booru tags"},
}


def default_model() -> str:
    if find_text_encoder("qwen3-vl-8b") is not None:
        return "qwen3-vl-8b"
    if find_text_encoder("qwen3-vl-4b") is not None:
        return "qwen3-vl-4b"
    return "florence-promptgen"


def normalize_choices(raw: object) -> dict[str, object]:
    source = raw if isinstance(raw, dict) else {}
    model = str(source.get("model", "") or "").strip()
    if model not in _TASKS:
        model = ""
    task = str(source.get("task", "") or "").strip()
    if model and task not in _TASKS[model]:
        task = ""
    try:
        tokens = int(source.get("max_tokens", 256))
    except (TypeError, ValueError):
        tokens = 256
    return {
        "model": model,
        "task": task,
        "max_tokens": max(16, min(1024, tokens)),
        "overwrite": str(source.get("overwrite", False)).lower() in {"1", "true", "yes", "on"},
        "append": str(source.get("append", False)).lower() in {"1", "true", "yes", "on"},
    }


def read_choices(settings: dict[str, str] | None = None) -> dict[str, object]:
    current = settings if settings is not None else app_settings.load_settings()
    raw = current.get(CHOICES_KEY, "")
    try:
        parsed = json.loads(raw) if str(raw).strip() else {}
    except json.JSONDecodeError:
        parsed = {}
    choices = normalize_choices(parsed)
    if not choices["model"]:
        choices["model"] = default_model()
    if not choices["task"]:
        choices["task"] = "Detailed" if str(choices["model"]).startswith("qwen3-vl") else ""
    return choices


def store_choices(settings: dict[str, str], raw: object) -> dict[str, object]:
    choices = normalize_choices(raw)
    if not choices["model"]:
        choices["model"] = default_model()
    settings[CHOICES_KEY] = json.dumps(choices)
    return choices
