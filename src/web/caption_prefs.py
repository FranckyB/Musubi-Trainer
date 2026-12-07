"""Caption dialog choices, kept in settings so the next visit opens on them.

A model is never implied from disks full of training files. Opening Captions only
restores a model the user already picked; otherwise the sheet waits for a choice.
"""
from __future__ import annotations

import json

from .. import app_settings
from ..captioners.qwen_profiles import DEFAULT_PROFILE_LABEL, LEGACY_TASKS, PROFILE_LABELS

CHOICES_KEY = "caption_choices"
_QWEN_TASKS = set(PROFILE_LABELS)
_TASKS = {
    "florence-promptgen": {"Caption", "Detailed caption", "More detailed caption", "Tags"},
    "florence-large": {"Caption", "Detailed caption", "More detailed caption"},
    "qwen3-vl-8b": _QWEN_TASKS,
    "qwen3-vl-4b": _QWEN_TASKS,
    "qwen3-vl-8b-convrot": _QWEN_TASKS,
    "qwen3-vl-4b-convrot": _QWEN_TASKS,
    "joycaption": {"Descriptive", "Straightforward", "Stable Diffusion prompt", "Art critic"},
    "wd-eva02": {"Booru tags"},
}


def default_model() -> str:
    """No implied captioner. Qwen is only used after the user picks it."""
    return ""


def normalize_choices(raw: object) -> dict[str, object]:
    source = raw if isinstance(raw, dict) else {}
    model = str(source.get("model", "") or "").strip()
    if model not in _TASKS:
        model = ""
    task = str(source.get("task", "") or "").strip()
    if model.startswith("qwen3-vl"):
        task = LEGACY_TASKS.get(task, task)
    if model and task not in _TASKS[model]:
        task = ""
    instruction = str(source.get("instruction", "") or "").strip()
    concept = str(source.get("concept", "") or "").strip()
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
        "instruction": instruction[:8000],
        "concept": concept[:300],
    }


def read_choices(settings: dict[str, str] | None = None) -> dict[str, object]:
    current = settings if settings is not None else app_settings.load_settings()
    raw = current.get(CHOICES_KEY, "")
    try:
        parsed = json.loads(raw) if str(raw).strip() else {}
    except json.JSONDecodeError:
        parsed = {}
    choices = normalize_choices(parsed)
    if choices["model"] and not choices["task"]:
        choices["task"] = DEFAULT_PROFILE_LABEL if str(choices["model"]).startswith("qwen3-vl") else ""
    return choices


def store_choices(settings: dict[str, str], raw: object) -> dict[str, object]:
    choices = normalize_choices(raw)
    settings[CHOICES_KEY] = json.dumps(choices)
    return choices
