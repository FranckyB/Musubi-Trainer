"""Caption models Musubi Trainer can run.

Each entry is ours. A model shows up in the dataset editor only after its runner
lives in this package.
"""
from __future__ import annotations

from pathlib import Path
from contextlib import contextmanager
import threading
from collections.abc import Iterator

CAPTIONERS: tuple[dict[str, object], ...] = (
    {
        "id": "florence-promptgen",
        "label": "Florence-2 PromptGen",
        "tasks": ["Caption", "Detailed caption", "More detailed caption", "Tags"],
        "available": True,
        "detail": "",
    },
    {
        "id": "joycaption",
        "label": "JoyCaption Beta One",
        "tasks": ["Descriptive", "Straightforward", "Stable Diffusion prompt", "Art critic"],
        "available": True,
        "detail": "",
    },
)

# The id whose weights are on the GPU. Switching ids unloads that model first.
_resident: dict[str, str] = {"id": ""}
_MODEL_LOCK = threading.RLock()
_training_count = 0


def _encoder_rows() -> list[dict[str, object]]:
    from .encoder_choices import RUNNABLE, configured_encoders
    from .qwen_profiles import profiles_for_api

    rows: list[dict[str, object]] = []
    profiles = profiles_for_api()
    tasks = [str(item["label"]) for item in profiles]
    for enc in configured_encoders():
        path = enc["path"]
        name = path.name if isinstance(path, Path) else ""
        if not enc["exists"]:
            detail = "This text encoder path is set, but the file is missing."
            available = False
        elif enc["id"] not in RUNNABLE:
            detail = "This text encoder cannot caption images."
            available = False
        else:
            detail = f"Uses {name}."
            available = True
        rows.append({
            "id": enc["id"],
            "label": enc["label"],
            "tasks": tasks,
            "available": available,
            "detail": detail,
            "profiles": profiles,
        })
    return rows


def list_captioners() -> list[dict[str, object]]:
    """Describe captioners without loading weights, processors, or torch.

    Text encoders come from Preferences paths only. Listing them must not
    download, import transformers, or init CUDA.
    """
    return [dict(item) for item in CAPTIONERS] + _encoder_rows()


def captioner_by_id(model_id: str) -> dict[str, object] | None:
    from .encoder_choices import KNOWN_RUNNABLE

    family = model_id[: -len("-convrot")] if model_id.endswith("-convrot") else model_id
    for item in list_captioners():
        if item["id"] == family:
            return dict(item)
    if family in KNOWN_RUNNABLE:
        from .qwen_profiles import PROFILE_LABELS, profiles_for_api

        return {
            "id": family,
            "label": KNOWN_RUNNABLE[family],
            "tasks": list(PROFILE_LABELS),
            "available": True,
            "detail": "",
            "profiles": profiles_for_api(),
        }
    return None


def unload_captioner() -> None:
    with _MODEL_LOCK:
        _unload_captioner()


def _unload_captioner() -> None:
    from .florence_large import unload_model as unload_florence_large
    from .florence_promptgen import unload_model as unload_florence
    from .joycaption import unload_model as unload_joycaption
    from .qwen35 import unload_model as unload_qwen35
    from .qwen3vl import unload_model as unload_qwen
    from .wd_tagger import unload_model as unload_wd

    for unload in (unload_florence, unload_florence_large, unload_qwen, unload_qwen35, unload_joycaption, unload_wd):
        unload()
    _resident["id"] = ""


@contextmanager
def training_captioner_guard() -> Iterator[None]:
    """Finish any active caption call, release every model, and block new loads."""
    global _training_count
    with _MODEL_LOCK:
        unload_captioner()
        _training_count += 1
    try:
        yield
    finally:
        with _MODEL_LOCK:
            _training_count -= 1


def _release_if_switching(model_id: str) -> None:
    """Drop the previous model before a different one allocates."""
    family = model_id[: -len("-convrot")] if model_id.endswith("-convrot") else model_id
    current = _resident["id"]
    if current and current != family:
        unload_captioner()


def caption_image(
    model_id: str,
    task: str,
    image_path: Path,
    trigger: str = "",
    max_tokens: int = 120,
    instruction: str = "",
    concept: str = "",
) -> str:
    with _MODEL_LOCK:
        if _training_count:
            raise RuntimeError("Captioning is unavailable while training is running.")
        return _caption_image(model_id, task, image_path, trigger, max_tokens, instruction, concept)


def _caption_image(
    model_id: str,
    task: str,
    image_path: Path,
    trigger: str,
    max_tokens: int,
    instruction: str,
    concept: str,
) -> str:
    item = captioner_by_id(model_id)
    if item is None:
        raise ValueError(f"Unknown caption model {model_id}")
    if not item["available"]:
        raise RuntimeError(str(item["detail"]))
    family = model_id[: -len("-convrot")] if model_id.endswith("-convrot") else model_id
    _release_if_switching(family)
    if family == "florence-promptgen":
        from .florence_promptgen import caption_file

        text = caption_file(image_path, task, trigger, max_tokens=max_tokens)
    elif family == "qwen3.5-9b":
        from .qwen35 import caption_file

        text = caption_file(
            family, image_path, task, trigger, max_tokens=max_tokens, instruction=instruction, concept=concept
        )
    elif family.startswith("qwen3-vl"):
        from .qwen3vl import caption_file

        text = caption_file(
            family, image_path, task, trigger, max_tokens=max_tokens, instruction=instruction, concept=concept
        )
    elif family == "joycaption":
        from .joycaption import caption_file

        text = caption_file(image_path, task, trigger, max_tokens=max_tokens)
    else:
        raise RuntimeError(str(item["detail"]) or f"{item['label']} cannot caption images.")
    _resident["id"] = family
    return text
