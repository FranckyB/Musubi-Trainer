"""Shared caption-model loading. Weights live in Models/ unless settings use the Hugging Face cache."""
from __future__ import annotations

from pathlib import Path
from typing import Any

from .. import app_settings

HUGGINGFACE_CACHE = "HuggingFace Cache"


def with_trigger(text: str, trigger: str) -> str:
    word = trigger.strip().strip(",")
    if not word:
        return text.strip()
    content = text.strip()
    if content:
        return f"{word}, {content}"
    return f"{word},"


def model_ref(repo_id: str, folder_name: str, allow_patterns: list[str] | None = None) -> str:
    settings = app_settings.load_settings()
    location = settings.get(app_settings.MODEL_DOWNLOAD_LOCATION_KEY, "Models Folder")
    if location == HUGGINGFACE_CACHE and not allow_patterns:
        return repo_id

    folder = Path(__file__).resolve().parents[2] / "Models" / folder_name
    if folder.is_dir() and any(folder.iterdir()):
        return str(folder)

    from huggingface_hub import snapshot_download

    folder.mkdir(parents=True, exist_ok=True)
    token = settings.get(app_settings.HF_TOKEN_KEY, "").strip() or None
    kwargs: dict[str, Any] = {"repo_id": repo_id, "local_dir": str(folder)}
    if allow_patterns:
        kwargs["allow_patterns"] = allow_patterns
    if token:
        kwargs["token"] = token
    snapshot_download(**kwargs)
    return str(folder)


def torch_device() -> tuple[str, Any]:
    import torch

    if torch.cuda.is_available():
        return "cuda", torch.float16
    return "cpu", torch.float32


def empty_cuda_cache() -> None:
    """Return unused CUDA blocks to the driver.

    Call this only after the model object has been dropped. ``empty_cache`` does
    not free tensors that are still referenced.
    """
    try:
        import gc

        gc.collect()
    except Exception:
        pass
    try:
        import torch

        if torch.cuda.is_available():
            torch.cuda.empty_cache()
            ipc_collect = getattr(torch.cuda, "ipc_collect", None)
            if callable(ipc_collect):
                ipc_collect()
    except Exception:
        return


def release_loaded(slot: dict[str, Any], *fields: str) -> None:
    """Move the cached model off the GPU and free it before the next load.

    The slot fields are cleared first. The temporary list is cleared before
    garbage collection, so a later ``empty_cache`` can return those blocks.
    """
    held: list[Any] = [slot.get(field) for field in fields]
    for field in fields:
        slot[field] = None
    index = 0
    while index < len(held):
        obj = held[index]
        held[index] = None
        index += 1
        if obj is None:
            continue
        try:
            mover = getattr(obj, "to", None)
            if callable(mover):
                mover("cpu")
        except Exception:
            pass
        obj = None
    held.clear()
    empty_cuda_cache()
