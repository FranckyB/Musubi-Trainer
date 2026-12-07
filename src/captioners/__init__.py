"""Caption models Musubi Trainer can run.

Each entry is ours. A model shows up in the dataset editor only after its runner
lives in this package.
"""
from __future__ import annotations

from pathlib import Path

from .qwen_profiles import PROFILE_LABELS

CAPTIONERS: tuple[dict[str, object], ...] = (
    {
        "id": "florence-promptgen",
        "label": "Florence-2 PromptGen",
        "tasks": ["Caption", "Detailed caption", "More detailed caption", "Tags"],
        "available": True,
        "detail": "",
    },
    {
        "id": "florence-large",
        "label": "Florence-2 large",
        "tasks": ["Caption", "Detailed caption", "More detailed caption"],
        "available": True,
        "detail": "",
    },
    {
        "id": "qwen3-vl-8b",
        "label": "Qwen3-VL 8B",
        "tasks": list(PROFILE_LABELS),
        "available": True,
        "detail": "",
    },
    {
        "id": "qwen3-vl-4b",
        "label": "Qwen3-VL 4B",
        "tasks": list(PROFILE_LABELS),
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
    {
        "id": "wd-eva02",
        "label": "WD EVA02 Large v3",
        "tasks": ["Booru tags"],
        "available": True,
        "detail": "",
    },
)


def list_captioners() -> list[dict[str, object]]:
    """Describe captioners without loading weights, processors, or torch.

    Qwen detail text may look for a text-encoder *path* on disk. That is a
    filename check only; it must not download, import transformers, or init CUDA.
    """
    from .qwen_files import find_text_encoder

    listed: list[dict[str, object]] = []
    for item in CAPTIONERS:
        row = dict(item)
        model_id = str(row["id"])
        if model_id.startswith("qwen3-vl"):
            from .qwen_profiles import profiles_for_api

            found = find_text_encoder(model_id)
            if found is not None:
                row["detail"] = f"Uses {found.name}, the text encoder already on disk."
            else:
                row["detail"] = "No text encoder of this size is set. The Instruct checkpoint downloads the first time you caption."
            row["profiles"] = profiles_for_api()
            converted = find_text_encoder(model_id + "-convrot")
            plain = found
            same = (
                converted is not None
                and plain is not None
                and converted.resolve() == plain.resolve()
            )
        listed.append(row)
        if model_id.startswith("qwen3-vl") and converted is not None and not same:
            extra = dict(row)
            extra["id"] = model_id + "-convrot"
            extra["label"] = f"{row['label']} (converted)"
            extra["detail"] = f"Uses {converted.name}, a converted text encoder."
            listed.append(extra)
    return listed


def captioner_by_id(model_id: str) -> dict[str, object] | None:
    for item in CAPTIONERS:
        if item["id"] == model_id:
            return dict(item)
    if model_id.endswith("-convrot"):
        base = captioner_by_id(model_id.removesuffix("-convrot"))
        if base is None:
            return None
        base["id"] = model_id
        base["label"] = f"{base['label']} (converted)"
        return base
    return None


def unload_captioner() -> None:
    from .florence_large import unload_model as unload_florence_large
    from .florence_promptgen import unload_model as unload_florence
    from .joycaption import unload_model as unload_joycaption
    from .qwen3vl import unload_model as unload_qwen
    from .wd_tagger import unload_model as unload_wd

    for unload in (unload_florence, unload_florence_large, unload_qwen, unload_joycaption, unload_wd):
        unload()


def _keep_only(model_id: str) -> None:
    from .florence_large import unload_model as unload_florence_large
    from .florence_promptgen import unload_model as unload_florence
    from .joycaption import unload_model as unload_joycaption
    from .qwen3vl import unload_model as unload_qwen
    from .wd_tagger import unload_model as unload_wd

    others = {
        "florence-promptgen": unload_florence,
        "florence-large": unload_florence_large,
        "qwen3-vl-8b": unload_qwen,
        "qwen3-vl-4b": unload_qwen,
        "joycaption": unload_joycaption,
        "wd-eva02": unload_wd,
    }
    for key, unload in others.items():
        if key != model_id and not (model_id.startswith("qwen3-vl") and key.startswith("qwen3-vl")):
            unload()


def caption_image(
    model_id: str,
    task: str,
    image_path: Path,
    trigger: str = "",
    max_tokens: int = 120,
    instruction: str = "",
    concept: str = "",
) -> str:
    item = captioner_by_id(model_id)
    if item is None:
        raise ValueError(f"Unknown caption model {model_id}")
    if not item["available"]:
        raise RuntimeError(str(item["detail"]))
    _keep_only(model_id)
    if model_id == "florence-promptgen":
        from .florence_promptgen import caption_file

        return caption_file(image_path, task, trigger, max_tokens=max_tokens)
    if model_id == "florence-large":
        from .florence_large import caption_file

        return caption_file(image_path, task, trigger, max_tokens=max_tokens)
    if model_id.startswith("qwen3-vl"):
        from .qwen3vl import caption_file

        return caption_file(
            model_id, image_path, task, trigger, max_tokens=max_tokens, instruction=instruction, concept=concept
        )
    if model_id == "joycaption":
        from .joycaption import caption_file

        return caption_file(image_path, task, trigger, max_tokens=max_tokens)
    if model_id == "wd-eva02":
        from .wd_tagger import caption_file

        return caption_file(image_path, task, trigger, max_tokens=max_tokens)
    raise RuntimeError(str(item["detail"]))
