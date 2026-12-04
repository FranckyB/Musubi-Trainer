"""Florence-2 PromptGen captions.

Uses the public PromptGen weights (the same model the dataset editor already
loads). Files land in Models/ unless settings say to use the Hugging Face cache.
"""
from __future__ import annotations

from pathlib import Path
from typing import Any

from .. import app_settings

MODEL_ID = "Disty0/Florence-2-base-PromptGen-v2.0"
FOLDER_NAME = "Florence-2-base-PromptGen-v2.0-native"
HUGGINGFACE_CACHE = "HuggingFace Cache"
TASKS = {
    "Caption": "<CAPTION>",
    "Detailed caption": "<DETAILED_CAPTION>",
    "More detailed caption": "<MORE_DETAILED_CAPTION>",
    "Tags": "<GENERATE_TAGS>",
}

_loaded: dict[str, Any] = {"ref": "", "model": None, "processor": None, "device": "", "dtype": None}


def _with_trigger(text: str, trigger: str) -> str:
    word = trigger.strip().strip(",")
    if not word:
        return text.strip()
    content = text.strip()
    if content:
        return f"{word}, {content}"
    return f"{word},"


def model_ref() -> str:
    settings = app_settings.load_settings()
    location = settings.get(app_settings.MODEL_DOWNLOAD_LOCATION_KEY, "Models Folder")
    if location == HUGGINGFACE_CACHE:
        return MODEL_ID

    folder = Path(__file__).resolve().parents[2] / "Models" / FOLDER_NAME
    if folder.is_dir() and any(folder.iterdir()):
        return str(folder)

    from huggingface_hub import snapshot_download

    folder.mkdir(parents=True, exist_ok=True)
    token = settings.get(app_settings.HF_TOKEN_KEY, "").strip() or None
    kwargs: dict[str, Any] = {"repo_id": MODEL_ID, "local_dir": str(folder)}
    if token:
        kwargs["token"] = token
    snapshot_download(**kwargs)
    return str(folder)


def _load(ref: str) -> tuple[Any, Any, str, Any]:
    if _loaded["model"] is not None and _loaded["ref"] == ref:
        return _loaded["model"], _loaded["processor"], _loaded["device"], _loaded["dtype"]

    import torch
    from transformers import AutoProcessor, Florence2ForConditionalGeneration

    if torch.cuda.is_available():
        device = "cuda"
        dtype = torch.float16
    else:
        device = "cpu"
        dtype = torch.float32
    model = Florence2ForConditionalGeneration.from_pretrained(ref, dtype=dtype).to(device)
    processor = AutoProcessor.from_pretrained(ref)
    _loaded.update(ref=ref, model=model, processor=processor, device=device, dtype=dtype)
    return model, processor, device, dtype


def unload_model() -> None:
    model = _loaded.get("model")
    _loaded.update(ref="", model=None, processor=None, device="", dtype=None)
    if model is None:
        return
    del model
    try:
        import torch

        if torch.cuda.is_available():
            torch.cuda.empty_cache()
    except Exception:
        return


def caption_file(image_path: Path, task: str, trigger: str = "", max_tokens: int = 120) -> str:
    prompt = TASKS.get(task)
    if not prompt:
        raise ValueError(f"Unknown Florence task {task}")

    from PIL import Image

    model, processor, device, dtype = _load(model_ref())
    with Image.open(image_path) as opened:
        image = opened.convert("RGB")
        inputs = processor(text=prompt, images=image, return_tensors="pt").to(device, dtype)
        generated_ids = model.generate(
            input_ids=inputs["input_ids"],
            pixel_values=inputs["pixel_values"],
            max_new_tokens=max(16, min(1024, int(max_tokens))),
            do_sample=False,
            num_beams=1,
        )
        generated_text = processor.batch_decode(generated_ids, skip_special_tokens=False)[0]
        parsed = processor.post_process_generation(
            generated_text,
            task=prompt,
            image_size=(image.width, image.height),
        )
        text = str(parsed.get(prompt, "")).strip()
    return _with_trigger(text, trigger)
