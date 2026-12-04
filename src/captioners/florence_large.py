"""Microsoft Florence-2 large captions."""
from __future__ import annotations

from pathlib import Path
from typing import Any

from .common import empty_cuda_cache, model_ref, torch_device, with_trigger

MODEL_ID = "microsoft/Florence-2-large"
FOLDER_NAME = "Florence-2-large"
TASKS = {
    "Caption": "<CAPTION>",
    "Detailed caption": "<DETAILED_CAPTION>",
    "More detailed caption": "<MORE_DETAILED_CAPTION>",
}

_loaded: dict[str, Any] = {"ref": "", "model": None, "processor": None, "device": "", "dtype": None}


def _load(ref: str) -> tuple[Any, Any, str, Any]:
    if _loaded["model"] is not None and _loaded["ref"] == ref:
        return _loaded["model"], _loaded["processor"], _loaded["device"], _loaded["dtype"]

    from transformers import AutoModelForCausalLM, AutoProcessor

    device, dtype = torch_device()
    model = AutoModelForCausalLM.from_pretrained(
        ref, torch_dtype=dtype, trust_remote_code=True, attn_implementation="eager"
    ).to(device).eval()
    processor = AutoProcessor.from_pretrained(ref, trust_remote_code=True)
    _loaded.update(ref=ref, model=model, processor=processor, device=device, dtype=dtype)
    return model, processor, device, dtype


def unload_model() -> None:
    model = _loaded.get("model")
    _loaded.update(ref="", model=None, processor=None, device="", dtype=None)
    if model is not None:
        del model
    empty_cuda_cache()


def caption_file(image_path: Path, task: str, trigger: str = "", max_tokens: int = 120) -> str:
    prompt = TASKS.get(task)
    if not prompt:
        raise ValueError(f"Unknown Florence task {task}")

    from PIL import Image

    model, processor, device, dtype = _load(model_ref(MODEL_ID, FOLDER_NAME))
    with Image.open(image_path) as opened:
        image = opened.convert("RGB")
        inputs = processor(text=prompt, images=image, return_tensors="pt").to(device)
        inputs["pixel_values"] = inputs["pixel_values"].to(dtype)
        generated_ids = model.generate(
            input_ids=inputs["input_ids"],
            pixel_values=inputs["pixel_values"],
            max_new_tokens=max(16, min(1024, int(max_tokens))),
            do_sample=False,
            num_beams=3,
            use_cache=False,
        )
        generated_text = processor.batch_decode(generated_ids, skip_special_tokens=False)[0]
        parsed = processor.post_process_generation(
            generated_text, task=prompt, image_size=(image.width, image.height)
        )
        text = str(parsed.get(prompt, "")).strip()
    return with_trigger(text, trigger)
