"""JoyCaption Beta One, an 8B LLaVA captioner for training captions."""
from __future__ import annotations

from pathlib import Path
from typing import Any

from .common import empty_cuda_cache, model_ref, with_trigger

MODEL_ID = "fancyfeast/llama-joycaption-beta-one-hf-llava"
FOLDER_NAME = "llama-joycaption-beta-one-hf-llava"
SYSTEM = "You are a helpful image captioner."
_STRAIGHT = (
    "Begin with the main subject and medium. Mention pivotal elements—people, objects, scenery—using "
    "confident, definite language. Focus on concrete details like color, shape, texture, and spatial "
    "relationships. Show how elements interact. Omit mood and speculative wording. If text is present, quote "
    "it exactly. Note any watermarks, signatures, or compression artifacts. Never mention what's absent, "
    "resolution, or unobservable details. Vary your sentence structure and keep the description concise, "
    "without starting with “This image is…” or similar phrasing."
)
PROMPTS = {
    "Descriptive": "Write a detailed description for this image.",
    "Straightforward": "Write a straightforward caption for this image. " + _STRAIGHT,
    "Stable Diffusion prompt": (
        "Output a stable diffusion prompt that is indistinguishable from a real stable diffusion prompt."
    ),
    "Art critic": (
        "Analyze this image like an art critic would with information about its composition, style, symbolism, "
        "the use of color, light, any artistic movement it might belong to, etc."
    ),
}

_loaded: dict[str, Any] = {"ref": "", "model": None, "processor": None}


def prompt_for(task: str) -> str:
    prompt = PROMPTS.get(task)
    if not prompt:
        raise ValueError(f"Unknown JoyCaption task {task}")
    return prompt


def _use_four_bit() -> bool:
    import torch

    if not torch.cuda.is_available():
        return False
    free, _total = torch.cuda.mem_get_info()
    return free < 19 * 1024 ** 3


def _load(ref: str) -> tuple[Any, Any]:
    if _loaded["model"] is not None and _loaded["ref"] == ref:
        return _loaded["model"], _loaded["processor"]

    import torch
    from transformers import AutoProcessor, LlavaForConditionalGeneration

    processor = AutoProcessor.from_pretrained(ref)
    if not torch.cuda.is_available():
        kwargs: dict[str, Any] = {"torch_dtype": torch.float32}
    elif _use_four_bit():
        from transformers import BitsAndBytesConfig

        kwargs = {
            "torch_dtype": torch.bfloat16,
            "device_map": {"": 0},
            "quantization_config": BitsAndBytesConfig(
                load_in_4bit=True,
                bnb_4bit_quant_type="nf4",
                bnb_4bit_compute_dtype=torch.bfloat16,
                llm_int8_skip_modules=["vision_tower", "multi_modal_projector"],
            ),
        }
    else:
        kwargs = {"torch_dtype": torch.bfloat16, "device_map": {"": 0}}
    model = LlavaForConditionalGeneration.from_pretrained(ref, **kwargs).eval()
    _loaded.update(ref=ref, model=model, processor=processor)
    return model, processor


def unload_model() -> None:
    model = _loaded.get("model")
    _loaded.update(ref="", model=None, processor=None)
    if model is not None:
        del model
    empty_cuda_cache()


def caption_file(image_path: Path, task: str, trigger: str = "", max_tokens: int = 120) -> str:
    instruction = prompt_for(task)
    import torch
    from PIL import Image

    model, processor = _load(model_ref(MODEL_ID, FOLDER_NAME))
    with Image.open(image_path) as opened:
        image = opened.convert("RGB")
        conversation = [
            {"role": "system", "content": SYSTEM},
            {"role": "user", "content": instruction},
        ]
        text = processor.apply_chat_template(conversation, tokenize=False, add_generation_prompt=True)
        inputs = processor(text=[text], images=[image], return_tensors="pt").to(model.device)
        pixel_dtype = model.dtype if model.device.type != "cuda" else torch.bfloat16
        inputs["pixel_values"] = inputs["pixel_values"].to(pixel_dtype)
        generated = model.generate(
            **inputs,
            max_new_tokens=max(16, min(1024, int(max_tokens))),
            do_sample=True,
            temperature=0.6,
            top_p=0.9,
            use_cache=True,
        )[0]
        generated = generated[inputs["input_ids"].shape[1]:]
        caption = processor.tokenizer.decode(
            generated, skip_special_tokens=True, clean_up_tokenization_spaces=False
        ).strip()
    return with_trigger(caption, trigger)
