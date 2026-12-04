"""WD EVA02 Large v3 booru tags."""
from __future__ import annotations

import csv
import json
from pathlib import Path
from typing import Any

from .common import empty_cuda_cache, model_ref, with_trigger

MODEL_ID = "SmilingWolf/wd-eva02-large-tagger-v3"
FOLDER_NAME = "wd-eva02-large-tagger-v3"
FILES = ["config.json", "selected_tags.csv", "model.safetensors"]
RATING = 9
CHARACTER = 4
GENERAL_MIN = 0.35
CHARACTER_MIN = 0.85

_loaded: dict[str, Any] = {"ref": "", "model": None, "names": None, "category": None, "size": 0, "device": "", "dtype": None}


def select_tags(names: list[str], categories: list[int], scores: list[float]) -> list[str]:
    """Keep general tags at 0.35 and character tags at 0.85. Rating tags are dropped."""
    kept: list[tuple[float, str]] = []
    for name, category, score in zip(names, categories, scores):
        if category == RATING:
            continue
        if category == CHARACTER:
            if score >= CHARACTER_MIN:
                kept.append((score, name.replace("_", " ")))
            continue
        if score >= GENERAL_MIN:
            kept.append((score, name.replace("_", " ")))
    kept.sort(key=lambda item: item[0], reverse=True)
    return [name for _score, name in kept]


def _load(ref: str) -> tuple[Any, list[str], list[int], int, str, Any]:
    if _loaded["model"] is not None and _loaded["ref"] == ref:
        return (
            _loaded["model"], _loaded["names"], _loaded["category"],
            _loaded["size"], _loaded["device"], _loaded["dtype"],
        )

    import timm
    import torch
    from safetensors.torch import load_file

    folder = Path(ref)
    config = json.loads((folder / "config.json").read_text(encoding="utf-8"))
    with (folder / "selected_tags.csv").open(encoding="utf-8", newline="") as handle:
        rows = list(csv.DictReader(handle))
    names = [row["name"] for row in rows]
    categories = [int(row["category"]) for row in rows]
    model = timm.create_model(
        config["architecture"],
        pretrained=False,
        num_classes=config["num_classes"],
        **(config.get("model_args") or {}),
    )
    model.load_state_dict(load_file(folder / "model.safetensors"))
    device = "cuda" if torch.cuda.is_available() else "cpu"
    dtype = torch.float16 if device == "cuda" else torch.float32
    model = model.to(device, dtype).eval()
    size = int(config["pretrained_cfg"]["input_size"][-1])
    _loaded.update(ref=ref, model=model, names=names, category=categories, size=size, device=device, dtype=dtype)
    return model, names, categories, size, device, dtype


def unload_model() -> None:
    model = _loaded.get("model")
    _loaded.update(ref="", model=None, names=None, category=None, size=0, device="", dtype=None)
    if model is not None:
        del model
    empty_cuda_cache()


def caption_file(image_path: Path, task: str, trigger: str = "", max_tokens: int = 120) -> str:
    del task, max_tokens
    import torch
    from PIL import Image

    ref = model_ref(MODEL_ID, FOLDER_NAME, FILES)
    model, names, categories, size, device, dtype = _load(ref)
    with Image.open(image_path) as opened:
        image = opened.convert("RGB")
        side = max(image.size)
        square = Image.new("RGB", (side, side), (255, 255, 255))
        square.paste(image, ((side - image.width) // 2, (side - image.height) // 2))
        square = square.resize((size, size), Image.BICUBIC)
        pixels = torch.frombuffer(bytearray(square.tobytes()), dtype=torch.uint8).view(size, size, 3).clone()
        batch = pixels.permute(2, 0, 1)[[2, 1, 0]].float().div(127.5).sub(1.0)
        with torch.no_grad():
            scores = torch.sigmoid(model(batch[None].to(device, dtype)).float())[0].cpu().tolist()
    tags = ", ".join(select_tags(names, categories, scores))
    return with_trigger(tags, trigger)
