"""Find pictures that are the same shot and move the extras aside.

The comparison is a difference hash plus an exact file hash. It does not use a
model. Moved pictures go to ``<dataset>/duplicate`` with their caption and mask.
Training reads only the pictures in the dataset folder, so that folder is skipped.
"""

from __future__ import annotations

import hashlib
import shutil
from pathlib import Path

from PIL import Image, ImageOps

from ..dataset_masks import is_mask_sidecar, mask_path_for
from .datasets import DatasetError, dataset_dir, training_image_file, training_images

DUPLICATE_DIR = "duplicate"
_NEAR = 4


def _dhash(path: Path) -> int:
    with Image.open(path) as image:
        gray = ImageOps.exif_transpose(image).convert("L").resize((9, 8), Image.Resampling.BILINEAR)
        pixels = list(gray.tobytes())
    bits = 0
    index = 0
    for y in range(8):
        row = y * 9
        for x in range(8):
            if pixels[row + x] > pixels[row + x + 1]:
                bits |= 1 << index
            index += 1
    return bits


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def _size(path: Path) -> tuple[int, int]:
    try:
        with Image.open(path) as image:
            return int(image.size[0]), int(image.size[1])
    except OSError:
        return 0, 0


class _Record:
    def __init__(self, path: Path) -> None:
        self.path = path
        self.digest = _sha256(path)
        self.dhash = _dhash(path)
        self.w, self.h = _size(path)
        self.pixels = self.w * self.h
        self.bytes = path.stat().st_size


def _same(left: _Record, right: _Record) -> bool:
    if left.digest == right.digest:
        return True
    return (left.dhash ^ right.dhash).bit_count() <= _NEAR


def _groups(records: list[_Record]) -> list[list[_Record]]:
    parent = list(range(len(records)))

    def find(index: int) -> int:
        while parent[index] != index:
            parent[index] = parent[parent[index]]
            index = parent[index]
        return index

    for left in range(len(records)):
        for right in range(left + 1, len(records)):
            if _same(records[left], records[right]):
                parent[find(right)] = find(left)
    buckets: dict[int, list[_Record]] = {}
    for index, record in enumerate(records):
        buckets.setdefault(find(index), []).append(record)
    return [group for group in buckets.values() if len(group) > 1]


def _card(record: _Record) -> dict[str, object]:
    return {"file": record.path.name, "w": record.w, "h": record.h}


def find_duplicates(root: Path, name: str, files: list[str] | None = None) -> dict[str, object]:
    dataset = dataset_dir(root, name)
    if not dataset.is_dir():
        raise DatasetError("Dataset folder not found.", 404)
    records = []
    images = [training_image_file(dataset, file) for file in files] if files is not None else training_images(dataset)
    for path in images:
        try:
            records.append(_Record(path))
        except OSError:
            continue
    groups = []
    for group in _groups(records):
        ordered = sorted(group, key=lambda item: (-item.pixels, -item.bytes, item.path.name.casefold()))
        groups.append({"keep": _card(ordered[0]), "copies": [_card(item) for item in ordered[1:]]})
    groups.sort(key=lambda item: str(item["keep"]["file"]).casefold())
    return {"scanned": len(records), "groups": groups}


def _unique(destination: Path) -> Path:
    if not destination.exists():
        return destination
    stem = destination.stem
    suffix = destination.suffix
    number = 2
    while True:
        candidate = destination.with_name(f"{stem}_{number}{suffix}")
        if not candidate.exists():
            return candidate
        number += 1


def move_duplicates(root: Path, name: str, files: list[str]) -> dict[str, object]:
    dataset = dataset_dir(root, name)
    if not dataset.is_dir():
        raise DatasetError("Dataset folder not found.", 404)
    if not files:
        raise DatasetError("Select the copies to move.")
    folder = dataset / DUPLICATE_DIR
    folder.mkdir(parents=True, exist_ok=True)
    moved: list[str] = []
    for filename in files:
        image = training_image_file(dataset, str(filename))
        target = _unique(folder / image.name)
        shutil.move(str(image), str(target))
        caption = image.with_suffix(".txt")
        if caption.is_file():
            shutil.move(str(caption), str(target.with_suffix(".txt")))
        mask = mask_path_for(dataset, image)
        if mask.is_file():
            mask_dir = folder / "masks"
            mask_dir.mkdir(parents=True, exist_ok=True)
            shutil.move(str(mask), str(_unique(mask_dir / mask.name)))
        for extra in image.parent.glob(f"{image.stem}-masklabel.*"):
            if extra.is_file() and is_mask_sidecar(extra):
                shutil.move(str(extra), str(_unique(folder / extra.name)))
        moved.append(target.name)
    return {"moved": moved, "folder": DUPLICATE_DIR}
