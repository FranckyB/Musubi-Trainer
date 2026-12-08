"""Coordinated manual crop and resize history with separate image/mask backups."""
from __future__ import annotations

import hashlib
import io
import json
import math
import os
import shutil
import tempfile
import threading
from pathlib import Path
from typing import Callable

from PIL import Image, ImageOps

from ..dataset_face_crop import CropOptions, FaceBox, choose_ratio, face_too_small, frame_box, load_image, select_face, subject_box
from ..dataset_masks import mask_path_for
from .datasets import DatasetError, dataset_dir, read_media, training_image_file

RATIOS = {"3x4": (3, 4), "4x3": (4, 3), "1x1": (1, 1)}
_LOCK = threading.RLock()
_STATE = ".manual-crops.json"
_RESIZE_STATE = ".image-resizes.json"


def _inside(dataset: Path, relative: str) -> Path:
    path = dataset / relative
    if path.is_symlink() or not path.resolve().is_relative_to(dataset.resolve()):
        raise DatasetError("Crop files must stay inside the dataset.")
    return path


def _state(dataset: Path, filename: str = _STATE) -> dict:
    path = _inside(dataset, filename)
    if not path.exists():
        return {}
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
        if not isinstance(data, dict):
            raise ValueError("Expected image history records.")
        return data
    except (OSError, ValueError) as exc:
        raise DatasetError(f"Could not read image history {filename}: {exc}") from exc


def _dataset(root: Path, name: str) -> Path:
    dataset = dataset_dir(root, name)
    if not dataset.is_dir():
        raise DatasetError("Dataset folder not found.", 404)
    if read_media(dataset) != "image":
        raise DatasetError("Manual crop is for image datasets.")
    return dataset


def _source(dataset: Path, filename: str, records: dict) -> tuple[Path, Path, dict | None]:
    current = training_image_file(dataset, filename)
    resize = _state(dataset, _RESIZE_STATE).get(filename)
    full_size = _resize_source(dataset, current, resize) if resize else current
    record = records.get(filename)
    if record is None:
        return current, full_size, None
    if not isinstance(record, dict):
        raise DatasetError("Manual crop history is invalid.")
    source = _inside(dataset, record["backup"])
    if not source.is_file():
        raise DatasetError("The original crop backup is missing.", 404)
    if _digest(full_size) != record["digest"]:
        raise DatasetError("This image changed outside the crop editor. Restore or re-crop would replace those changes.", 409)
    return current, source, record


def _digest(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _resize_source(dataset: Path, current: Path, record: dict) -> Path:
    if not isinstance(record, dict):
        raise DatasetError("Resize history is invalid.")
    source = _inside(dataset, record["backup"])
    if not source.is_file():
        raise DatasetError("The pre-resize backup is missing.", 404)
    if _digest(current) != record["digest"]:
        raise DatasetError("This image changed after resizing. Refusing to replace external changes.", 409)
    if _digest(source) != record["source_digest"]:
        raise DatasetError("The pre-resize backup changed. Refusing to use it.", 409)
    return source


def _discard_resize(dataset: Path, filename: str, changes: dict[Path, bytes | None]) -> None:
    records = _state(dataset, _RESIZE_STATE)
    record = records.pop(filename, None)
    if record is not None:
        changes[_inside(dataset, record["backup"])] = None
        changes[_inside(dataset, record["mask_backup"])] = None
        changes[_inside(dataset, _RESIZE_STATE)] = (json.dumps(records, indent=2) + "\n").encode()


def _png(image: Image.Image) -> bytes:
    buffer = io.BytesIO()
    image.save(buffer, format="PNG")
    return buffer.getvalue()


def _crop_mask(data: bytes, original_size: tuple[int, int], box: tuple[int, int, int, int]) -> bytes:
    with Image.open(io.BytesIO(data)) as opened:
        mask = opened.convert("L")
        if mask.size != original_size:
            raise DatasetError("Align the original mask to the image before cropping.")
        return _png(mask.crop(box))


def _apply(changes: dict[Path, bytes | None]) -> None:
    """Stage all writes and roll back every affected file if a replacement fails."""
    with tempfile.TemporaryDirectory(prefix="musubi-crop-") as temp:
        staging = Path(temp)
        previous: dict[Path, Path | None] = {}
        staged: dict[Path, Path] = {}
        for index, (path, data) in enumerate(changes.items()):
            if path.is_symlink():
                raise DatasetError("Cannot replace a linked crop file.")
            backup = staging / f"{index}.old"
            if path.exists():
                shutil.copy2(path, backup)
                previous[path] = backup
            else:
                previous[path] = None
            if data is not None:
                ready = staging / f"{index}.new"
                ready.write_bytes(data)
                staged[path] = ready
        touched: list[Path] = []
        try:
            for path, data in changes.items():
                path.parent.mkdir(parents=True, exist_ok=True)
                touched.append(path)
                if data is None:
                    path.unlink(missing_ok=True)
                else:
                    # Copy to the destination filesystem before the atomic rename.
                    with tempfile.NamedTemporaryFile(dir=path.parent, delete=False) as handle:
                        temporary = Path(handle.name)
                    try:
                        shutil.copy2(staged[path], temporary)
                        os.replace(temporary, path)
                    finally:
                        temporary.unlink(missing_ok=True)
        except OSError as exc:
            try:
                for path in reversed(touched):
                    backup = previous[path]
                    if backup is None:
                        path.unlink(missing_ok=True)
                    else:
                        shutil.copy2(backup, path)
            except OSError as rollback:
                raise DatasetError(f"Crop failed: {exc}. Restore also failed: {rollback}") from exc
            raise DatasetError(f"Could not save crop: {exc}") from exc


def crop_info(root: Path, name: str, filename: str) -> dict:
    with _LOCK:
        dataset = _dataset(root, name)
        _current, source, record = _source(dataset, filename, _state(dataset))
        with Image.open(source) as image:
            width, height = ImageOps.exif_transpose(image).size
        default_ratio = choose_ratio(width / height)
        rw, rh = RATIOS[default_ratio]
        if width < rw or height < rh:
            default_ratio = "1x1"
        return {"file": filename, "width": width, "height": height,
                "default_ratio": default_ratio,
                "source_digest": _digest(source),
                "cropped": record is not None, "ratio": record["ratio"] if record else default_ratio,
                "copy": bool(record and record.get("copy")),
                "box": record["box"] if record else None,
                "resized": filename in _state(dataset, _RESIZE_STATE)}


def crop_source(root: Path, name: str, filename: str) -> bytes:
    with _LOCK:
        dataset = _dataset(root, name)
        _current, source, _record = _source(dataset, filename, _state(dataset))
        return _png(load_image(source))


def propose_face_crop(root: Path, name: str, filename: str, options: CropOptions,
                      detect: Callable[[Image.Image], list[FaceBox]]) -> dict:
    """Suggest a frame on the preserved original without writing image history."""
    with _LOCK:
        dataset = _dataset(root, name)
        _current, source, _record = _source(dataset, filename, _state(dataset))
        image = load_image(source)
        digest = _digest(source)
    face, note = select_face(detect(image), options.face)
    if face is None:
        return {"file": filename, "message": "No face found; image unchanged."}
    if face_too_small(face.width, image.size, options.min_face):
        return {"file": filename, "message": "Face below the minimum width; image unchanged."}
    _intended, visible = subject_box(face.bbox, options.zoom, options.padding, image.size)
    if visible[2] <= visible[0] or visible[3] <= visible[1]:
        return {"file": filename, "message": "Face outside the image; image unchanged."}
    ratio = choose_ratio((visible[2] - visible[0]) / (visible[3] - visible[1])) if options.ratio == "auto" else options.ratio
    rw, rh = RATIOS[ratio]
    if image.width < rw or image.height < rh:
        raise DatasetError("This image is too small for the selected ratio.")
    return {"file": filename, "ratio": ratio, "box": list(frame_box(visible, ratio, image.size)),
            "source_digest": digest, "message": note or "Face frame ready for review."}


def save_crop(root: Path, name: str, filename: str, body: dict) -> dict:
    with _LOCK:
        dataset = _dataset(root, name)
        records = _state(dataset)
        current, source, record = _source(dataset, filename, records)
        if "source_digest" in body and body["source_digest"] != _digest(source):
            raise DatasetError("The original image changed since this frame was prepared. Reopen it or auto-frame again.", 409)
        resize = _state(dataset, _RESIZE_STATE).get(filename)
        if "keep_original" in body and not isinstance(body["keep_original"], bool):
            raise DatasetError("Keep original must be enabled or disabled.")
        ratio = body.get("ratio")
        if not isinstance(ratio, str) or ratio not in RATIOS:
            raise DatasetError("Choose 3:4, 4:3, or 1:1. Free cropping is not supported.")
        raw = body.get("box")
        if not isinstance(raw, list) or len(raw) != 4 or any(
            isinstance(value, bool) or not isinstance(value, (int, float))
            or (isinstance(value, float) and (not math.isfinite(value) or value != int(value))) for value in raw
        ):
            raise DatasetError("Crop bounds must be four whole pixel coordinates.")
        x1, y1, x2, y2 = map(int, raw)
        image = load_image(source)
        if not (0 <= x1 < x2 <= image.width and 0 <= y1 < y2 <= image.height):
            raise DatasetError("Crop bounds must be inside the original image.")
        rw, rh = RATIOS[ratio]
        if (x2 - x1) * rh != (y2 - y1) * rw:
            raise DatasetError("Crop bounds must match the selected ratio exactly.")
        cropped = _png(image.crop((x1, y1, x2, y2)))
        original_size = image.size
        if body.get("keep_original") is True and not (record and record.get("copy")):
            output = current.with_name(f"{current.stem}__face_{ratio}.png")
            caption = output.with_suffix(".txt")
            output_mask = _inside(dataset, str(mask_path_for(dataset, output).relative_to(dataset)))
            if output.exists() or caption.exists() or output_mask.exists() or output.name in records:
                raise DatasetError(f"A close-up named {output.name} already exists. Edit that crop or remove it first.", 409)
            key = hashlib.sha256(output.name.encode("utf-8")).hexdigest()
            backup = _inside(dataset, f"originals/manual-crops/{key}/source{source.suffix}")
            mask_backup = _inside(dataset, f"originals/manual-crops/{key}/mask.png")
            if backup.exists() or mask_backup.exists():
                raise DatasetError("An untracked crop backup already exists.", 409)
            original_mask = (_inside(dataset, record["mask_backup"]) if record and record["had_mask"] else None)
            if record is None:
                original_mask = (_inside(dataset, resize["mask_backup"]) if resize and resize["had_mask"]
                                 else _inside(dataset, str(mask_path_for(dataset, current).relative_to(dataset))) if not resize else None)
            had_mask = original_mask is not None and original_mask.is_file()
            if not had_mask and (record or resize) and mask_path_for(dataset, current).is_file():
                raise DatasetError("A mask was added after cropping or resizing. Restore the original stage before creating a close-up.", 409)
            if original_mask is not None and not original_mask.is_file() and ((record and record["had_mask"]) or (resize and resize["had_mask"])):
                raise DatasetError("Original mask backup is missing.", 404)
            changes = {backup: source.read_bytes(), output: cropped}
            if original_mask is not None and had_mask:
                mask_data = original_mask.read_bytes()
                changes[output_mask] = _crop_mask(mask_data, original_size, (x1, y1, x2, y2))
                changes[mask_backup] = mask_data
            source_caption = _inside(dataset, str(current.with_suffix(".txt").relative_to(dataset)))
            if source_caption.is_file():
                changes[caption] = source_caption.read_bytes()
            records[output.name] = {"original": output.name, "backup": str(backup.relative_to(dataset)),
                                    "mask_backup": str(mask_backup.relative_to(dataset)), "had_mask": had_mask,
                                    "ratio": ratio, "box": raw, "digest": hashlib.sha256(cropped).hexdigest(),
                                    "copy": True}
            changes[_inside(dataset, _STATE)] = (json.dumps(records, indent=2) + "\n").encode()
            _apply(changes)
            return {"file": output.name, "width": x2 - x1, "height": y2 - y1, "copy": True}
        output = current.with_suffix(".png")
        if output != current and output.exists():
            raise DatasetError(f"Cannot replace existing image {output.name}.", 409)
        changes: dict[Path, bytes | None] = {}
        mask = _inside(dataset, str(mask_path_for(dataset, current).relative_to(dataset)))
        if record is None:
            original = resize["original"] if resize else str(current.relative_to(dataset))
            key = hashlib.sha256(original.encode("utf-8")).hexdigest()
            backup_dir = f"originals/manual-crops/{key}"
            backup = _inside(dataset, f"{backup_dir}/source{Path(original).suffix}")
            mask_backup = _inside(dataset, f"{backup_dir}/mask.png")
            if backup.exists() or mask_backup.exists():
                raise DatasetError("An untracked crop backup already exists.", 409)
            changes[backup] = source.read_bytes()
            record = {"original": original, "backup": str(backup.relative_to(dataset)),
                      "mask_backup": str(mask_backup.relative_to(dataset)),
                      "had_mask": resize["had_mask"] if resize else mask.is_file()}
            if record["had_mask"]:
                source_mask = _inside(dataset, resize["mask_backup"]) if resize else mask
                if not source_mask.is_file():
                    raise DatasetError("Original mask backup is missing.", 404)
                changes[mask_backup] = source_mask.read_bytes()
        if record["had_mask"]:
            backup_mask = _inside(dataset, record["mask_backup"])
            data = changes.get(backup_mask)
            if data is None:
                if not backup_mask.is_file():
                    raise DatasetError("Original mask backup is missing.", 404)
                data = backup_mask.read_bytes()
            changes[mask] = _crop_mask(data, original_size, (x1, y1, x2, y2))
        elif mask.is_file():
            raise DatasetError("A mask was added after cropping. Restore the original before cropping it again.", 409)
        changes[output] = cropped
        if output != current:
            changes[current] = None
        records.pop(filename, None)
        records[output.name] = {**record, "ratio": ratio, "box": raw,
                               "digest": hashlib.sha256(cropped).hexdigest()}
        changes[_inside(dataset, _STATE)] = (json.dumps(records, indent=2) + "\n").encode()
        _discard_resize(dataset, filename, changes)
        _apply(changes)
        return {"file": output.name, "width": x2 - x1, "height": y2 - y1}


def restore_crop(root: Path, name: str, filename: str) -> dict:
    with _LOCK:
        dataset = _dataset(root, name)
        records = _state(dataset)
        current, source, record = _source(dataset, filename, records)
        if record is None:
            raise DatasetError("This image has no manual crop to restore.")
        if record.get("copy"):
            changes = {current: None, current.with_suffix(".txt"): None,
                       _inside(dataset, str(mask_path_for(dataset, current).relative_to(dataset))): None,
                       source: None, _inside(dataset, record["mask_backup"]): None}
            records.pop(filename)
            changes[_inside(dataset, _STATE)] = (json.dumps(records, indent=2) + "\n").encode()
            _discard_resize(dataset, filename, changes)
            _apply(changes)
            return {"file": current.name, "removed": True}
        original = _inside(dataset, record["original"])
        if original != current and original.exists():
            raise DatasetError("The original filename is already in use.", 409)
        changes: dict[Path, bytes | None] = {original: source.read_bytes()}
        if original != current:
            changes[current] = None
        mask = _inside(dataset, str(mask_path_for(dataset, current).relative_to(dataset)))
        if record["had_mask"]:
            backup_mask = _inside(dataset, record["mask_backup"])
            if not backup_mask.is_file():
                raise DatasetError("Original mask backup is missing.", 404)
            changes[mask] = backup_mask.read_bytes()
        else:
            changes[mask] = None
        changes[source] = None
        changes[_inside(dataset, record["mask_backup"])] = None
        records.pop(filename)
        changes[_inside(dataset, _STATE)] = (json.dumps(records, indent=2) + "\n").encode()
        _discard_resize(dataset, filename, changes)
        _apply(changes)
        return {"file": original.name}


def resize_history(root: Path, name: str) -> dict:
    with _LOCK:
        dataset = _dataset(root, name)
        records = _state(dataset, _RESIZE_STATE)
        return {"files": list(records), "originals": {file: record["original"] for file, record in records.items()}}


def resize_image_file(dataset: Path, current: Path, area: int) -> dict:
    """Resize from the pre-resize stage, retaining a crop's full-resolution output."""
    from ..dataset_face_crop import resize_exact, resize_image

    with _LOCK:
        records = _state(dataset, _RESIZE_STATE)
        record = records.get(current.name)
        source = _resize_source(dataset, current, record) if record else current
        crops = _state(dataset)
        crop = crops.get(current.name)
        if not record:
            if crop:
                _source(dataset, current.name, crops)
        elif crop and _digest(source) != crop["digest"]:
            raise DatasetError("The pre-resize image no longer matches its crop history.", 409)
        image = load_image(source)
        resized = resize_exact(image, area, crop["ratio"]) if crop else resize_image(image, area)[0]
        output = current.with_suffix(".png")
        if output != current and output.exists():
            raise DatasetError(f"Refusing to replace existing image {output.name}.", 409)
        changes: dict[Path, bytes | None] = {}
        mask = _inside(dataset, str(mask_path_for(dataset, current).relative_to(dataset)))
        if not record:
            originals = _inside(dataset, str(current.parent.relative_to(dataset) / "originals"))
            backup = originals / current.name
            number = 2
            while backup.exists():
                backup = originals / f"{current.stem}_{number}{current.suffix}"
                number += 1
            key = hashlib.sha256(str(backup.relative_to(dataset)).encode()).hexdigest()
            mask_backup = _inside(dataset, f"originals/resize-masks/{key}.png")
            if mask_backup.exists():
                raise DatasetError("An untracked resize mask backup already exists.", 409)
            changes[backup] = current.read_bytes()
            record = {"original": str(current.relative_to(dataset)), "backup": str(backup.relative_to(dataset)),
                      "mask_backup": str(mask_backup.relative_to(dataset)), "had_mask": mask.is_file(),
                      "source_digest": _digest(current)}
            if mask.is_file():
                changes[mask_backup] = mask.read_bytes()
        if record["had_mask"]:
            mask_backup = _inside(dataset, record["mask_backup"])
            data = changes.get(mask_backup)
            if data is None:
                if not mask_backup.is_file():
                    raise DatasetError("Pre-resize mask backup is missing.", 404)
                data = mask_backup.read_bytes()
            if "mask_digest" in record and (not mask.is_file() or _digest(mask) != record["mask_digest"]):
                raise DatasetError("The mask changed after resizing. Restore the pre-resize version before resizing again.", 409)
            with Image.open(io.BytesIO(data)) as opened:
                original_mask = opened.convert("L")
                if original_mask.size != image.size:
                    raise DatasetError("Align the original mask to the image before resizing.")
                mask_bytes = _png(original_mask.resize(resized.size, Image.Resampling.NEAREST))
                changes[mask] = mask_bytes
                record["mask_digest"] = hashlib.sha256(mask_bytes).hexdigest()
        elif mask.is_file():
            raise DatasetError("A mask was added after resizing. Restore the pre-resize version before resizing again.", 409)
        resized_bytes = _png(resized)
        changes[output] = resized_bytes
        if output != current:
            changes[current] = None
        records.pop(current.name, None)
        records[output.name] = {**record, "digest": hashlib.sha256(resized_bytes).hexdigest()}
        changes[_inside(dataset, _RESIZE_STATE)] = (json.dumps(records, indent=2) + "\n").encode()
        _apply(changes)
        return {"file": output.name, "before": image.size, "after": resized.size, "backup": record["backup"]}


def restore_resize(root: Path, name: str, filename: str) -> dict:
    with _LOCK:
        dataset = _dataset(root, name)
        records = _state(dataset, _RESIZE_STATE)
        record = records.get(filename)
        if record is None:
            raise DatasetError("This image has no tracked resize to restore.")
        current = training_image_file(dataset, filename)
        source = _resize_source(dataset, current, record)
        original = _inside(dataset, record["original"])
        if original != current and original.exists():
            raise DatasetError("The pre-resize filename is already in use.", 409)
        changes: dict[Path, bytes | None] = {original: source.read_bytes()}
        if original != current:
            changes[current] = None
        mask = _inside(dataset, str(mask_path_for(dataset, current).relative_to(dataset)))
        if record["had_mask"]:
            backup_mask = _inside(dataset, record["mask_backup"])
            if not backup_mask.is_file():
                raise DatasetError("Pre-resize mask backup is missing.", 404)
            changes[mask] = backup_mask.read_bytes()
        else:
            changes[mask] = None
        _discard_resize(dataset, filename, changes)
        _apply(changes)
        return {"file": original.name}


def guard_automatic_crop(dataset: Path, current: Path) -> None:
    with _LOCK:
        if current.name in _state(dataset, _RESIZE_STATE):
            raise DatasetError("Restore the pre-resize version before automatic face/detail cropping, or use the manual crop editor which loads the original.", 409)
