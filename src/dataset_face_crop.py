"""Face crop / zoom for an image dataset.

The resize, face pick, and detail-crop spot follow Fizgig's Image Prep
(``fizgig/dataset/prep.py``, ``fizgig/face_utils.py`` ``crop_to_face``, and
``fizgig/dataset/detail_crops.py``). Two things are added on top:

* A zoom preset decides how much of the person is in the crop: the face, the
  head and shoulders, or the upper body.
* Each picture is given the frame that fits that subject: 1×1, 3×4, or 4×3.
  Auto measures the subject box (face, grown by the preset and the padding,
  then clipped to the picture). The chosen ratio is the candidate whose
  width/height is closest on a log scale. An exact tie prefers 3×4, then
  1×1, then 4×3. A fixed ratio skips that choice.

Original files are never moved, deleted, or overwritten. New files are
written beside them.

People's faces use InsightFace buffalo_l (RetinaFace + gender/age), the same
finder Fizgig uses. The first run downloads ``det_10g.onnx`` and
``genderage.onnx`` into InsightFace's model folder when they are not already
there, and checks each file. Anime, furry, and drawn faces use Fizgig's YOLO
ONNX path (the deepghs anime head model when no other ``.onnx`` is set); that
model is downloaded the same way. There is no third detector.
"""

from __future__ import annotations

import ast
import hashlib
import math
import os
import random
import shutil
import threading
from dataclasses import dataclass, field
from pathlib import Path
from typing import Callable

import numpy as np
from PIL import Image, ImageOps

from .dataset_masks import IMAGE_EXTENSIONS, mask_path_for, training_images

BUCKET = 16
MIN_FACE_PX = 400
MEGAPIXELS = ("0.25", "0.37", "0.5", "0.75", "1.0", "1.5", "2.0", "2.4", "3.0", "4.2")
MODES = ("resize_face", "resize", "face", "detail")
ORIGINALS_DIR = "originals"
FACE_MODES = ("resize_face", "face")
ZOOMS = ("face", "shoulders", "upper")
RATIOS = ("auto", "1x1", "3x4", "4x3")
DETECTORS = ("insightface", "yolo", "auto")
FACE_TARGETS = ("largest", "male", "female")

# Extra room beyond the face, before padding: (above, below, each side).
# Above and below are fractions of the face height. Each side is a fraction
# of the face width. Face only adds nothing; padding still applies.
ZOOM_GROWTH = {
    "face": (0.0, 0.0, 0.0),
    "shoulders": (0.45, 1.15, 0.70),
    "upper": (0.55, 2.45, 1.15),
}
ZOOM_LABEL = {
    "face": "face only",
    "shoulders": "head and shoulders",
    "upper": "upper body",
}
RATIO_LABEL = {"1x1": "1×1", "3x4": "3×4", "4x3": "4×3"}
RATIO_ASPECT = {"1x1": 1.0, "3x4": 0.75, "4x3": 4.0 / 3.0}
# Tie order for choose_ratio: min() keeps the first of an equal distance.
RATIO_PREFERENCE = ("3x4", "1x1", "4x3")

# Fizgig's two buffalo_l files (public-data/insightface, pinned). InsightFace
# looks in ~/.insightface/models/buffalo_l and would otherwise fetch the whole
# pack. A file that is already there is left alone.
INSIGHTFACE_REPO = "public-data/insightface"
INSIGHTFACE_REVISION = "33c1063c49c785b7652d3fd529f86fa4f149392b"
INSIGHTFACE_FILES = {
    "det_10g.onnx": "5838f7fe053675b1c7a08b633df49e7af5495cee0493c7dcf6697200b85b5b91",
    "genderage.onnx": "4fde69b1c810857b88c64a335084f1c3fe8f01246c9a191b48c7bb756d6652fb",
}
_MODEL_LOCK = threading.Lock()

# Fizgig's default anime/furry head model (deepghs, MIT). Used only when the
# YOLO finder is selected and no local .onnx was given. The first run downloads it.
DEFAULT_YOLO = {
    "repo": "deepghs/anime_head_detection",
    "file": "head_detect_v2.0_s/model.onnx",
    "revision": "06604feee81983792a57c21081e539c0ae229833",
    "label": "deepghs anime head v2.0 s",
}
YOLO_FACE_CLASSES = ("face", "head")
FLAT = 0.4

OUTPUT_MARKERS = ("__resized", "__detail", "__face_", "__shoulders_", "__upper_")


@dataclass
class FaceBox:
    bbox: tuple[int, int, int, int]
    gender: str = "unknown"
    score: float = 1.0
    source: str = "insightface"

    @property
    def width(self) -> int:
        return int(round(self.bbox[2] - self.bbox[0]))

    @property
    def area(self) -> int:
        x1, y1, x2, y2 = self.bbox
        return max(0, int(x2 - x1)) * max(0, int(y2 - y1))


@dataclass
class CropOptions:
    mode: str = "resize_face"
    megapixels: float = 1.0
    face: str = "largest"
    zoom: str = "face"
    ratio: str = "auto"
    padding: float = 20.0
    min_face: int = MIN_FACE_PX
    detector: str = "insightface"
    yolo_model: str = ""

    @property
    def uses_faces(self) -> bool:
        return self.mode in FACE_MODES

    @property
    def resizes(self) -> bool:
        return self.mode in ("resize_face", "resize")

    @property
    def crops_faces(self) -> bool:
        return self.mode in FACE_MODES


@dataclass
class CropReport:
    resized: int = 0
    crops: int = 0
    details: int = 0
    no_face: int = 0
    too_small: int = 0
    left_alone: int = 0
    skipped: int = 0
    errors: int = 0
    results: list[dict[str, str]] = field(default_factory=list)

    @property
    def summary(self) -> str:
        parts = [
            f"Wrote {self.crops} crop{'s' if self.crops != 1 else ''}",
            f"{self.resized} resized",
            f"{self.details} detail crop{'s' if self.details != 1 else ''}",
            f"no face {self.no_face}",
            f"face too small {self.too_small}",
            f"left alone {self.left_alone}",
        ]
        if self.errors:
            parts.append(f"errors {self.errors}")
        if self.skipped:
            parts.append(f"skipped {self.skipped}")
        return ". ".join(parts) + ". Originals kept."


def parse_options(body: dict) -> CropOptions:
    """Check the sheet's fields. Raises ValueError with a sentence for the UI."""
    mode = str(body.get("mode") or "resize_face")
    if mode not in MODES:
        raise ValueError("Pick what to do.")
    raw_mp = str(body.get("megapixels") if body.get("megapixels") is not None else "1.0").strip()
    if raw_mp not in MEGAPIXELS:
        raise ValueError("Pick a target megapixel size.")
    face = str(body.get("face") or "largest")
    if face not in FACE_TARGETS:
        raise ValueError("Pick which face.")
    zoom = str(body.get("zoom") or "face")
    if zoom not in ZOOMS:
        raise ValueError("Pick how tight the zoom is.")
    ratio = str(body.get("ratio") or "auto")
    if ratio not in RATIOS:
        raise ValueError("Pick a ratio.")
    try:
        padding = float(body.get("padding", 20))
    except (TypeError, ValueError):
        raise ValueError("Padding is a percentage.") from None
    if not math.isfinite(padding) or not 0 <= padding <= 300:
        raise ValueError("Padding is a percentage from 0 to 300.")
    try:
        min_face = int(float(body.get("min_face", MIN_FACE_PX)))
    except (TypeError, ValueError):
        raise ValueError("Min face width is a number of pixels.") from None
    if min_face < 0 or min_face > 10000:
        raise ValueError("Min face width is from 0 to 10000 px.")
    detector = str(body.get("detector") or "insightface")
    if detector not in DETECTORS:
        raise ValueError("Pick a face finder.")
    yolo = str(body.get("yolo_model") or "").strip().strip('"')
    return CropOptions(
        mode=mode,
        megapixels=float(raw_mp),
        face=face,
        zoom=zoom,
        ratio=ratio,
        padding=padding,
        min_face=min_face,
        detector=detector,
        yolo_model=yolo,
    )


def target_area(mp: float) -> int:
    """Training's target area: the square side floored to the 16px bucket.

    1.0 MP is 992×992, the same figure Fizgig's prep uses.
    """
    side = max(BUCKET, int(math.sqrt(max(0.0, mp) * 1_000_000)) // BUCKET * BUCKET)
    return side * side


def output_size(size: tuple[int, int], area: int) -> tuple[int, int]:
    width, height = size
    if width * height <= area:
        return width, height
    scale = math.sqrt(area / (width * height))
    return (
        max(BUCKET, int(width * scale) // BUCKET * BUCKET),
        max(BUCKET, int(height * scale) // BUCKET * BUCKET),
    )


def resize_image(img: Image.Image, area: int) -> tuple[Image.Image, bool]:
    """Shrink to about ``area`` pixels, aspect kept, never upscaling."""
    if img.size[0] * img.size[1] <= area:
        return img, False
    new = output_size(img.size, area)
    if new == img.size:
        return img, False
    return img.resize(new, Image.LANCZOS), True


def detail_side(mp: float) -> int:
    """Square side at this megapixel size, on the 16px grid. The crop is not scaled."""
    return int((float(mp) * 1_000_000) ** 0.5) // BUCKET * BUCKET


def choose_ratio(aspect: float) -> str:
    """The frame whose aspect is closest to ``aspect`` (width / height).

    Distance is ``abs(log(aspect / candidate))``, so 3×4 and 4×3 sit at the
    same distance from a square. An exact tie follows 3×4, then 1×1, then 4×3.
    """
    aspect = max(float(aspect), 1e-6)
    return min(RATIO_PREFERENCE, key=lambda name: abs(math.log(aspect / RATIO_ASPECT[name])))


def subject_box(
    bbox: tuple[int, int, int, int],
    zoom: str,
    padding: float,
    image_size: tuple[int, int],
) -> tuple[tuple[float, float, float, float], tuple[float, float, float, float]]:
    """(intended box, visible box) around one face.

    The intended box is the face, grown by the zoom preset, then by padding
    percent on each side (Fizgig's padding, applied to that grown box). The
    visible box is the same rectangle clipped to the picture. The ratio is
    chosen from the visible box, because that is the subject the picture
    actually contains.
    """
    x1, y1, x2, y2 = (float(v) for v in bbox)
    fw, fh = max(1.0, x2 - x1), max(1.0, y2 - y1)
    up, down, side = ZOOM_GROWTH[zoom]
    x1 -= fw * side
    x2 += fw * side
    y1 -= fh * up
    y2 += fh * down
    pad_w = (x2 - x1) * padding / 100.0
    pad_h = (y2 - y1) * padding / 100.0
    x1 -= pad_w
    x2 += pad_w
    y1 -= pad_h
    y2 += pad_h
    width, height = image_size
    visible = (max(0.0, x1), max(0.0, y1), min(float(width), x2), min(float(height), y2))
    return (x1, y1, x2, y2), visible


def exact_size(width: float, height: float, ratio: str, max_w: int, max_h: int) -> tuple[int, int]:
    """Largest integer size at or under ``width``×``height`` with this exact ratio."""
    max_w = max(1, int(max_w))
    max_h = max(1, int(max_h))
    if ratio == "1x1":
        side = max(1, int(min(width, height, max_w, max_h)))
        return side, side
    if ratio == "3x4":
        h = int(min(height, max_h)) // 4 * 4
        w = h * 3 // 4
        if w > max_w or w > width:
            w = int(min(width, max_w)) // 3 * 3
            h = w * 4 // 3
        return max(3, w), max(4, h)
    w = int(min(width, max_w)) // 4 * 4
    h = w * 3 // 4
    if h > max_h or h > height:
        h = int(min(height, max_h)) // 3 * 3
        w = h * 4 // 3
    return max(4, w), max(3, h)


def frame_box(
    visible: tuple[float, float, float, float],
    ratio: str,
    image_size: tuple[int, int],
) -> tuple[int, int, int, int]:
    """A rectangle of ``ratio`` inside the picture, covering the subject when it fits."""
    vx1, vy1, vx2, vy2 = visible
    sw, sh = max(1.0, vx2 - vx1), max(1.0, vy2 - vy1)
    rw, rh = {"1x1": (1.0, 1.0), "3x4": (3.0, 4.0), "4x3": (4.0, 3.0)}[ratio]
    scale = max(sw / rw, sh / rh)
    cw, ch = rw * scale, rh * scale
    image_w, image_h = image_size
    limit = min(1.0, image_w / cw, image_h / ch)
    cw, ch = cw * limit, ch * limit
    cw, ch = exact_size(cw, ch, ratio, image_w, image_h)
    cx, cy = (vx1 + vx2) / 2.0, (vy1 + vy2) / 2.0
    x1 = int(round(cx - cw / 2.0))
    y1 = int(round(cy - ch / 2.0))
    x1 = min(max(0, x1), image_w - cw)
    y1 = min(max(0, y1), image_h - ch)
    return x1, y1, x1 + cw, y1 + ch


def resize_exact(img: Image.Image, area: int, ratio: str) -> Image.Image:
    """Shrink a ratio crop toward ``area`` without giving up that ratio or upscaling."""
    width, height = img.size
    if width * height <= area:
        return img
    scale = math.sqrt(area / (width * height))
    new = exact_size(width * scale, height * scale, ratio, width, height)
    if new[0] >= width or new[1] >= height or new == (width, height):
        return img
    return img.resize(new, Image.LANCZOS)


def is_output_name(name: str) -> bool:
    stem = Path(name).stem
    if stem.startswith("FaceCrop_"):
        return True
    return any(marker in stem for marker in OUTPUT_MARKERS)


def source_images(dataset: Path) -> list[Path]:
    return [path for path in training_images(dataset) if not is_output_name(path.name)]


def load_image(path: Path) -> Image.Image:
    with Image.open(path) as img:
        img = ImageOps.exif_transpose(img)
        if img.mode in ("RGBA", "LA") or (img.mode == "P" and "transparency" in img.info):
            return img.convert("RGBA")
        return img.convert("RGB")


def _atomic_png(img: Image.Image, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + ".tmp")
    try:
        img.save(tmp, "PNG")
        os.replace(tmp, path)
    except Exception:
        tmp.unlink(missing_ok=True)
        raise


def _crop_mask(dataset: Path, source: Path, output: Path, box: tuple[int, int, int, int], size: tuple[int, int]) -> None:
    mask_file = mask_path_for(dataset, source)
    if not mask_file.is_file():
        return
    with Image.open(mask_file) as mask:
        mask = mask.convert("L")
        if mask.size != size:
            mask = mask.resize(size, Image.NEAREST)
        cropped = mask.crop(box)
    _atomic_png(cropped, mask_path_for(dataset, output))


def _resize_mask(dataset: Path, source: Path, output: Path, size: tuple[int, int]) -> None:
    mask_file = mask_path_for(dataset, source)
    if not mask_file.is_file():
        return
    with Image.open(mask_file) as mask:
        mask = mask.convert("L")
        if mask.size != size:
            mask = mask.resize(size, Image.NEAREST)
        _atomic_png(mask, mask_path_for(dataset, output))


def _detail_map(gray: Image.Image) -> np.ndarray:
    values = np.asarray(gray, dtype=np.float32)
    return np.abs(np.diff(values, axis=0))[:, :-1] + np.abs(np.diff(values, axis=1))[:-1, :]


def detail_centre(name: str, width: int, height: int, gray: Image.Image | None = None) -> tuple[float, float]:
    """The crop centre. Random, seeded from the file name; a flat spot moves to the busiest one.

    Same rule as Fizgig's ``detail_crops.centre``: the window is the smallest
    crop (0.25 MP), and a spot under 40% of the busiest window is flat.
    """
    rnd = random.Random(int(hashlib.sha1(name.encode("utf-8")).hexdigest()[:12], 16))
    cx, cy = rnd.random() * width, rnd.random() * height
    if gray is None:
        return cx, cy
    scale = gray.width / width
    detail = _detail_map(gray)
    radius = min(detail_side(0.25), width, height)
    window = max(2, int(radius * scale))

    def at(x: float, y: float) -> float:
        top = int(min(max(0, y - radius / 2), height - radius) * scale)
        left = int(min(max(0, x - radius / 2), width - radius) * scale)
        return float(detail[top:top + window, left:left + window].mean()) or 1e-6

    best, bx, by = -1.0, cx, cy
    for i in range(7):
        for j in range(7):
            x = radius / 2 + i / 6 * (width - radius)
            y = radius / 2 + j / 6 * (height - radius)
            value = at(x, y)
            if value > best:
                best, bx, by = value, x, y
    return (cx, cy) if at(cx, cy) >= FLAT * best else (bx, by)


def detail_spot(cx: float, cy: float, width: int, height: int, side: int) -> tuple[int, int]:
    return min(max(0, round(cx - side / 2)), width - side), min(max(0, round(cy - side / 2)), height - side)


def face_too_small(face_width: int, image_size: tuple[int, int], min_face: int) -> bool:
    """True when a face in a large photo is under the minimum and should be skipped.

    A low-resolution picture cannot contain a face of ``min_face`` pixels, so a
    real face there is still cropped. A small face in a large photo is not.
    """
    if min_face <= 0 or face_width >= min_face:
        return False
    width, height = image_size
    if max(width, height) <= min_face:
        return False
    short_side = min(width, height)
    if short_side > 0 and face_width * 4 >= short_side:
        return False
    return True


def select_face(faces: list[FaceBox], target: str) -> tuple[FaceBox | None, str]:
    """Fizgig's face target: largest, or largest of one gender, falling back to the largest."""
    if not faces:
        return None, ""
    if target in ("male", "female"):
        matching = [face for face in faces if face.gender == target]
        if matching:
            return max(matching, key=lambda face: face.area), ""
        chosen = max(faces, key=lambda face: face.area)
        if chosen.gender == "unknown":
            return chosen, "The face finder can't tell gender on this face, using the largest face."
        return chosen, f"No {target} face, using the largest face."
    return max(faces, key=lambda face: face.area), ""


def _line(file_name: str, text: str) -> dict[str, str]:
    return {"file": file_name, "line": f"{file_name}: {text}"}


def run_crops(
    dataset: Path,
    options: CropOptions,
    *,
    detect: Callable[[Image.Image], list[FaceBox]] | None = None,
    stop: Callable[[], bool] | None = None,
    progress: Callable[[int, str, list[dict[str, str]]], None] | None = None,
    images: list[Path] | None = None,
) -> CropReport:
    """Run one prep over the dataset's own pictures. Derivatives are not sources.

    ``images`` limits the run to those files. Callers pass originals only.
    """
    report = CropReport()
    images = source_images(dataset) if images is None else [
        path for path in images if not is_output_name(path.name)
    ]
    finder = detect
    if finder is None and options.uses_faces:
        if options.detector in ("insightface", "auto"):
            try:
                import insightface  # noqa: F401
            except Exception:
                pass
            else:
                ensure_insightface_models(log=lambda line: progress(0, line, []) if progress else None)
        model = FaceFinder(options.detector, options.yolo_model)
        model.load()
        finder = model.detect

    def stopped() -> bool:
        return bool(stop and stop())

    def report_progress(done: int) -> None:
        if progress:
            last = report.results[-1]["line"] if report.results else "Working…"
            progress(done, last, list(report.results))

    area = target_area(options.megapixels)
    for index, path in enumerate(images, start=1):
        if stopped():
            break
        try:
            _one(dataset, path, options, finder, area, report)
        except Exception as exc:
            report.errors += 1
            report.results.append(_line(path.name, f"error ({type(exc).__name__}: {exc}). Original kept."))
        report_progress(index)
    return report


def _originals_dir(folder: Path) -> Path:
    """``originals``, or ``originals_2`` when that folder already holds pictures."""
    number = 1
    while True:
        name = ORIGINALS_DIR if number == 1 else f"{ORIGINALS_DIR}_{number}"
        candidate = folder / name
        if not candidate.is_dir() or not any(
            path.is_file() and path.suffix.lower() in IMAGE_EXTENSIONS for path in candidate.iterdir()
        ):
            return candidate
        number += 1


def _archive_original(path: Path) -> Path:
    folder = _originals_dir(path.parent)
    folder.mkdir(parents=True, exist_ok=True)
    dest = folder / path.name
    number = 2
    while dest.exists():
        dest = folder / f"{path.stem}_{number}{path.suffix}"
        number += 1
    shutil.move(str(path), str(dest))
    return dest


def _resize_and_archive(dataset: Path, path: Path, image: Image.Image, area: int, report: CropReport) -> None:
    """Write the resized PNG in the dataset and move the source into ``originals``."""
    original_size = image.size
    resized, changed = resize_image(image, area)
    output = path.with_name(f"{path.stem}.png")
    if output.resolve() == path.resolve() and not changed:
        report.left_alone += 1
        report.results.append(_line(path.name, "already at or under the target size. Original kept."))
        return
    same_file = output.resolve() == path.resolve()
    if same_file:
        archived = _archive_original(path)
        _atomic_png(resized, output)
    else:
        _reject_same_file(path, output)
        _atomic_png(resized, output)
        archived = _archive_original(path)
    mask = mask_path_for(dataset, path)
    if mask.is_file():
        shutil.copy2(mask, archived.parent / mask.name)
    _resize_mask(dataset, path, output, resized.size)
    report.resized += 1
    report.results.append(_line(
        path.name,
        f"resized {original_size[0]}×{original_size[1]} → {resized.size[0]}×{resized.size[1]} "
        f"as {output.name}. Original moved to {archived.parent.name}/.",
    ))


def _one(
    dataset: Path,
    path: Path,
    options: CropOptions,
    finder: Callable[[Image.Image], list[FaceBox]] | None,
    area: int,
    report: CropReport,
) -> None:
    image = load_image(path)
    chosen: FaceBox | None = None
    note = ""
    crop_only = options.mode == "face"
    if options.crops_faces:
        if finder is None:
            report.no_face += 1
            report.results.append(_line(
                path.name,
                "no face, no crop. Original kept." if crop_only else "no face, no crop.",
            ))
            if crop_only:
                return
        else:
            faces = finder(image)
            chosen, note = select_face(faces, options.face)
            if chosen is None:
                report.no_face += 1
                report.results.append(_line(
                    path.name,
                    "no face, no crop. Original kept." if crop_only else "no face, no crop.",
                ))
                if crop_only:
                    return
            elif face_too_small(chosen.width, image.size, options.min_face):
                report.too_small += 1
                report.results.append(_line(
                    path.name,
                    f"face is {chosen.width} px wide, under {options.min_face}, skipped."
                    + (" Original kept." if crop_only else ""),
                ))
                chosen = None
                if crop_only:
                    return
    if options.mode == "detail":
        _detail(dataset, path, image, options, report)
        return
    if chosen is not None:
        _write_crop(dataset, path, image, options, chosen, note, area, report, keep_original=not options.resizes)
    if options.resizes:
        _resize_and_archive(dataset, path, image, area, report)
    return


def _write_crop(
    dataset: Path,
    path: Path,
    image: Image.Image,
    options: CropOptions,
    chosen: FaceBox,
    note: str,
    area: int,
    report: CropReport,
    *,
    keep_original: bool,
) -> None:
    _intended, visible = subject_box(chosen.bbox, options.zoom, options.padding, image.size)
    ratio = options.ratio if options.ratio != "auto" else choose_ratio(
        (visible[2] - visible[0]) / max(1.0, visible[3] - visible[1])
    )
    box = frame_box(visible, ratio, image.size)
    crop = resize_exact(image.crop(box), area, ratio)
    dest = path.with_name(f"{path.stem}__{options.zoom}_{ratio}.png")
    _reject_same_file(path, dest)
    _atomic_png(crop, dest)
    _crop_mask(dataset, path, dest, box, image.size)
    mask_out = mask_path_for(dataset, dest)
    if mask_out.is_file():
        with Image.open(mask_out) as mask:
            if mask.size != crop.size:
                _atomic_png(mask.resize(crop.size, Image.NEAREST), mask_out)
    report.crops += 1
    extra = f" {note}" if note else ""
    report.results.append(_line(
        path.name,
        f"{RATIO_LABEL[ratio]}, {ZOOM_LABEL[options.zoom]}. Wrote {dest.name}.{extra}"
        + (" Original kept." if keep_original else ""),
    ))


def _detail(dataset: Path, path: Path, image: Image.Image, options: CropOptions, report: CropReport) -> None:
    side = detail_side(options.megapixels)
    width, height = image.size
    if min(width, height) < side:
        report.left_alone += 1
        report.results.append(_line(
            path.name,
            f"smaller than a {side}×{side} crop, so it stays whole. Original kept.",
        ))
        return
    gray = image.convert("RGB").convert("L")
    gray.thumbnail((256, 256))
    origin = detail_spot(*detail_centre(path.name, width, height, gray), width, height, side)
    box = (origin[0], origin[1], origin[0] + side, origin[1] + side)
    dest = path.with_name(f"{path.stem}__detail.png")
    _reject_same_file(path, dest)
    _atomic_png(image.crop(box), dest)
    _crop_mask(dataset, path, dest, box, image.size)
    report.details += 1
    report.results.append(_line(path.name, f"detail crop {side}×{side} as {dest.name}. Original kept."))


def _reject_same_file(source: Path, dest: Path) -> None:
    if source.resolve() == dest.resolve():
        raise RuntimeError(f"Refusing to overwrite {source.name}.")


def insightface_root() -> Path:
    """Where InsightFace keeps buffalo_l. INSIGHTFACE_HOME, or ~/.insightface."""
    raw = os.environ.get("INSIGHTFACE_HOME", "").strip()
    return Path(raw).expanduser() if raw else Path.home() / ".insightface"


def insightface_model_dir() -> Path:
    return insightface_root() / "models" / "buffalo_l"


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def ensure_insightface_models(log: Callable[[str], None] | None = None) -> Path:
    """Download det_10g and genderage when they are not already on disk.

    Files the user already has are not replaced. A download that does not match
    Fizgig's checksum is deleted and the run stops.
    """
    folder = insightface_model_dir()
    with _MODEL_LOCK:
        folder.mkdir(parents=True, exist_ok=True)
        missing = [name for name in INSIGHTFACE_FILES if not (folder / name).is_file()]
        if not missing:
            return folder
        try:
            from huggingface_hub import hf_hub_download
        except Exception as exc:
            raise RuntimeError("Could not download the face finder. huggingface_hub is not installed.") from exc
        for name in missing:
            if log:
                log(f"Downloading the face finder ({name})…")
            dest = folder / name
            tmp = dest.with_name(name + ".download")
            try:
                got = Path(hf_hub_download(
                    repo_id=INSIGHTFACE_REPO,
                    filename=f"models/buffalo_l/{name}",
                    revision=INSIGHTFACE_REVISION,
                ))
                if _sha256(got) != INSIGHTFACE_FILES[name]:
                    raise RuntimeError(f"The face finder download ({name}) didn't match its checksum.")
                shutil.copyfile(got, tmp)
                os.replace(tmp, dest)
            except RuntimeError:
                tmp.unlink(missing_ok=True)
                raise
            except Exception as exc:
                tmp.unlink(missing_ok=True)
                raise RuntimeError(f"Could not download the face finder ({name}).") from exc
        return folder


def detector_problem(options: CropOptions) -> str:
    """A sentence when this finder cannot start, or "" when it can."""
    if not options.uses_faces:
        return ""
    if options.detector in ("insightface", "auto"):
        try:
            import insightface  # noqa: F401
            import cv2  # noqa: F401
            import onnxruntime  # noqa: F401
        except Exception:
            if options.detector == "insightface":
                return (
                    "InsightFace is not installed, so people's faces cannot be found. "
                    "Resize only and detail crops still work."
                )
        else:
            if options.detector == "auto" and (insightface_model_dir() / "det_10g.onnx").is_file():
                return ""
    if options.detector in ("yolo", "auto"):
        try:
            import cv2  # noqa: F401
            import onnxruntime  # noqa: F401
        except Exception:
            return "The drawn-face finder needs onnxruntime and OpenCV. Resize only and detail crops still work."
        if options.yolo_model and not Path(options.yolo_model).expanduser().is_file():
            return "That YOLO face model was not found."
    return ""


class FaceFinder:
    """InsightFace and/or a YOLO ONNX face model. Loaded once per run."""

    def __init__(self, detector: str, yolo_model: str = "") -> None:
        self.detector = detector
        self.yolo_model = yolo_model
        self._insight = None
        self._yolo: YoloOnnx | None = None
        self._lock = threading.Lock()

    def load(self) -> None:
        problem = detector_problem(CropOptions(mode="face", detector=self.detector, yolo_model=self.yolo_model))
        if problem and self.detector != "auto":
            raise RuntimeError(problem)
        if self.detector in ("insightface", "auto"):
            self._load_insight()
        if self.detector in ("yolo", "auto"):
            self._yolo = YoloOnnx(self.yolo_model)
            if self.detector == "yolo":
                self._yolo.load()
        if self.detector == "auto" and self._insight is None and (self._yolo is None or not self._yolo.ready()):
            raise RuntimeError(problem or "No face finder is available.")

    def _load_insight(self) -> None:
        try:
            folder = ensure_insightface_models()
        except RuntimeError:
            if self.detector == "insightface":
                raise
            return
        if not (folder / "det_10g.onnx").is_file():
            if self.detector == "insightface":
                raise RuntimeError("The face finder did not download.")
            return
        from insightface.app import FaceAnalysis

        app = FaceAnalysis(
            name="buffalo_l",
            root=str(insightface_root()),
            allowed_modules=["detection", "genderage"],
            providers=["CPUExecutionProvider"],
        )
        app.prepare(ctx_id=-1)
        self._insight = app

    def detect(self, image: Image.Image) -> list[FaceBox]:
        array = _bgr(image)
        with self._lock:
            insight = self._insight_faces(array) if self.detector in ("insightface", "auto") and self._insight else []
            yolo: list[FaceBox] = []
            if self.detector in ("yolo", "auto") and self._yolo is not None:
                try:
                    if self.detector == "auto":
                        self._yolo.load()
                    yolo = self._yolo.detect_bgr(array)
                except Exception:
                    if self.detector == "yolo":
                        raise
                    yolo = []
        if self.detector == "yolo":
            return yolo
        if self.detector == "insightface":
            return insight
        return _merge(insight, yolo)

    def _insight_faces(self, bgr: np.ndarray) -> list[FaceBox]:
        found = []
        for face in self._insight.get(bgr):
            x1, y1, x2, y2 = (int(v) for v in np.asarray(face.bbox).astype(int))
            gender_id = getattr(face, "gender", None)
            gender = "unknown" if gender_id is None else ("male" if int(gender_id) == 1 else "female")
            found.append(FaceBox((x1, y1, x2, y2), gender, float(getattr(face, "det_score", 1.0)), "insightface"))
        return found


def _bgr(image: Image.Image) -> np.ndarray:
    rgb = image.convert("RGB")
    array = np.asarray(rgb)
    return np.ascontiguousarray(array[..., ::-1])


def _merge(insight: list[FaceBox], yolo: list[FaceBox], human_score: float = 0.6) -> list[FaceBox]:
    """Fizgig's auto merge: a confident InsightFace face wins; other YOLO boxes are kept."""
    strong = [face for face in insight if face.score >= human_score]
    out = list(strong)
    out += [face for face in yolo if not any(_same_face(face.bbox, kept.bbox) for kept in strong)]
    out += [
        face for face in insight
        if face.score < human_score and not any(_same_face(face.bbox, kept.bbox) for kept in out)
    ]
    return out


def _same_face(a: tuple[int, int, int, int], b: tuple[int, int, int, int]) -> bool:
    return _iou(a, b) >= 0.3 or _cover(a, b) >= 0.6 or _cover(b, a) >= 0.6


def _iou(a: tuple[int, int, int, int], b: tuple[int, int, int, int]) -> float:
    ix = max(0, min(a[2], b[2]) - max(a[0], b[0]))
    iy = max(0, min(a[3], b[3]) - max(a[1], b[1]))
    inter = ix * iy
    union = max(0, a[2] - a[0]) * max(0, a[3] - a[1]) + max(0, b[2] - b[0]) * max(0, b[3] - b[1]) - inter
    return inter / union if union > 0 else 0.0


def _cover(inner: tuple[int, int, int, int], outer: tuple[int, int, int, int]) -> float:
    ix = max(0, min(inner[2], outer[2]) - max(inner[0], outer[0]))
    iy = max(0, min(inner[3], outer[3]) - max(inner[1], outer[1]))
    area = max(0, inner[2] - inner[0]) * max(0, inner[3] - inner[1])
    return ix * iy / area if area > 0 else 0.0


def decode_yolo(outputs, conf: float, iou: float, class_ids, *, n_classes: int | None = None):
    """YOLO ONNX boxes in network pixels. Same layouts Fizgig's ``decode_yolo`` accepts."""
    out = np.asarray(outputs[0])
    if out.ndim == 3:
        out = out[0]
    if out.ndim != 2:
        raise ValueError(f"unexpected YOLO output shape {np.asarray(outputs[0]).shape}")
    if out.shape[1] == 6 and 6 < out.shape[0] <= 1000:
        boxes, scores, cls = out[:, :4], out[:, 4], out[:, 5].astype(int)
        keep = scores >= conf
        if class_ids is not None:
            keep &= np.isin(cls, list(class_ids))
        return [(*map(float, box), float(score), int(kind)) for box, score, kind in zip(boxes[keep], scores[keep], cls[keep])]
    import cv2

    if out.shape[0] < out.shape[1]:
        out = out.T
    channels = out.shape[1] - 4
    if n_classes is None:
        n_classes = channels - 32 if len(outputs) > 1 and channels > 32 else channels
    probs = out[:, 4:4 + n_classes]
    if class_ids is not None:
        ids = [item for item in class_ids if 0 <= item < n_classes]
        if not ids:
            return []
        sub = probs[:, ids]
        best = sub.argmax(1)
        scores = sub[np.arange(len(sub)), best]
        cls = np.asarray(ids)[best]
    else:
        cls = probs.argmax(1)
        scores = probs[np.arange(len(probs)), cls]
    keep = scores >= conf
    if not np.any(keep):
        return []
    boxes, scores, cls = out[keep, :4], scores[keep], cls[keep]
    xywh = np.stack([boxes[:, 0] - boxes[:, 2] / 2, boxes[:, 1] - boxes[:, 3] / 2, boxes[:, 2], boxes[:, 3]], 1)
    found = []
    for kind in np.unique(cls):
        mask = cls == kind
        picked = cv2.dnn.NMSBoxes(xywh[mask].tolist(), scores[mask].tolist(), conf, iou)
        for item in np.array(picked).flatten():
            x, y, w, h = xywh[mask][item]
            found.append((float(x), float(y), float(x + w), float(y + h), float(scores[mask][item]), int(kind)))
    return sorted(found, key=lambda item: -item[4])


def letterbox(rgb: np.ndarray, size: int):
    """Aspect-keeping resize onto a grey square, matching ultralytics letterbox."""
    import cv2

    height, width = rgb.shape[:2]
    ratio = min(size / height, size / width)
    new_h, new_w = max(1, int(round(height * ratio))), max(1, int(round(width * ratio)))
    resized = cv2.resize(rgb, (new_w, new_h), interpolation=cv2.INTER_LINEAR) if (new_w, new_h) != (width, height) else rgb
    top, left = int(round((size - new_h) / 2 - 0.1)), int(round((size - new_w) / 2 - 0.1))
    canvas = np.full((size, size, 3), 114, np.uint8)
    canvas[top:top + new_h, left:left + new_w] = resized
    return canvas, ratio, (left, top)


class YoloOnnx:
    """An ultralytics YOLO face/head model, ONNX, on CPU. Fizgig's ``YoloOnnxBackend``."""

    def __init__(self, model_path: str = "", conf: float = 0.35, iou: float = 0.5) -> None:
        self.model_path = model_path
        self.conf = conf
        self.iou = iou
        self._session = None
        self._input = ""
        self.size = 640
        self.names: dict[int, str] | None = None
        self.class_ids: list[int] | None = None

    def ready(self) -> bool:
        return self._session is not None

    def resolve_path(self) -> str:
        if self.model_path:
            path = Path(self.model_path).expanduser()
            if not path.is_file():
                raise FileNotFoundError(f"face model not found: {path}")
            if path.suffix.lower() == ".pt":
                raise ValueError("A .pt face model has to be converted to .onnx first.")
            return str(path)
        from huggingface_hub import hf_hub_download

        return hf_hub_download(
            repo_id=DEFAULT_YOLO["repo"],
            filename=DEFAULT_YOLO["file"],
            revision=DEFAULT_YOLO["revision"],
        )

    def load(self) -> None:
        if self._session is not None:
            return
        import onnxruntime as ort

        path = self.resolve_path()
        options = ort.SessionOptions()
        options.log_severity_level = 3
        options.intra_op_num_threads = min(8, os.cpu_count() or 8)
        self._session = ort.InferenceSession(path, sess_options=options, providers=["CPUExecutionProvider"])
        input_ = self._session.get_inputs()[0]
        self._input = input_.name
        shape = input_.shape
        self.size = int(shape[2]) if len(shape) == 4 and isinstance(shape[2], int) else 640
        meta = {}
        try:
            meta = self._session.get_modelmeta().custom_metadata_map or {}
        except Exception:
            meta = {}
        self.names = _parse_names(meta)
        if not self.model_path:
            self.names = self.names or {0: "head"}
        self.class_ids = self._pick_classes()

    def _pick_classes(self) -> list[int] | None:
        if not self.names:
            return None
        if len(self.names) == 1:
            return [0]
        lowered = {name.lower(): index for index, name in self.names.items()}
        for wanted in YOLO_FACE_CLASSES:
            if wanted in lowered:
                return [lowered[wanted]]
        raise ValueError(f"This model has no face or head class ({self.names}).")

    def detect_bgr(self, bgr: np.ndarray) -> list[FaceBox]:
        self.load()
        rgb = np.ascontiguousarray(bgr[..., ::-1])
        height, width = rgb.shape[:2]
        canvas, ratio, (left, top) = letterbox(rgb, self.size)
        blob = canvas.astype(np.float32).transpose(2, 0, 1)[None] / 255.0
        outputs = self._session.run(None, {self._input: blob})
        boxes = decode_yolo(
            outputs, self.conf, self.iou, self.class_ids,
            n_classes=len(self.names) if self.names else None,
        )
        faces = []
        for x1, y1, x2, y2, score, _kind in boxes:
            faces.append(FaceBox(
                (
                    int(max(0, (x1 - left) / ratio)),
                    int(max(0, (y1 - top) / ratio)),
                    int(min(width, (x2 - left) / ratio)),
                    int(min(height, (y2 - top) / ratio)),
                ),
                "unknown",
                float(score),
                "yolo",
            ))
        return faces


def _parse_names(meta: dict) -> dict[int, str] | None:
    raw = (meta or {}).get("names")
    if not raw:
        return None
    try:
        parsed = ast.literal_eval(raw) if isinstance(raw, str) else raw
        if isinstance(parsed, (list, tuple)):
            parsed = dict(enumerate(parsed))
        return {int(key): str(value) for key, value in parsed.items()}
    except Exception:
        return None

