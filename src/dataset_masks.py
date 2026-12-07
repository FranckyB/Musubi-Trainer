"""Grayscale masks for sd-scripts masked loss (``--masked_loss``).

Training images stay where they are. Masks are written to
``<dataset>/masks/<stem>.png``, and that folder is the one to pass as
``conditioning_data_dir``. White trains fully, grey is a partial weight, and
black would ignore a pixel. ``background_floor`` is stored in the file with
``max(mask, floor)``, so the background is not pure black unless the floor is 0.

Masks are produced by Google's MediaPipe multiclass selfie segmenter
(``selfie_multiclass_256x256.tflite``). The runtime is optional and is not a
required dependency: install ``ai-edge-litert`` (preferred) or ``tflite-runtime``.
"""
from __future__ import annotations

import argparse
import hashlib
import shutil
import sys
import urllib.request
from contextvars import ContextVar
from pathlib import Path
from typing import Callable

import numpy as np
from PIL import Image, ImageOps

MASK_DIR_NAME = "masks"
MASK_SUFFIX = "-masklabel"
_masked_choice: ContextVar[bool | None] = ContextVar("musubi_masked_choice", default=None)


def set_masked_choice(value: bool | None):
    """None follows the files. True requires a mask on every picture. False leaves the loss unmasked."""
    return _masked_choice.set(value)


def reset_masked_choice(token: object) -> None:
    _masked_choice.reset(token)  # type: ignore[arg-type]


def masked_choice() -> bool | None:
    return _masked_choice.get()


IMAGE_EXTENSIONS = {".png", ".jpg", ".jpeg"}
_MIN_SUBJECT = 0.01

MODEL_NAME = "selfie_multiclass_256x256.tflite"
MODEL_URL = (
    "https://storage.googleapis.com/mediapipe-models/image_segmenter/"
    "selfie_multiclass_256x256/float32/latest/" + MODEL_NAME
)
MODEL_SHA256 = "c6748b1253a99067ef71f7e26ca71096cd449baefa8f101900ea23016507e0e0"
MODEL_MB = 16

KINDS: dict[str, str] = {
    "person": "The person (hair to clothes)",
    "no_clothes": "The person, not their clothes",
    "head": "Just the face and hair",
    "body_clothes": "The body and clothes, not the face or hair",
    "body": "The body's skin, not the face, hair or clothes",
    "clothes": "Just the clothes",
    "not_faces": "Everything but the faces",
    "background": "Just the background, not the people",
}
BACKGROUND, HAIR, BODY, FACE, CLOTHES, OTHER = range(6)

_RUNTIME_MISSING = (
    "the segmenter runtime is missing. Install ai-edge-litert "
    "(preferred) or tflite-runtime to generate masks."
)


def is_mask_sidecar(path: Path | str) -> bool:
    """True when the filename stem ends with ``-masklabel`` (any case)."""
    return Path(path).stem.casefold().endswith(MASK_SUFFIX)


def mask_dir(dataset_root: Path | str) -> Path:
    return Path(dataset_root) / MASK_DIR_NAME


def image_dirs(dataset_root: Path | str) -> list[Path]:
    """Where training images live.

    ``dataset/images`` when that folder exists, otherwise the dataset folder
    itself. The masks directory is never an image directory.
    """
    root = Path(dataset_root)
    if not root.is_dir():
        return []
    masks = mask_dir(root).resolve()
    images = root / "images"
    if images.is_dir() and images.resolve() != masks:
        return [images]
    if root.resolve() == masks:
        return []
    return [root]


def _is_training_image(path: Path) -> bool:
    return path.is_file() and path.suffix.lower() in IMAGE_EXTENSIONS and not is_mask_sidecar(path)


def training_images(dataset_root: Path | str) -> list[Path]:
    root = Path(dataset_root)
    masks = mask_dir(root).resolve()
    found: list[Path] = []
    for directory in image_dirs(root):
        if not directory.is_dir() or directory.resolve() == masks:
            continue
        for path in directory.iterdir():
            if not _is_training_image(path):
                continue
            if path.resolve().parent == masks:
                continue
            found.append(path)
    return sorted(found)


def mask_path_for(dataset_root: Path | str, image_path: Path | str) -> Path:
    return mask_dir(dataset_root) / f"{Path(image_path).stem}.png"


def apply_background_floor(mask_01: np.ndarray, floor: float) -> np.ndarray:
    floored = float(np.clip(floor, 0.0, 1.0))
    mask = np.asarray(mask_01, dtype=np.float64)
    return np.clip(np.maximum(mask, floored), 0.0, 1.0)


def save_mask(path: Path | str, mask_01: np.ndarray) -> None:
    """Write an 8-bit grayscale PNG (mode L). Values are in 0..1."""
    destination = Path(path)
    array = np.asarray(mask_01, dtype=np.float64)
    if array.ndim == 3 and array.shape[-1] == 1:
        array = array[..., 0]
    if array.ndim != 2:
        raise ValueError(f"mask must be HxW, got shape {array.shape}")
    pixels = np.rint(np.clip(array, 0.0, 1.0) * 255.0).astype(np.uint8)
    destination.parent.mkdir(parents=True, exist_ok=True)
    Image.fromarray(pixels, mode="L").save(destination, format="PNG")


def conditioning_dir_for_images(image_dir: Path | str) -> tuple[Path | None, int, int]:
    """Move ``-masklabel`` files into ``masks/`` and report whether training can use them.

    sd-scripts reads ``conditioning_data_dir/<stem>.png``, not the sidecar beside
    the photo. The directory is returned only when every picture in ``image_dir``
    has that file, because a missing one aborts the run.
    """
    directory = Path(image_dir)
    if not directory.is_dir():
        return None, 0, 0
    root = directory.parent if directory.name == "images" else directory
    import_sidecars(root)
    images = [
        path
        for path in directory.iterdir()
        if path.is_file() and path.suffix.lower() in IMAGE_EXTENSIONS and not is_mask_sidecar(path)
    ]
    ready = sum(1 for image in images if (mask_dir(root) / f"{image.stem}.png").is_file())
    if images and ready == len(images):
        return mask_dir(root), ready, len(images)
    return None, ready, len(images)


def mask_coverage(dataset_root: Path | str) -> tuple[int, int]:
    images = training_images(dataset_root)
    ready = sum(1 for image in images if mask_path_for(dataset_root, image).is_file())
    return ready, len(images)


def _sidecar_stem(path: Path) -> str:
    stem = path.stem
    if not stem.casefold().endswith(MASK_SUFFIX):
        return ""
    return stem[: -len(MASK_SUFFIX)]


def import_sidecars(
    dataset_root: Path | str,
    *,
    overwrite: bool = False,
    delete_originals: bool = False,
) -> dict[str, int]:
    """Move ``stem-masklabel.png`` to ``masks/stem.png`` when we have no mask yet.

    The sidecar is renamed, so the dataset keeps one mask. A mask already in
    ``masks/`` stays, and the sidecar is removed so the two are not both kept.
    ``overwrite`` replaces that mask from the sidecar. ``delete_originals`` is
    accepted for older callers; the sidecar is always removed.
    """
    del delete_originals
    root = Path(dataset_root)
    counts = {"copied": 0, "moved": 0, "skipped": 0, "deleted": 0}
    for directory in image_dirs(root):
        if not directory.is_dir():
            continue
        for path in sorted(directory.iterdir()):
            if not path.is_file() or not is_mask_sidecar(path):
                continue
            stem = _sidecar_stem(path)
            if not stem:
                counts["skipped"] += 1
                continue
            destination = mask_dir(root) / f"{stem}.png"
            if destination.exists() and destination.resolve() == path.resolve():
                counts["skipped"] += 1
                continue
            if destination.is_file() and not overwrite:
                path.unlink()
                counts["deleted"] += 1
                continue
            destination.parent.mkdir(parents=True, exist_ok=True)
            if path.suffix.lower() == ".png":
                shutil.move(str(path), str(destination))
            else:
                with Image.open(path) as image:
                    image.save(destination, format="PNG")
                path.unlink()
            counts["moved"] += 1
            counts["copied"] += 1
    return counts


def write_mask_array(
    dataset_root: Path | str,
    image_path: Path | str,
    mask_01: np.ndarray,
    floor: float,
    overwrite: bool = False,
) -> str:
    """Store one mask. Returns ``made``, ``kept``, or ``no_subject``.

    The empty check uses the mask before the floor is applied. A floor is never
    written on its own, because that would be a flat grey image.
    """
    destination = mask_path_for(dataset_root, image_path)
    if destination.is_file() and not overwrite:
        return "kept"
    values = np.asarray(mask_01, dtype=np.float64)
    if values.size == 0 or float(values.mean()) < _MIN_SUBJECT:
        return "no_subject"
    save_mask(destination, apply_background_floor(values, floor))
    return "made"


def default_models_dir() -> Path:
    repo = Path(__file__).resolve().parent.parent
    repo_models = repo / "Models"
    if repo_models.is_dir():
        return repo_models
    workspace_models = repo.parent / "Models"
    if workspace_models.is_dir():
        return workspace_models
    return repo_models


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def ensure_model(models_dir: Path | str, log: Callable[[str], None] = print) -> Path:
    """The segmenter file, downloaded once and checked against its sha256."""
    directory = Path(models_dir)
    path = directory / MODEL_NAME
    if path.is_file() and _sha256(path) == MODEL_SHA256:
        return path
    if path.is_file():
        log(f"{path.name} failed the sha256 check; downloading it again ...")
    else:
        log(f"Downloading the person segmenter ({MODEL_MB} MB, once) ...")
    directory.mkdir(parents=True, exist_ok=True)
    partial = path.with_name(path.name + ".part")
    try:
        urllib.request.urlretrieve(MODEL_URL, partial)
        digest = _sha256(partial)
        if digest != MODEL_SHA256:
            raise RuntimeError(
                "the downloaded segmenter isn't the expected file "
                f"(sha256 {digest}, expected {MODEL_SHA256})"
            )
        partial.replace(path)
    except Exception:
        partial.unlink(missing_ok=True)
        raise
    return path


def _interpreter_class():
    for module_name in ("ai_edge_litert.interpreter", "tflite_runtime.interpreter"):
        try:
            module = __import__(module_name, fromlist=["Interpreter"])
        except Exception:
            continue
        interpreter = getattr(module, "Interpreter", None)
        if interpreter is not None:
            return interpreter
    raise RuntimeError(_RUNTIME_MISSING)


class Segmenter:
    """Multiclass selfie model: a picture -> per-class probabilities at the picture's size."""

    def __init__(self, path: Path | str):
        interpreter_cls = _interpreter_class()
        self.it = interpreter_cls(model_path=str(path))
        self.it.allocate_tensors()
        self.inp = self.it.get_input_details()[0]
        self.out = self.it.get_output_details()[0]
        shape = self.inp["shape"]
        self.h, self.w = int(shape[1]), int(shape[2])

    def classes(self, img: Image.Image) -> np.ndarray:
        """``(H, W, 6)`` float32 probabilities for an RGB picture, at its own size."""
        resized = img.convert("RGB").resize((self.w, self.h), Image.Resampling.BILINEAR)
        sample = np.asarray(resized, dtype=np.float32) / 255.0
        self.it.set_tensor(self.inp["index"], np.ascontiguousarray(sample[None]))
        self.it.invoke()
        raw = np.asarray(self.it.get_tensor(self.out["index"]), dtype=np.float32)
        if raw.ndim == 4:
            raw = raw[0]
        if raw.ndim != 3 or raw.shape[-1] < 6:
            raise RuntimeError(f"segmenter output has shape {raw.shape}, expected HxWx6")
        y = raw[..., :6]
        if float(y.min()) < 0.0 or float(y.max()) > 1.0001:
            y = np.exp(y - y.max(axis=-1, keepdims=True))
            y /= y.sum(axis=-1, keepdims=True)
        planes = [
            np.asarray(
                Image.fromarray(np.ascontiguousarray(y[..., channel]), mode="F").resize(
                    img.size, Image.Resampling.BILINEAR
                ),
                dtype=np.float32,
            )
            for channel in range(y.shape[-1])
        ]
        return np.stack(planes, axis=-1)


def mask_from(classes: np.ndarray, kind: str) -> np.ndarray:
    """The mask ``(H, W)`` float in ``[0, 1]`` of a kind from the class probabilities."""
    if kind == "person":
        mask = 1.0 - classes[..., BACKGROUND]
    elif kind == "no_clothes":
        mask = classes[..., FACE] + classes[..., HAIR] + classes[..., BODY]
    elif kind == "body":
        mask = classes[..., BODY]
    elif kind == "body_clothes":
        mask = classes[..., BODY] + classes[..., CLOTHES] + classes[..., OTHER]
    elif kind == "head":
        mask = classes[..., FACE] + classes[..., HAIR]
    elif kind == "clothes":
        mask = classes[..., CLOTHES] + classes[..., OTHER]
    elif kind == "background":
        mask = classes[..., BACKGROUND]
    elif kind == "not_faces":
        mask = 1.0 - (classes[..., FACE] + classes[..., HAIR])
    else:
        raise ValueError(f"unknown mask kind {kind!r}")
    return np.clip(mask, 0.0, 1.0)


def open_segmenter(models_dir: Path | str, log: Callable[[str], None] = print) -> Segmenter:
    return Segmenter(ensure_model(models_dir, log))


def _open_rgb(path: Path) -> Image.Image:
    with Image.open(path) as image:
        image.load()
        upright = ImageOps.exif_transpose(image)
        rgba = upright.convert("RGBA")
        flat = Image.new("RGB", rgba.size, (255, 255, 255))
        flat.paste(rgba, mask=rgba.getchannel("A"))
        return flat


def generate_mask_preview(image_path: Path, kind: str, background_floor: float) -> Image.Image:
    """Generate an upright mask without writing to the dataset."""
    if kind not in KINDS:
        raise ValueError(f"unknown mask kind {kind!r}")
    image = _open_rgb(image_path)
    segmenter = open_segmenter(default_models_dir())
    values = mask_from(segmenter.classes(image), kind)
    if values.size == 0 or float(values.mean()) < _MIN_SUBJECT:
        raise ValueError("No subject found; mask was not regenerated.")
    pixels = np.rint(apply_background_floor(values, background_floor) * 255).astype(np.uint8)
    return Image.fromarray(pixels, mode="L")


def generate_masks(
    dataset_root: Path | str,
    kind: str = "person",
    background_floor: float = 0.1,
    overwrite: bool = False,
    models_dir: Path | str | None = None,
    log: Callable[[str], None] = print,
    stop: Callable[[], bool] | None = None,
    progress: Callable[[int, str], None] | None = None,
    images: list[Path] | None = None,
) -> dict[str, int]:
    """Write ``masks/<stem>.png`` for the selected images, or every training image.

    Returns counts ``made``, ``kept``, ``skipped``, and ``no_subject``.
    An existing mask is kept unless ``overwrite`` is set. Nothing is written
    when the kind mask is empty (mean under 0.01) before the floor is applied.
    """
    if kind not in KINDS:
        raise ValueError(f"unknown mask kind {kind!r}")
    root = Path(dataset_root)
    counts = {"made": 0, "kept": 0, "skipped": 0, "no_subject": 0}
    segmenter: Segmenter | None = None
    done = 0

    def report(message: str) -> None:
        nonlocal done
        done += 1
        log(message)
        if progress is not None:
            progress(done, message)

    for image_path in images if images is not None else training_images(root):
        if stop is not None and stop():
            log("Stopped.")
            break
        destination = mask_path_for(root, image_path)
        if destination.is_file() and not overwrite:
            counts["kept"] += 1
            report(f"{image_path.name}: kept {destination.name}")
            continue
        try:
            image = _open_rgb(image_path)
        except Exception as exc:
            counts["skipped"] += 1
            report(f"{image_path.name}: skipped ({exc})")
            continue
        if segmenter is None:
            segmenter = open_segmenter(
                Path(models_dir) if models_dir is not None else default_models_dir(),
                log,
            )
        outcome = write_mask_array(
            root,
            image_path,
            mask_from(segmenter.classes(image), kind),
            background_floor,
            overwrite=True,
        )
        counts[outcome] += 1
        if outcome == "made":
            report(f"{image_path.name} -> {MASK_DIR_NAME}/{destination.name}")
        elif outcome == "no_subject":
            report(f"{image_path.name}: no subject found, mask not written")
        else:
            report(f"{image_path.name}: {outcome}")
    return counts


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description=(
            "Dataset masks for sd-scripts --masked_loss. "
            "Masks are written to <dataset>/masks/<stem>.png (conditioning_data_dir)."
        )
    )
    subparsers = parser.add_subparsers(dest="command", required=True)

    generate = subparsers.add_parser("generate", help="Segment subjects and write masks/<stem>.png")
    generate.add_argument("dataset_dir", type=Path)
    generate.add_argument("--kind", default="person", choices=tuple(KINDS))
    generate.add_argument(
        "--floor",
        type=float,
        default=0.1,
        help="Background floor baked into the PNG, 0..1 (default 0.1)",
    )
    generate.add_argument("--overwrite", action="store_true")
    generate.add_argument("--models-dir", type=Path, default=None)

    sidecars = subparsers.add_parser(
        "import-sidecars",
        help="Move stem-masklabel.png files to masks/stem.png",
    )
    sidecars.add_argument("dataset_dir", type=Path)
    sidecars.add_argument("--overwrite", action="store_true")
    sidecars.add_argument(
        "--delete",
        action="store_true",
        help="Kept for older commands. The sidecar is always removed",
    )

    status = subparsers.add_parser("status", help="Count training images that already have a mask")
    status.add_argument("dataset_dir", type=Path)

    args = parser.parse_args(argv)
    try:
        if args.command == "generate":
            counts = generate_masks(
                args.dataset_dir,
                kind=args.kind,
                background_floor=args.floor,
                overwrite=args.overwrite,
                models_dir=args.models_dir,
            )
            print(
                f"made={counts['made']} kept={counts['kept']} "
                f"skipped={counts['skipped']} no_subject={counts['no_subject']}"
            )
            return 0
        if args.command == "import-sidecars":
            counts = import_sidecars(
                args.dataset_dir,
                overwrite=args.overwrite,
                delete_originals=args.delete,
            )
            print(f"moved={counts['moved']} skipped={counts['skipped']} deleted={counts['deleted']}")
            return 0
        ready, total = mask_coverage(args.dataset_dir)
        print(f"{ready} of {total} training images have a mask")
        print(mask_dir(args.dataset_dir))
        return 0
    except RuntimeError as exc:
        print(exc, file=sys.stderr)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
