"""Dataset folders for the browser UI.

Pictures stay where the trainers already look. Masks that training can read live
in ``<dataset>/masks/<stem>.png``. A ``<stem>-masklabel`` file beside a picture
is moved there when that mask does not already exist.
"""
from __future__ import annotations

import re
import shutil
import io
import tempfile
from difflib import SequenceMatcher
from glob import escape as escape_glob
from pathlib import Path
from urllib.parse import quote

from PIL import Image, ImageOps, UnidentifiedImageError

from ..dataset_masks import (
    MASK_DIR_NAME,
    IMAGE_EXTENSIONS,
    import_sidecars,
    is_mask_sidecar,
    mask_coverage,
    mask_path_for,
    training_images,
)
from ..dataset_audio import audio_files, can_revert, discard_backup, has_backup, video_files
from ..launcher_shared import (
    DATASET_NAME_PATTERN,
    JOB_SETTINGS_FILE_NAME,
    VALID_AUDIO_EXTENSIONS,
    VALID_IMAGE_EXTENSIONS,
    VALID_VIDEO_EXTENSIONS,
)

KIND_FILE = "musubi.kind"
MEDIA_KINDS = ("image", "audio", "video")


class DatasetError(Exception):
    def __init__(self, message: str, status: int = 400) -> None:
        super().__init__(message)
        self.status = status


def require_name(name: str) -> str:
    candidate = (name or "").strip()
    if not DATASET_NAME_PATTERN.fullmatch(candidate):
        raise DatasetError("That name is not allowed.")
    return candidate


def dataset_dir(root: Path, name: str) -> Path:
    candidate = require_name(name)
    root_resolved = root.resolve()
    path = (root_resolved / candidate).resolve()
    if path.parent != root_resolved:
        raise DatasetError("That name is not allowed.")
    return path


def _contained(dataset: Path, path: Path) -> bool:
    try:
        path.resolve().relative_to(dataset.resolve())
    except ValueError:
        return False
    return True


def preview_mask(dataset: Path, image: Path) -> Path | None:
    ready = mask_path_for(dataset, image)
    if ready.is_file() and _contained(dataset, ready):
        return ready
    for ext in (".png", ".jpg", ".jpeg", ".webp"):
        sidecar = image.parent / f"{image.stem}-masklabel{ext}"
        if sidecar.is_file() and _contained(dataset, sidecar):
            return sidecar
    return None


def image_by_stem(dataset: Path, stem: str) -> Path:
    matches = [image for image in training_images(dataset) if image.stem == stem and _contained(dataset, image)]
    if not matches:
        raise DatasetError("Picture not found.", 404)
    return matches[0]


def clip_by_stem(dataset: Path, stem: str) -> Path:
    matches = [item for item in media_sources(dataset) if item.stem == stem and _contained(dataset, item)]
    if not matches:
        raise DatasetError("Clip not found.", 404)
    return matches[0]


def media_file(dataset: Path, filename: str) -> Path:
    if not filename or "/" in filename or "\\" in filename or filename.startswith("."):
        raise DatasetError("File not found.", 404)
    matches = [item for item in media_sources(dataset) if item.name == filename]
    if not matches:
        raise DatasetError("File not found.", 404)
    return matches[0]


def training_image_file(dataset: Path, filename: str) -> Path:
    if not filename or "/" in filename or "\\" in filename or filename.startswith("."):
        raise DatasetError("Picture not found.", 404)
    matches = [image for image in training_images(dataset) if image.name == filename and _contained(dataset, image)]
    if not matches:
        raise DatasetError("Picture not found.", 404)
    return matches[0]


def mask_file(dataset: Path, stem: str) -> Path:
    image = image_by_stem(dataset, stem)
    found = preview_mask(dataset, image)
    if found is None:
        raise DatasetError("No mask for this picture.", 404)
    return found


def save_edited_mask(root: Path, name: str, filename: str, data: bytes) -> None:
    dataset = dataset_dir(root, name)
    if not dataset.is_dir():
        raise DatasetError("Dataset folder not found.", 404)
    image = training_image_file(dataset, filename)
    target = mask_path_for(dataset, image)
    if not _contained(dataset, target):
        raise DatasetError("Mask is outside the dataset.")
    try:
        with Image.open(image) as photo:
            size = ImageOps.exif_transpose(photo).size
        with Image.open(io.BytesIO(data)) as uploaded:
            if uploaded.format != "PNG" or uploaded.size != size:
                raise DatasetError(f"Mask must be a PNG matching the upright picture size {size[0]} x {size[1]}.")
            uploaded.load()
            rgba = uploaded.convert("RGBA")
            black = Image.new("RGBA", size, (0, 0, 0, 255))
            mask = Image.alpha_composite(black, rgba).convert("L")
    except (UnidentifiedImageError, OSError, ValueError) as exc:
        raise DatasetError("Could not read the picture or mask.") from exc
    target.parent.mkdir(parents=True, exist_ok=True)
    temporary = None
    try:
        with tempfile.NamedTemporaryFile(dir=target.parent, suffix=".png", delete=False) as file:
            temporary = Path(file.name)
            mask.save(file, format="PNG")
        temporary.replace(target)
    finally:
        if temporary is not None:
            temporary.unlink(missing_ok=True)
    for extra in image.parent.iterdir():
        if (extra.is_file() and extra.stem.casefold() == f"{image.stem}-masklabel".casefold()
                and extra.suffix.lower() in IMAGE_EXTENSIONS | {".webp"} and _contained(dataset, extra)):
            extra.unlink()


def _caption_text(image: Path) -> str:
    path = image.with_suffix(".txt")
    if not path.is_file():
        return ""
    try:
        return path.read_text(encoding="utf-8")
    except OSError:
        return ""


def _size(image: Path) -> tuple[int, int]:
    try:
        with Image.open(image) as picture:
            return int(picture.size[0]), int(picture.size[1])
    except OSError:
        return 0, 0


def shot_record(dataset: Path, image: Path) -> dict[str, object]:
    mask = preview_mask(dataset, image)
    source = ""
    if mask is not None:
        source = "folder" if mask.parent.name == MASK_DIR_NAME else "sidecar"
    width, height = _size(image)
    return {
        "stem": image.stem,
        "ext": image.suffix.lstrip(".").lower(),
        "file": image.name,
        "w": width,
        "h": height,
        "caption": _caption_text(image),
        "has_mask": mask is not None,
        "mask_source": source,
    }


def read_media(dataset: Path) -> str:
    marker = dataset / KIND_FILE
    if marker.is_file():
        stored = marker.read_text(encoding="utf-8").strip().lower()
        if stored in MEDIA_KINDS:
            return stored
    clips = audio_files(dataset) if dataset.is_dir() else []
    videos = video_files(dataset) if dataset.is_dir() else []
    images = training_images(dataset) if dataset.is_dir() else []
    if clips and not images and not videos:
        return "audio"
    if videos and not images:
        return "video"
    return "image"


def write_media(dataset: Path, media: str) -> str:
    kind = str(media or "").strip().lower()
    if kind not in MEDIA_KINDS:
        kind = "image"
    (dataset / KIND_FILE).write_text(kind + "\n", encoding="utf-8")
    return kind


def media_sources(dataset: Path) -> list[Path]:
    kind = read_media(dataset)
    if kind == "audio":
        return sorted(audio_files(dataset), key=lambda path: (path.name.casefold(), path.name))
    if kind == "video":
        return sorted(video_files(dataset) + audio_files(dataset), key=lambda path: (path.name.casefold(), path.name))
    return training_images(dataset)


def summarize(dataset: Path) -> dict[str, object]:
    import_sidecars(dataset)
    images = training_images(dataset)
    clips = audio_files(dataset)
    videos = video_files(dataset)
    ready, total = mask_coverage(dataset)
    preview = sum(1 for image in images if preview_mask(dataset, image) is not None)
    media = read_media(dataset)
    thumb = ""
    if media == "image" and images:
        thumb = f"/media/{quote(dataset.name)}/{quote(images[0].name)}"
    sources = media_sources(dataset) if media != "image" else []
    first = sources[0] if sources else None
    wave = first.stem if first in clips else ""
    preview_video = f"/media/{quote(dataset.name)}/{quote(first.name)}" if first in videos else ""
    return {
        "name": dataset.name,
        "media": media,
        "empty": not images and not clips and not videos,
        "images": total,
        "audio": len(clips),
        "videos": len(videos),
        "masks": ready,
        "preview_masks": preview,
        "thumb": thumb,
        "preview": wave,
        "preview_video": preview_video,
    }


def list_datasets(root: Path) -> list[dict[str, object]]:
    if not root.is_dir():
        return []
    found: list[dict[str, object]] = []
    for path in sorted(root.iterdir(), key=lambda item: item.name.casefold()):
        if not path.is_dir() or not DATASET_NAME_PATTERN.fullmatch(path.name) or not _contained(root, path):
            continue
        found.append(summarize(path))
    return found


def dataset_detail(root: Path, name: str) -> dict[str, object]:
    path = dataset_dir(root, name)
    if not path.is_dir():
        raise DatasetError("Dataset folder not found.", 404)
    summary = summarize(path)
    summary["shots"] = [_media_record(path, item) for item in media_sources(path)]
    return summary


def _media_record(dataset: Path, item: Path) -> dict[str, object]:
    if item.suffix.lower() in {".png", ".jpg", ".jpeg"}:
        return shot_record(dataset, item)
    return {
        "stem": item.stem,
        "ext": item.suffix.lstrip(".").lower(),
        "file": item.name,
        "caption": _caption_text(item),
        "has_backup": has_backup(dataset, item),
        "can_revert": can_revert(dataset, item),
        "playable": item.suffix.lower() in {".wav", ".mp3", ".ogg", ".flac", ".m4a", ".mp4", ".webm", ".mov"},
    }


def create_dataset(root: Path, name: str, media: str | None = None) -> dict[str, object]:
    path = dataset_dir(root, name)
    if path.exists():
        raise DatasetError("That dataset is already on the shelf.", 409)
    path.mkdir(parents=True)
    if media is not None:
        write_media(path, media)
    return summarize(path)


def add_files(root: Path, name: str, uploads: list[tuple[str, bytes]]) -> dict[str, object]:
    dataset = dataset_dir(root, name)
    if not dataset.is_dir():
        raise DatasetError("Dataset folder not found.", 404)
    media = read_media(dataset)
    allowed = {
        "image": VALID_IMAGE_EXTENSIONS,
        "audio": VALID_AUDIO_EXTENSIONS,
        "video": VALID_VIDEO_EXTENSIONS | VALID_AUDIO_EXTENSIONS,
    }[media]
    marker = dataset / KIND_FILE
    explicit = marker.is_file() and marker.read_text(encoding="utf-8").strip().lower() in MEDIA_KINDS
    if not explicit and not training_images(dataset) and not audio_files(dataset) and not video_files(dataset):
        allowed = VALID_IMAGE_EXTENSIONS | VALID_AUDIO_EXTENSIONS | VALID_VIDEO_EXTENSIONS
    saved: list[str] = []
    rejected: list[str] = []
    for raw_name, data in uploads:
        raw = str(raw_name).replace("\\", "/")
        filename = Path(raw).name
        if not raw or raw != filename or filename in {".", ".."}:
            rejected.append(str(raw_name))
            continue
        suffix = Path(filename).suffix.lower()
        if suffix not in allowed:
            rejected.append(filename)
            continue
        target = dataset / filename
        stem = Path(filename).stem
        number = 2
        while target.exists():
            target = dataset / f"{stem}_{number}{suffix}"
            number += 1
        target.write_bytes(data)
        saved.append(target.name)
    if not saved:
        raise DatasetError("None of those files belong in this dataset.")
    return {"saved": saved, "rejected": rejected}


def write_caption(root: Path, name: str, stem: str, caption: str) -> None:
    dataset = dataset_dir(root, name)
    if not dataset.is_dir():
        raise DatasetError("Dataset folder not found.", 404)
    clip_by_stem(dataset, stem).with_suffix(".txt").write_text(caption, encoding="utf-8")


def _fold(text: str, ignore_case: bool) -> str:
    return text.casefold() if ignore_case else text


def _contains(text: str, needle: str, ignore_case: bool) -> bool:
    needle = needle.strip()
    if not needle:
        return False
    return _fold(needle, ignore_case) in _fold(text, ignore_case)


def _replace_text(text: str, find: str, replacement: str, ignore_case: bool) -> str:
    if not find or not _contains(text, find, ignore_case):
        return text
    if not ignore_case:
        return text.replace(find, replacement)
    pattern = re.compile(re.escape(find), re.IGNORECASE)
    return pattern.sub(replacement, text)


def _with_prefix(text: str, prefix: str, trigger: str, ignore_case: bool) -> str:
    extra = prefix.strip().strip(",")
    if not extra or _contains(text, extra, ignore_case):
        return text
    body = text.strip()
    word = trigger.strip().strip(",")
    if word and _fold(body, True).startswith(_fold(word, True)):
        rest = body[len(word):].lstrip(" ,")
        return f"{word}, {extra}" + (f", {rest}" if rest else "")
    if body:
        return f"{extra}, {body}"
    return extra


def _with_suffix(text: str, suffix: str, ignore_case: bool) -> str:
    extra = suffix.strip().strip(",")
    if not extra or _contains(text, extra, ignore_case):
        return text
    body = text.strip()
    if not body:
        return extra
    return f"{body}, {extra}"


def edit_captions(
    root: Path,
    name: str,
    *,
    find: str = "",
    replacement: str = "",
    prefix: str = "",
    suffix: str = "",
    trigger: str = "",
    ignore_case: bool = True,
    write: bool = False,
    files: list[str] | None = None,
) -> dict[str, object]:
    """Preview or apply a find/replace and words added at the start or end.

    A caption that already contains the added words is left as it is. Words
    added at the start go after the trigger word when the caption begins with it.
    Nothing is written unless ``write`` is set.
    """
    if not find and not prefix.strip() and not suffix.strip():
        raise DatasetError("Enter text to find, or words to add.")
    dataset = dataset_dir(root, name)
    if not dataset.is_dir():
        raise DatasetError("Dataset folder not found.", 404)
    changed = 0
    samples: list[dict[str, object]] = []
    images = [media_file(dataset, file) for file in files] if files is not None else media_sources(dataset)
    for image in images:
        path = image.with_suffix(".txt")
        original = path.read_text(encoding="utf-8") if path.is_file() else ""
        updated = original
        if find:
            updated = _replace_text(updated, find, replacement, ignore_case)
        if prefix.strip():
            updated = _with_prefix(updated, prefix, trigger, ignore_case)
        if suffix.strip():
            updated = _with_suffix(updated, suffix, ignore_case)
        if updated == original:
            continue
        changed += 1
        if write:
            path.write_text(updated, encoding="utf-8")
        if len(samples) < 6:
            before_tokens = re.findall(r"\s+|\w+|[^\w\s]", original)
            after_tokens = re.findall(r"\s+|\w+|[^\w\s]", updated)
            segments = [
                {"text": "".join(after_tokens[start:end]), "changed": tag != "equal"}
                for tag, _, _, start, end in SequenceMatcher(None, before_tokens, after_tokens, autojunk=False).get_opcodes()
                if start != end
            ]
            samples.append({"file": path.name, "before": original[:180], "after": updated[:180], "segments": segments})
    return {"changed": changed, "samples": samples}


def replace_captions(root: Path, name: str, find: str, replacement: str) -> int:
    if not find:
        raise DatasetError("Enter the text to replace.")
    dataset = dataset_dir(root, name)
    if not dataset.is_dir():
        raise DatasetError("Dataset folder not found.", 404)
    updated = 0
    for image in media_sources(dataset):
        path = image.with_suffix(".txt")
        if not path.is_file():
            continue
        text = path.read_text(encoding="utf-8")
        if find not in text:
            continue
        path.write_text(text.replace(find, replacement), encoding="utf-8")
        updated += 1
    return updated


def remove_image(root: Path, name: str, stem: str) -> None:
    dataset = dataset_dir(root, name)
    if not dataset.is_dir():
        raise DatasetError("Dataset folder not found.", 404)
    image = clip_by_stem(dataset, stem)
    discard_backup(dataset, image)
    image.unlink(missing_ok=True)
    image.with_suffix(".txt").unlink(missing_ok=True)
    mask_path_for(dataset, image).unlink(missing_ok=True)
    for extra in image.parent.glob(f"{escape_glob(image.stem)}-masklabel.*"):
        if extra.is_file() and extra.suffix.lower() in IMAGE_EXTENSIONS | {".txt", ".webp"} and _contained(dataset, extra):
            if is_mask_sidecar(extra) or extra.suffix.lower() == ".txt":
                extra.unlink()


def _clear_image_mask(dataset: Path, image: Path) -> None:
    target = mask_path_for(dataset, image)
    if not _contained(dataset, target):
        raise DatasetError("Mask is outside the dataset.")
    target.unlink(missing_ok=True)
    for extra in image.parent.iterdir():
        if (extra.is_file() and extra.stem.casefold() == f"{image.stem}-masklabel".casefold()
                and extra.suffix.lower() in IMAGE_EXTENSIONS | {".txt", ".webp"} and _contained(dataset, extra)):
            extra.unlink()


def clear_image_masks(root: Path, name: str, filename: str | None = None) -> None:
    dataset = dataset_dir(root, name)
    if not dataset.is_dir():
        raise DatasetError("Dataset folder not found.", 404)
    images = [training_image_file(dataset, filename)] if filename is not None else training_images(dataset)
    if any(not _contained(dataset, image) for image in images):
        raise DatasetError("Picture is outside the dataset.")
    for image in images:
        _clear_image_mask(dataset, image)


def delete_dataset(root: Path, name: str) -> None:
    path = dataset_dir(root, name)
    if (root.resolve() / name).is_symlink():
        raise DatasetError("Refusing to delete a linked dataset folder.")
    if not path.is_dir():
        raise DatasetError("Dataset folder not found.", 404)
    shutil.rmtree(path)


def archive_datasets(root: Path, archives: Path, names: list[str]) -> list[str]:
    if not names:
        raise DatasetError("Select datasets to archive.")
    moved: list[str] = []
    archives.mkdir(parents=True, exist_ok=True)
    for name in names:
        source = dataset_dir(root, name)
        if not source.is_dir():
            raise DatasetError(f"{name} is not on the shelf.", 404)
        destination = (archives.resolve() / source.name).resolve()
        if destination.parent != archives.resolve():
            raise DatasetError("That name is not allowed.")
        if destination.exists():
            raise DatasetError(f"An archived dataset named {name} already exists.", 409)
        shutil.move(str(source), str(destination))
        moved.append(source.name)
    return moved


def dataset_archive_dir(archives_root: Path) -> Path:
    """Dataset archives live in Archives/Datasets, beside Archives/Jobs."""
    return archives_root / "Datasets"


def _is_archived_job(path: Path) -> bool:
    return (path / JOB_SETTINGS_FILE_NAME).is_file()


def _is_job_bucket(path: Path) -> bool:
    """True for a Jobs folder whose children are archived jobs, not a dataset."""
    if path.name != "Jobs" or not path.is_dir():
        return False
    try:
        children = [child for child in path.iterdir() if child.is_dir()]
    except OSError:
        return False
    return any(_is_archived_job(child) for child in children)


def list_archives(archives: Path) -> list[dict[str, object]]:
    rows: list[dict[str, object]] = []
    for item in list_datasets(archives):
        path = archives / str(item["name"])
        if _is_archived_job(path) or _is_job_bucket(path):
            continue
        rows.append(item)
    return rows


def restore_datasets(root: Path, archives: Path, names: list[str]) -> list[str]:
    if not names:
        raise DatasetError("Select datasets to restore.")
    restored: list[str] = []
    root.mkdir(parents=True, exist_ok=True)
    for name in names:
        source = dataset_dir(archives, name)
        if _is_archived_job(source) or _is_job_bucket(source):
            raise DatasetError(f"{name} is an archived job, not a dataset.")
        if not source.is_dir():
            raise DatasetError(f"{name} is not in the archive.", 404)
        destination = dataset_dir(root, name)
        if destination.exists():
            raise DatasetError(f"{name} is already on the shelf.", 409)
        shutil.move(str(source), str(destination))
        restored.append(name)
    return restored
