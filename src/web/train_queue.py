"""The browser queue. Jobs are the same folders the desktop trainer reads under Jobs/."""
from __future__ import annotations

import json
import array
import hashlib
import logging
import re
import shutil
import subprocess
import threading
from functools import wraps
from pathlib import Path
from typing import Callable, Concatenate, ParamSpec, TypeVar
from urllib.parse import quote

from PIL import Image, ImageDraw, ImageOps

from ..captioners import training_captioner_guard
from ..dataset_masks import reset_masked_choice, set_masked_choice
from ..launcher_shared import (
    DATASET_NAME_PATTERN,
    DEFAULT_PRODIGY_OPTIMIZER_ARGS,
    JOB_SETTINGS_FILE_NAME,
    JOBS_ORDER_FILE_NAME,
    JOB_PROGRESS_FILE_NAME,
    dataset_audio_files,
    dataset_image_files,
    dataset_video_files,
    is_valid_folder_name,
)
from .train_view import parse_progress_line
from .datasets import DatasetError, read_media

Runner = Callable[[dict[str, str], Callable[[str], None], Callable[[], bool]], int]
P = ParamSpec("P")
R = TypeVar("R")
_CHECKPOINT_STEP = re.compile(r"step0*(\d+)", re.IGNORECASE)
_ELEMENT_STEP = re.compile(r"^(?P<base>.+?)(?:-resume)?-step\d{8}(?:-state)?(?:\.safetensors)?$", re.IGNORECASE)
_JOB_THUMBNAIL = "thumbnail.png"
_logger = logging.getLogger(__name__)


def _element_base(path: Path) -> str | None:
    match = _ELEMENT_STEP.match(path.name)
    if match:
        return match.group("base")
    if path.is_file() and path.suffix.casefold() == ".safetensors":
        match = re.match(r"^(?P<base>.+?)(?:-resume)?\.safetensors$", path.name, re.IGNORECASE)
        if match:
            return match.group("base")
    if path.is_dir():
        match = re.match(r"^(?P<base>.+?)(?:-resume)?-state$", path.name, re.IGNORECASE)
        if match:
            return match.group("base")
    return None


def _renamed_element_name(name: str, source: str, target: str) -> str:
    for ending in (
        "-resume-step",
        "-step",
        "-resume-state",
        "-state",
        "-resume.safetensors",
        ".safetensors",
    ):
        prefix = source + ending
        if name.startswith(prefix):
            return target + name[len(source):]
    return name


def job_archive_dirs(archives_root: Path) -> list[Path]:
    """Job archives live in Archives/Jobs.

    Older builds nested them in Archives/Datasets/Jobs. Those still restore,
    and dataset restore does not list them.
    """
    primary = archives_root / "Jobs"
    legacy = archives_root / "Datasets" / "Jobs"
    folders = [primary]
    try:
        same = legacy.resolve() == primary.resolve()
    except OSError:
        same = False
    if not same and legacy.is_dir():
        folders.append(legacy)
    return folders


def checkpoint_step(filename: str) -> int | None:
    """Step number in a checkpoint name, or None for the finished file."""
    match = _CHECKPOINT_STEP.search(Path(filename).name)
    if not match:
        return None
    return int(match.group(1))


def comfy_loras_dir(comfy_path: str, *, create: bool = True) -> Path:
    raw = (comfy_path or "").strip()
    if not raw:
        raise DatasetError("Set the ComfyUI models folder in Settings before Send to Comfy.")
    root = Path(raw).expanduser()
    dest = root if root.name.casefold() == "loras" else root / "loras"
    if create:
        dest.mkdir(parents=True, exist_ok=True)
    return dest


def comfy_job_dir(comfy_path: str, name: str, *, create: bool = True) -> Path:
    if not is_valid_folder_name(name):
        raise DatasetError("Invalid job name.")
    root = (comfy_loras_dir(comfy_path, create=create) / "training").resolve()
    dest = (root / name).resolve()
    if dest.parent != root:
        raise DatasetError("The ComfyUI job folder must be inside the LoRA folder.")
    if create:
        dest.mkdir(parents=True, exist_ok=True)
    return dest


def _text(value: object, default: str = "") -> str:
    if value is None:
        return default
    return str(value).strip()


def _flag(value: object, default: str = "0") -> str:
    if isinstance(value, bool):
        return "1" if value else "0"
    text = _text(value, default).lower()
    return "1" if text in {"1", "true", "yes", "on"} else "0"


def _locked(method: Callable[Concatenate["TrainQueue", P], R]) -> Callable[Concatenate["TrainQueue", P], R]:
    @wraps(method)
    def wrapped(self: "TrainQueue", *args: P.args, **kwargs: P.kwargs) -> R:
        with self._lock:
            return method(self, *args, **kwargs)
    return wrapped


class TrainQueue:
    def __init__(self, jobs_root: Path, datasets_root: Path, runner: Runner | None = None) -> None:
        self.jobs_root = jobs_root
        self.datasets_root = datasets_root
        self._runner = runner or _run_saved_job
        self._lock = threading.RLock()
        self._cancel = threading.Event()
        self._thread: threading.Thread | None = None
        self._lines: list[str] = []
        self._base = 0
        self._seq = 0
        self._state = "idle"
        self._name = ""
        self._play = False
        self._progress: dict[str, object] | None = None
        self._loss: list[float] = []
        self._error = ""
        self._legacy_thumbnail_attempts: set[str] = set()

    def list_jobs(self) -> list[dict[str, object]]:
        order = self._order()
        found: dict[str, dict[str, object]] = {}
        if self.jobs_root.is_dir():
            for child in self.jobs_root.iterdir():
                if not child.is_dir():
                    continue
                path = child / JOB_SETTINGS_FILE_NAME
                if not path.is_file():
                    continue
                try:
                    raw = json.loads(path.read_text(encoding="utf-8"))
                except (OSError, json.JSONDecodeError):
                    continue
                if isinstance(raw, dict):
                    found[child.name] = self._view(raw)
        names = [name for name in order if name in found]
        names.extend(sorted(name for name in found if name not in names))
        return [found[name] for name in names]

    def create_jobs(self, specs: list[object]) -> list[dict[str, object]]:
        if not isinstance(specs, list) or not specs:
            raise DatasetError("Expected one or more jobs.")
        created: list[dict[str, object]] = []
        for spec in specs:
            if not isinstance(spec, dict):
                raise DatasetError("A job must be an object.")
            job = self._job_from_spec(spec)
            self._write(job)
            self._save_thumbnail(job)
            created.append(self._view(job))
        return created

    def job_settings(self, name: str) -> dict[str, str]:
        job = self._read(name)
        job["status"] = self._status_after_edit({**job, "hold": "0"})
        return job

    @_locked
    def edit_job(self, name: str, spec: dict[str, object]) -> dict[str, object]:
        self._ensure_not_running(name)
        current = self._read(name)
        requested_name = _text(spec.get("name"))
        if not is_valid_folder_name(requested_name):
            raise DatasetError("Job name must be a valid folder name.")
        if requested_name != name:
            for folder in self.jobs_root.iterdir():
                if folder.name != name and folder.name.casefold() == requested_name.casefold():
                    raise DatasetError("A job folder with this name already exists.", 409)
        if self._status_after_edit({**current, "hold": "0"}) == "resume" and (
            _text(spec.get("model")) != current.get("model")
            or _text(spec.get("network"), "lora") != current.get("network_type", "lora")
        ):
            raise DatasetError("Model and network cannot be changed for a resumable job.")
        fields = self._job_from_spec(spec, existing_name=name)
        updated = {**current, **fields}
        if "hold" in current:
            updated["hold"] = current["hold"]
        if requested_name == name:
            for key in ("id", "job_name", "training_name", "training_dir", "output_dir"):
                if key in current:
                    updated[key] = current[key]
        if "ltx_gemma_load_in_4bit" not in spec and "ltx_gemma_load_in_4bit" in current:
            updated["ltx_gemma_load_in_4bit"] = current["ltx_gemma_load_in_4bit"]
        updated["status"] = current.get("status", "queued")
        if requested_name == name:
            updated["status"] = self._status_after_edit(updated)
            self._write(updated)
        else:
            self._rename_job(name, requested_name, current, updated)
        if current.get("datasets_json") != updated.get("datasets_json"):
            self._save_thumbnail(updated, replace=True)
        else:
            self._save_thumbnail(updated)
        return self._view(updated)

    def _save_thumbnail(
        self, job: dict[str, str], *, replace: bool = False,
        job_folder: Path | None = None, archived_datasets: Path | None = None,
    ) -> None:
        from .datasets import media_sources
        from ..dataset_audio import ffmpeg_executable
        from ..launcher_shared import VALID_IMAGE_EXTENSIONS, VALID_VIDEO_EXTENSIONS

        name = job["training_name"]
        target = (job_folder or self.jobs_root / name) / _JOB_THUMBNAIL
        if target.is_file() and not replace:
            return
        try:
            entries = json.loads(job.get("datasets_json") or "[]")
            for entry in entries:
                dataset_name = _text(entry.get("name")) if isinstance(entry, dict) else _text(entry)
                if not DATASET_NAME_PATTERN.fullmatch(dataset_name):
                    continue
                dataset = self.datasets_root / dataset_name
                if not dataset.is_dir() and archived_datasets is not None:
                    dataset = archived_datasets / dataset_name
                if not dataset.is_dir():
                    continue
                sources = media_sources(dataset)
                if not sources:
                    continue
                source = sources[0]
                if source.suffix.lower() in VALID_IMAGE_EXTENSIONS:
                    with Image.open(source) as image:
                        preview = ImageOps.exif_transpose(image).convert("RGB")
                        preview.thumbnail((256, 256))
                elif source.suffix.lower() in VALID_VIDEO_EXTENSIONS:
                    from io import BytesIO
                    from .server import video_thumbnail
                    stat = source.stat()
                    with Image.open(BytesIO(video_thumbnail(str(source), stat.st_mtime_ns, stat.st_size))) as image:
                        preview = image.convert("RGB")
                        preview.thumbnail((256, 256))
                else:
                    result = subprocess.run(
                        [ffmpeg_executable(), "-nostdin", "-loglevel", "error", "-i", str(source),
                         "-t", "30", "-ac", "1", "-ar", "8000", "-f", "s16le", "-"],
                        capture_output=True, timeout=30, check=False,
                    )
                    if result.returncode:
                        raise RuntimeError(result.stderr.decode(errors="replace")[-500:] or "Could not read audio.")
                    samples = array.array("h")
                    samples.frombytes(result.stdout[:len(result.stdout) // 2 * 2])
                    width = max(1, (len(samples) + 255) // 256)
                    preview = Image.new("RGB", (256, 144), "#161b22")
                    draw = ImageDraw.Draw(preview)
                    for x in range(256):
                        chunk = samples[x * width:(x + 1) * width]
                        peak = max((abs(value) for value in chunk), default=0) / 32768
                        height = min(70, max(1, round(peak * 70)))
                        draw.line((x, 72 - height, x, 72 + height), fill="#6ba6ff")
                temporary = target.with_name(f"{target.name}.partial")
                try:
                    preview.save(temporary, format="PNG")
                    temporary.replace(target)
                finally:
                    temporary.unlink(missing_ok=True)
                return
            if replace:
                target.unlink(missing_ok=True)
        except (OSError, ValueError, RuntimeError, DatasetError, subprocess.SubprocessError) as exc:
            _logger.warning("Could not save thumbnail for job %s: %s", name, exc)

    @_locked
    def snapshot_dataset_thumbnails(self, names: list[str], archives_root: Path) -> None:
        wanted = set(names)
        for job in self.list_jobs():
            if wanted.intersection(job["datasets"]):
                self._save_thumbnail(self._read(str(job["name"])))
        for root in job_archive_dirs(archives_root):
            if not root.is_dir():
                continue
            for folder in root.iterdir():
                settings = folder / JOB_SETTINGS_FILE_NAME
                if not folder.is_dir() or folder.is_symlink() or not settings.is_file():
                    continue
                try:
                    raw = json.loads(settings.read_text(encoding="utf-8"))
                    entries = json.loads(raw.get("datasets_json") or "[]")
                    dataset_names = {_text(item.get("name")) if isinstance(item, dict) else _text(item) for item in entries}
                    if wanted.intersection(dataset_names):
                        self._save_thumbnail(raw, job_folder=folder)
                except (OSError, ValueError, TypeError, AttributeError, KeyError) as exc:
                    _logger.warning("Could not inspect archived job %s for a thumbnail: %s", folder.name, exc)

    def job_thumbnail(self, name: str) -> Path:
        self._read(name)
        folder = self._training_dir(name)
        path = folder / _JOB_THUMBNAIL
        if path.is_symlink() or not path.is_file():
            raise DatasetError("Job thumbnail not found.", 404)
        return path

    @_locked
    def restore_legacy_thumbnails(self, archives_root: Path) -> None:
        from .datasets import dataset_archive_dir
        archived = dataset_archive_dir(archives_root)
        if not archived.is_dir():
            return
        for job in self.list_jobs():
            name = str(job["name"])
            if name in self._legacy_thumbnail_attempts or (self.jobs_root / name / _JOB_THUMBNAIL).is_file():
                continue
            missing = [dataset for dataset in job["datasets"] if not (self.datasets_root / dataset).is_dir()]
            if any((archived / dataset).is_dir() for dataset in missing):
                self._legacy_thumbnail_attempts.add(name)
                self._save_thumbnail(self._read(name), archived_datasets=archived)

    def _rename_job(self, name: str, new_name: str, current: dict[str, str], updated: dict[str, str]) -> None:
        source = self._training_dir(name)
        output = self._maintenance_output_dir(current, source, name)
        destination = self.jobs_root / new_name
        order = [str(job["name"]) for job in self.list_jobs()]
        original_order = self._order()
        settings = (source / JOB_SETTINGS_FILE_NAME).read_bytes()
        renames: list[tuple[str, str]] = []
        if output.is_dir():
            names = {item.name.casefold() for item in output.iterdir()}
            targets: set[str] = set()
            for item in output.iterdir():
                base = _element_base(item)
                if not base:
                    continue
                if base.casefold() == name.casefold():
                    target_base = new_name
                elif base.casefold() == f"{name}_Klein".casefold():
                    target_base = f"{new_name}_Klein"
                else:
                    continue
                new_item = _renamed_element_name(item.name, base, target_base)
                if new_item == item.name:
                    continue
                if (item.is_symlink() or new_item.casefold() in targets
                        or (new_item.casefold() in names and new_item.casefold() != item.name.casefold())):
                    raise DatasetError(f"Cannot rename job output {item.name}: target exists or source is a link.")
                renames.append((item.name, new_item))
                targets.add(new_item.casefold())
        moved: list[tuple[str, str]] = []
        try:
            source.rename(destination)
            for old, new in renames:
                (destination / "output" / old).rename(destination / "output" / new)
                moved.append((old, new))
            updated.update(
                id=new_name, job_name=new_name, training_name=new_name,
                training_dir=str(destination), output_dir=str(destination / "output"),
            )
            updated["status"] = self._status_after_edit(updated)
            self._write(updated)
            self._save_order([new_name if item == name else item for item in order])
        except Exception as exc:
            try:
                if destination.exists() and not source.exists():
                    for old, new in reversed(moved):
                        (destination / "output" / new).rename(destination / "output" / old)
                    (destination / JOB_SETTINGS_FILE_NAME).write_bytes(settings)
                    destination.rename(source)
                self._save_order(original_order)
            except OSError as rollback_error:
                raise DatasetError(f"Job rename failed: {exc}. Rollback also failed: {rollback_error}") from exc
            raise DatasetError(f"Could not rename job: {exc}") from exc

    def _status_after_edit(self, job: dict[str, str]) -> str:
        name = job.get("training_name") or job.get("job_name") or ""
        if self._state == "running" and self._name == name:
            return "running"
        if self._has_name_mismatch(job):
            return "broken"
        training_dir = Path(job.get("training_dir") or self.jobs_root / name)
        output_dir = Path(job.get("output_dir") or training_dir / "output")
        step = 0
        progress = training_dir / JOB_PROGRESS_FILE_NAME
        if progress.is_file():
            try:
                payload = json.loads(progress.read_text(encoding="utf-8"))
                if isinstance(payload, dict):
                    step = max(0, _int(payload.get("completed_step"), 0))
            except (OSError, json.JSONDecodeError) as exc:
                raise DatasetError(f"Could not read job progress: {exc}") from exc
        has_resume = step > 0
        if output_dir.is_dir():
            pattern = re.compile(rf"^{re.escape(name)}(?:_Klein)?(?:-resume)?-step(\d+)(?:\.safetensors|-state)$", re.IGNORECASE)
            for item in output_dir.iterdir():
                match = pattern.match(item.name)
                if match and (item.is_file() or item.is_dir()):
                    step = max(step, int(match.group(1)))
                    has_resume = True
                elif item.is_dir() and item.name.casefold() in {f"{name}-state".casefold(), f"{name}-resume-state".casefold()} and (item / "scheduler.bin").is_file():
                    has_resume = True
        target = max(1, _int(job.get("train_steps"), 1000))
        finished = any((output_dir / f"{base}.safetensors").is_file() for base in (name, f"{name}_Klein"))
        if (has_resume and step >= target) or (finished and not has_resume):
            return "done"
        if job.get("hold") == "1":
            return "paused"
        if has_resume:
            return "resume"
        return job.get("status", "queued") if job.get("status") in {"queued", "failed"} else "queued"

    @_locked
    def duplicate_job(self, name: str) -> dict[str, object]:
        source = self._read(name)
        duplicate_name = self._unused_name(f"{name}_copy")
        try:
            datasets = json.loads(source.get("datasets_json", "[]"))
        except json.JSONDecodeError as exc:
            raise DatasetError(f"Source job has an unreadable dataset list: {exc}") from exc
        if not isinstance(datasets, list) or not datasets:
            raise DatasetError("Source job has no datasets.")
        for item in datasets:
            dataset_name = _text(item.get("name")) if isinstance(item, dict) else _text(item)
            if not DATASET_NAME_PATTERN.fullmatch(dataset_name):
                raise DatasetError(f"Invalid dataset name: {dataset_name}.")
        duplicate = dict(source)
        duplicate.update(
            id=duplicate_name,
            job_name=duplicate_name,
            training_name=duplicate_name,
            training_dir=str(self.jobs_root / duplicate_name),
            output_dir=str(self.jobs_root / duplicate_name / "output"),
            status="queued",
            hold="0",
        )
        self._write(duplicate)
        original_thumbnail = self.jobs_root / name / _JOB_THUMBNAIL
        if original_thumbnail.is_file() and not original_thumbnail.is_symlink():
            shutil.copy2(original_thumbnail, self.jobs_root / duplicate_name / _JOB_THUMBNAIL)
        else:
            self._save_thumbnail(duplicate)
        order = self._order()
        if duplicate_name in order:
            order.remove(duplicate_name)
        try:
            order.insert(order.index(name) + 1, duplicate_name)
        except ValueError:
            order.append(duplicate_name)
        self._save_order(order)
        return self._view(duplicate)

    @_locked
    def force_recache(self, name: str) -> dict[str, int]:
        self._ensure_not_running(name)
        training_dir = self._training_dir(name)
        cache_dirs = self._cache_dirs(training_dir)
        if not cache_dirs:
            raise DatasetError(f"No cache folders found for '{name}'.")
        files = 0
        folders = 0
        for cache_dir in cache_dirs:
            removed_files, removed_folders = self._clear_directory(cache_dir)
            files += removed_files
            folders += removed_folders
        return {"files": files, "folders": folders}

    @_locked
    def reset_job(self, name: str) -> dict[str, int]:
        self._ensure_not_running(name)
        job = self._read(name)
        training_dir = self._training_dir(name)
        output_dir = self._maintenance_output_dir(job, training_dir, name)
        cache_dirs = self._cache_dirs(training_dir)
        logs_dir = training_dir / "logs"
        if logs_dir.is_symlink():
            raise DatasetError("Refusing to remove a linked job logs folder.")
        files = 0
        folders = 0
        if output_dir.is_dir():
            removed_files, removed_folders = self._clear_directory(output_dir)
            files += removed_files
            folders += removed_folders
        for cache_dir in cache_dirs:
            removed_files, removed_folders = self._clear_directory(cache_dir)
            files += removed_files
            folders += removed_folders
        if logs_dir.is_dir():
            shutil.rmtree(logs_dir)
            folders += 1
        for filename in (JOB_PROGRESS_FILE_NAME, "training_args.toml"):
            target = training_dir / filename
            if target.is_file() or target.is_symlink():
                target.unlink()
                files += 1
        job["status"] = "paused" if job.get("hold") == "1" else "queued"
        self._write(job)
        return {"files": files, "folders": folders}

    @_locked
    def fix_lora_names(self, name: str) -> dict[str, int]:
        self._ensure_not_running(name)
        job = self._read(name)
        output_dir = self._maintenance_output_dir(job, self._training_dir(name), name)
        if not output_dir.is_dir():
            raise DatasetError("Job output folder not found.")
        target = job.get("training_name", "").strip() or name
        counts: dict[str, int] = {}
        for item in output_dir.iterdir():
            base = _element_base(item)
            if base:
                counts[base] = counts.get(base, 0) + 1
        if not counts or any(base.casefold() == target.casefold() for base in counts):
            return {"renamed": 0, "conflicts": 0}
        source = max(counts, key=counts.get)
        renamed = 0
        conflicts = 0
        for item in sorted(output_dir.iterdir(), key=lambda path: path.name.casefold()):
            new_name = _renamed_element_name(item.name, source, target)
            if new_name == item.name:
                continue
            destination = item.with_name(new_name)
            if destination.exists():
                conflicts += 1
                continue
            item.rename(destination)
            renamed += 1
        if renamed:
            job["status"] = self._status_after_edit(job)
            self._write(job)
        return {"renamed": renamed, "conflicts": conflicts}

    def _ensure_not_running(self, name: str) -> None:
        with self._lock:
            if self._state == "running" and self._name == name:
                raise DatasetError("Stop the running job before changing it.")

    def _ensure_inside_jobs(self, path: Path, name: str) -> Path:
        root = self.jobs_root.resolve()
        resolved = path.expanduser().resolve()
        try:
            resolved.relative_to(root)
        except ValueError as exc:
            raise DatasetError(f"Refusing to modify a path outside the Jobs folder for {name}.") from exc
        if resolved == root:
            raise DatasetError("Refusing to modify the Jobs root.")
        return resolved

    def _training_dir(self, name: str) -> Path:
        job = self._read(name)
        expected = self.jobs_root / name
        path = Path(job.get("training_dir") or expected)
        if expected.is_symlink() or self._ensure_inside_jobs(path, name) != expected.resolve():
            raise DatasetError(f"Refusing to modify a different training folder for {name}.")
        return path.resolve()

    def _maintenance_output_dir(self, job: dict[str, str], training_dir: Path, name: str) -> Path:
        expected = training_dir / "output"
        path = Path(job.get("output_dir") or expected)
        if expected.is_symlink() or path.expanduser().resolve() != expected:
            raise DatasetError(f"Refusing to modify a nonstandard output folder for {name}.")
        return expected

    def _cache_dirs(self, training_dir: Path) -> list[Path]:
        if not training_dir.is_dir():
            return []
        candidates = [
            path for path in training_dir.iterdir()
            if (path.is_dir() or path.is_symlink()) and (path.name == "cache" or path.name.startswith("cache_"))
        ]
        if any(path.is_symlink() for path in candidates):
            raise DatasetError("Refusing to clear a linked cache folder.")
        return sorted(
            candidates,
            key=lambda path: path.name.casefold(),
        )

    def _clear_directory(self, directory: Path) -> tuple[int, int]:
        self._ensure_inside_jobs(directory, directory.name)
        files = 0
        folders = 0
        for child in list(directory.iterdir()):
            if child.is_symlink() or not child.is_dir():
                child.unlink()
                files += 1
            else:
                self._ensure_inside_jobs(child, directory.name)
                shutil.rmtree(child)
                folders += 1
        return files, folders

    def archive_finished(self, archives_root: Path, names: list[str]) -> list[str]:
        """Move the named jobs into Archives/Jobs.

        Only those names are archived. An empty list archives nothing.
        The enable checkbox is not a selection: callers pass highlighted rows.
        """
        if not isinstance(names, list):
            raise DatasetError("Expected a list of jobs.")
        requested: list[str] = []
        seen: set[str] = set()
        for raw in names:
            name = str(raw).strip()
            if not name or name in seen:
                continue
            if not is_valid_folder_name(name):
                raise DatasetError("That name is not allowed.")
            seen.add(name)
            requested.append(name)
        if not requested:
            raise DatasetError("Select at least one job first.")

        known = {str(job["name"]): job for job in self.list_jobs()}
        missing = [name for name in requested if name not in known]
        if missing:
            raise DatasetError(f"{missing[0]} is not in the queue.", 404)
        running = [name for name in requested if known[name].get("status") == "running"]
        if running:
            raise DatasetError("Stop the running job before archiving it.")

        destination = archives_root / "Jobs"
        destination.mkdir(parents=True, exist_ok=True)
        for name in requested:
            if (destination / name).exists():
                raise DatasetError(f"{name} is already in the archive.")

        moved: list[str] = []
        for name in requested:
            source = self.jobs_root / name
            if not source.is_dir():
                raise DatasetError(f"{name} is not in the queue.", 404)
            self._save_thumbnail(self._read(name))
            shutil.move(str(source), str(destination / name))
            moved.append(name)
        self._save_order([str(job["name"]) for job in self.list_jobs()])
        return moved

    def start(self) -> dict[str, object]:
        with self._lock:
            if self._thread is not None and self._thread.is_alive():
                raise DatasetError("A job is already running.", 409)
            name = self._next_runnable()
            if name is None:
                raise DatasetError("Nothing queued.")
            self._play = True
            self._lines = []
            self._base = 0
            self._seq = 0
            self._claim(name)
            self._thread = threading.Thread(target=self._play_loop, args=(name,), daemon=True)
            self._thread.start()
        return self.run_snapshot(0)

    def stop(self) -> dict[str, object]:
        with self._lock:
            if self._state != "running":
                raise DatasetError("Nothing is running.")
            # Toolbar stop ends the queue. The row Stop button leaves play on so the next job starts.
            self._play = False
            self._cancel.set()
            self._note("Stopping…")
        return self.run_snapshot(0)

    def hold(self, name: str, held: bool) -> dict[str, object]:
        with self._lock:
            running = self._name if self._state == "running" else ""
        if name == running:
            raise DatasetError("A running job stays until Stop.")
        stored = self._read(name)
        status = stored.get("status") or "queued"
        if status == "done":
            raise DatasetError("A finished job stays in the list until you archive it.")
        stored["hold"] = "1" if held else "0"
        if held and status in {"queued", "failed", "resume", "running"}:
            stored["status"] = "paused"
        elif not held and status in {"paused", "failed", "cancelled"}:
            stored["status"] = "queued"
        self._write(stored)
        return self._view(stored)

    def delete_job(self, name: str) -> None:
        with self._lock:
            if self._state == "running" and self._name == name:
                raise DatasetError("Stop the running job before deleting it.")
        folder = self.jobs_root / name
        if not (folder / JOB_SETTINGS_FILE_NAME).is_file():
            raise DatasetError("Job not found.", 404)
        shutil.rmtree(folder)
        self._save_order([str(job["name"]) for job in self.list_jobs()])

    def list_archived(self, archives_root: Path) -> list[str]:
        names: set[str] = set()
        for folder in job_archive_dirs(archives_root):
            if not folder.is_dir():
                continue
            for child in folder.iterdir():
                if child.is_dir() and (child / JOB_SETTINGS_FILE_NAME).is_file():
                    names.add(child.name)
        return sorted(names, key=str.casefold)

    def _archived_job(self, archives_root: Path, name: str) -> Path | None:
        for folder in job_archive_dirs(archives_root):
            source = folder / name
            if (source / JOB_SETTINGS_FILE_NAME).is_file():
                return source
        return None

    def restore_jobs(self, archives_root: Path, names: list[str]) -> list[str]:
        restored: list[str] = []
        for raw in names:
            name = str(raw).strip()
            if not is_valid_folder_name(name):
                raise DatasetError("That name is not allowed.")
            source = self._archived_job(archives_root, name)
            target = self.jobs_root / name
            if source is None:
                raise DatasetError(f"{name} is not in the archive.", 404)
            if target.exists():
                raise DatasetError(f"{name} is already in the queue.")
            self.jobs_root.mkdir(parents=True, exist_ok=True)
            shutil.move(str(source), str(target))
            from .datasets import dataset_archive_dir
            self._save_thumbnail(self._read(name), archived_datasets=dataset_archive_dir(archives_root))
            restored.append(name)
        self._save_order([str(job["name"]) for job in self.list_jobs()])
        return restored

    def reorder(self, names: list[str]) -> list[dict[str, object]]:
        current = [str(job["name"]) for job in self.list_jobs()]
        wanted = [str(name).strip() for name in names if str(name).strip()]
        if sorted(wanted) != sorted(current):
            raise DatasetError("Queue order must list every current job once.")
        self._save_order(wanted)
        return self.list_jobs()

    def stop_one(self, name: str) -> dict[str, object]:
        with self._lock:
            if self._state == "running" and self._name == name:
                # Same as the desktop row stop: pause this job and keep the queue moving.
                stored = self._read(name)
                stored["hold"] = "1"
                self._write(stored)
                self._cancel.set()
                self._note("Stopping…")
                return self.run_snapshot(0)
        stored = self._read(name)
        if stored.get("status") == "done":
            raise DatasetError("That job already finished.")
        stored["status"] = "cancelled"
        stored["hold"] = "0"
        self._write(stored)
        return self._view(stored)

    def list_loras(self, name: str) -> list[str]:
        folder = self._output_dir(name)
        if not folder.is_dir():
            return []
        return sorted(
            (path.name for path in folder.iterdir() if path.is_file() and path.suffix.lower() == ".safetensors"),
            key=str.casefold,
        )

    def _ema_sources(self, name: str, comfy_path: str = "") -> dict[str, Path]:
        folders = [self._output_dir(name).resolve()]
        if comfy_path.strip():
            folders.append(comfy_job_dir(comfy_path, name, create=False))
        sources: dict[str, Path] = {}
        for folder in folders:
            if not folder.is_dir():
                continue
            for path in folder.iterdir():
                if path.suffix.lower() != ".safetensors" or not path.is_file():
                    continue
                resolved = path.resolve()
                if resolved.parent != folder:
                    raise DatasetError(f"{path.name} is outside its EMA source folder.")
                sources.setdefault(path.name, resolved)
        return sources

    def ema_checkpoint_files(self, name: str, comfy_path: str = "") -> list[str]:
        """Every checkpoint that has a step number, earliest step first.

        The finished LoRA (no step number in the name) is left out, and so are
        earlier merges. Order is the training order, not a manual pick.
        """
        ranked: list[tuple[int, str]] = []
        for filename in self._ema_sources(name, comfy_path):
            step = checkpoint_step(filename)
            if step is None:
                continue
            ranked.append((step, filename))
        ranked.sort(key=lambda item: (item[0], item[1].casefold()))
        return [filename for _, filename in ranked]

    def ema_comfy_checkpoint_files(self, name: str, comfy_path: str = "") -> list[str]:
        local = self._output_dir(name).resolve()
        sources = self._ema_sources(name, comfy_path)
        return [filename for filename in self.ema_checkpoint_files(name, comfy_path)
                if sources[filename].parent != local]

    def send_to_comfy(self, name: str, action: str, comfy_path: str) -> dict[str, object]:
        if action not in {"copy", "move"}:
            raise DatasetError("Choose Copy or Move.")
        stored = self._read(name)
        if stored.get("status") == "running":
            raise DatasetError("Stop the job before sending its LoRAs to ComfyUI.")
        folder = self._output_dir(name).resolve()
        files = self.list_loras(name)
        if not files:
            raise DatasetError(f"{name} has no LoRA files in its output folder.")
        dest = comfy_job_dir(comfy_path, name)
        sources = [(folder / filename).resolve() for filename in files]
        for source in sources:
            if source.parent != folder:
                raise DatasetError(f"{source.name} is outside this job's output folder.")
        transferred: list[str] = []
        skipped: list[str] = []
        for source in sources:
            if (dest / source.name).exists() or (dest / source.name).is_symlink():
                skipped.append(source.name)
                self._note(f"Send to Comfy: skipped existing destination {dest / source.name}; source retained.")
                continue
            target = dest / source.name
            if action == "move":
                shutil.move(str(source), str(target))
            else:
                shutil.copy2(source, target)
            self._note(f"Send to Comfy: {action} {source} → {target}")
            transferred.append(source.name)
        return {"files": transferred, "skipped": skipped, "destination": str(dest), "action": action}

    def merge_loras(
        self,
        name: str,
        files: list[str] | None,
        preset: str,
        mode: str,
        *,
        send_to_comfy: bool = False,
        comfy_path: str = "",
    ) -> dict[str, str]:
        from ..lora_merge_utils import next_merged_output_path, post_hoc_ema_mode_args_for_preset
        from .. import app_settings
        from ..runtime_config import runtime_config_for_model
        from ..train_utils import run_command

        folder = self._output_dir(name).resolve()
        sources = self._ema_sources(name, comfy_path)
        chosen: list[Path] = []
        keep_order = False
        if files is not None:
            for item in files:
                filename = str(item)
                path = sources.get(filename)
                if path is None:
                    raise DatasetError(f"{item} is not in this job's output or configured ComfyUI folder.")
                chosen.append(path)
            if len(set(chosen)) != len(chosen):
                raise DatasetError("Choose distinct checkpoints to merge.")
            if all(checkpoint_step(path.name) is not None for path in chosen):
                chosen.sort(key=lambda path: (checkpoint_step(path.name), path.name.casefold()))
                keep_order = True
        else:
            keep_order = True
            for filename in self.ema_checkpoint_files(name, comfy_path):
                chosen.append(sources[filename])
        if len(chosen) < 2:
            raise DatasetError("This job needs at least two step checkpoints to merge.")
        dest_dir = comfy_job_dir(comfy_path, name) if send_to_comfy else None
        modes = post_hoc_ema_mode_args_for_preset(preset or "balanced")
        tokens = list(modes.get(mode) or modes["beta"])
        output = next_merged_output_path(name, dest_dir if dest_dir is not None else folder,
                                         mode or "beta", preset or "balanced", [path.name for path in chosen])
        output.parent.mkdir(parents=True, exist_ok=True)
        runtime = runtime_config_for_model(app_settings.load_settings(), "klein-base-9b")
        if runtime is None or runtime.musubi_python is None or not runtime.musubi_python.is_file():
            raise DatasetError("EMA Merge requires the trainer Python environment. Run the app setup first.")
        musubi_src = runtime.musubi_dir / "src"
        if not (musubi_src / "musubi_tuner").is_dir():
            raise DatasetError(f"EMA Merge requires the Musubi trainer sources at {musubi_src}. Check Settings → General.")
        command = [
            str(runtime.musubi_python),
            str(Path(__file__).resolve().parents[1] / "post_hoc_ema_compat.py"),
            "--musubi_src", str(musubi_src.resolve()),
            *[str(path) for path in chosen],
            "--output_file", str(output),
            *tokens,
        ]
        if keep_order:
            command.append("--no_sort")
        self._note(f"EMA Merge: {name} ({mode or 'beta'} / {preset or 'balanced'}), {len(chosen)} checkpoints.")
        self._note("EMA Merge sources: " + ", ".join(str(path) for path in chosen))
        run_command(
            command, cwd=runtime.musubi_dir, logger=self._note, stream_to_logger=True,
        )
        if not output.is_file():
            raise DatasetError(f"EMA Merge did not produce the expected output: {output.name}")
        self._note(f"EMA Merge saved {output}.")
        result = {"file": output.name}
        if dest_dir is not None:
            result["comfy"] = str(output)
        return result

    def output_folder(self, name: str) -> Path:
        """Absolute LoRA output folder for a job (created if missing)."""
        folder = self._output_dir(name)
        folder.mkdir(parents=True, exist_ok=True)
        return folder.resolve()

    def _output_dir(self, name: str) -> Path:
        stored = self._read(name)
        raw = stored.get("output_dir") or ""
        if raw:
            return Path(raw)
        training = stored.get("training_dir") or str(self.jobs_root / name)
        return Path(training) / "output"

    def run_snapshot(self, after: int) -> dict[str, object]:
        with self._lock:
            start = max(0, int(after) - self._base)
            return {
                "state": self._state,
                "name": self._name,
                "progress": self._progress,
                "loss": list(self._loss),
                "lines": self._lines[start:],
                "log_seq": self._base + len(self._lines),
                "error": self._error,
            }

    def _next_runnable(self) -> str | None:
        for job in self.list_jobs():
            if job.get("hold"):
                continue
            if job["status"] in {"queued", "failed", "resume"}:
                return str(job["name"])
        return None

    def _claim(self, name: str) -> None:
        stored = self._read(name)
        stored["status"] = "running"
        self._write(stored)
        self._cancel.clear()
        self._state = "running"
        self._name = name
        self._progress = None
        self._loss = []
        self._error = ""

    def _play_loop(self, name: str) -> None:
        outcome = "done"
        try:
            while name:
                outcome = self._run_current(name)
                with self._lock:
                    if self._name == name:
                        self._name = ""
                    if not self._play:
                        break
                    nxt = self._next_runnable()
                    if nxt is None:
                        self._play = False
                        break
                    name = nxt
                    self._claim(name)
        finally:
            with self._lock:
                self._play = False
                if self._state == "running":
                    self._state = outcome
                    self._name = ""

    def _run_current(self, name: str) -> str:
        job = self._read(name)
        choice = job.get("masked_loss") == "1"
        explicit = "masked_loss" in job
        token = set_masked_choice(choice if explicit else None)
        try:
            self._note("Unloading caption models before training…")
            with training_captioner_guard():
                output_dir = prepare_job_folder(self.jobs_root, self.datasets_root, job)
                # Re-read so a stop that landed during prep is not overwritten.
                job = self._read(name)
                job["output_dir"] = str(output_dir)
                job["training_dir"] = str(self.jobs_root / name)
                self._write(job)
                code = self._runner(job, self._note, self._cancel.is_set)
            if self._cancel.is_set():
                status = "cancelled"
                message = "Stopped."
            elif code == 0:
                status = "done"
                message = "Finished."
            else:
                status = "failed"
                message = self._error or "The trainer stopped."
        except Exception as exc:
            status = "failed"
            message = str(exc)
            self._note(message)
        finally:
            reset_masked_choice(token)
        stored = self._read(name)
        stored["status"] = status
        if status == "failed":
            # Desktop auto-holds failures so the queue moves on instead of retrying them.
            stored["hold"] = "1"
        self._write(stored)
        with self._lock:
            self._error = "" if status == "done" else message
            if message:
                self._note(message)
            if status == "failed":
                self._note(f"Paused failed job {name}.")
        if status == "cancelled":
            return "cancelled"
        if status == "done":
            return "done"
        return "error"

    def _note(self, message: str) -> None:
        text = str(message or "").strip()
        if not text:
            return
        logging.getLogger(__name__).info("%s", text)
        with self._lock:
            self._lines.append(text)
            self._seq += 1
            if len(self._lines) > 400:
                drop = len(self._lines) - 400
                del self._lines[:drop]
                self._base += drop
            parsed = parse_progress_line(text)
            if parsed is None:
                return
            self._progress = parsed
            loss = parsed.get("loss")
            if loss:
                try:
                    self._loss.append(float(str(loss)))
                except ValueError:
                    return
                self._loss = self._loss[-240:]

    def _job_from_spec(self, spec: dict[str, object], *, existing_name: str | None = None) -> dict[str, str]:
        name = _text(spec.get("name"))
        if not is_valid_folder_name(name):
            raise DatasetError("Job name must use letters, numbers, _ and -.")
        if existing_name is None:
            name = self._unused_name(name)
        raw_datasets = spec.get("datasets")
        if not isinstance(raw_datasets, list) or not raw_datasets:
            raise DatasetError("Choose at least one dataset.")
        datasets: list[dict[str, object]] = []
        repeats = max(1, _int(spec.get("repeats"), 1))
        for item in raw_datasets:
            if isinstance(item, dict):
                dataset_name = _text(item.get("name"))
                item_repeats = max(1, _int(item.get("repeats"), repeats))
            else:
                dataset_name = _text(item)
                item_repeats = repeats
            if not DATASET_NAME_PATTERN.fullmatch(dataset_name):
                raise DatasetError(f"Unknown dataset {dataset_name}.")
            if not (self.datasets_root / dataset_name).is_dir():
                raise DatasetError(f"Dataset folder not found: {dataset_name}.", 404)
            datasets.append({"name": dataset_name, "num_repeats": item_repeats})
        model = _text(spec.get("model"))
        if not model:
            raise DatasetError("Choose a model.")
        ltx_mode = _text(spec.get("ltx_mode"), "video")
        if ltx_mode == "Image Training":
            ltx_mode = "video"
        elif ltx_mode == "Audio Training":
            ltx_mode = "audio"
        optimizer = _text(spec.get("optimizer"), "adamw8bit")
        optimizer_args = _text(spec.get("optimizer_args"))
        learning_rate = _text(spec.get("learning_rate") or spec.get("lr"), "1e-4")
        if optimizer == "prodigy":
            learning_rate = "1"
            if not optimizer_args:
                optimizer_args = DEFAULT_PRODIGY_OPTIMIZER_ARGS
        masked = spec.get("masked")
        job: dict[str, str] = {
            "id": name,
            "job_name": name,
            "training_name": name,
            "dataset_name": str(datasets[0]["name"]),
            "datasets_json": json.dumps(datasets),
            "model": model,
            "status": "queued",
            "hold": "0",
            "network_type": _text(spec.get("network"), "lora"),
            "lokr_factor": _text(spec.get("lokr_factor"), "-1"),
            "optimizer_type": optimizer,
            "optimizer_args": optimizer_args,
            "learning_rate": learning_rate,
            "krea2_sample_prompts": _text(spec.get("krea2_sample_prompts")),
            "krea2_sample_every_n_epochs": _text(spec.get("krea2_sample_every_n_epochs")),
            "krea2_sample_at_first": _flag(spec.get("krea2_sample_at_first")),
            "krea2_guidance_scale": _text(spec.get("krea2_guidance_scale"), "1.0"),
            "krea2_turbo_mode": _text(spec.get("krea2_turbo_mode"), "raw"),
            "krea2_turbo_dit_cache": _flag(spec.get("krea2_turbo_dit_cache")),
            "krea2_turbo_lora_path": _text(spec.get("krea2_turbo_lora_path")),
            "krea2_turbo_lora_multiplier": _text(spec.get("krea2_turbo_lora_multiplier"), "1.0"),
            "train_steps": str(max(1, _int(spec.get("train_steps") or spec.get("steps"), 1000))),
            "save_every_n_steps": str(max(1, _int(spec.get("save_every_n_steps") or spec.get("save"), 250))),
            "network_dim": str(max(1, _int(spec.get("network_dim") or spec.get("dim"), 8))),
            "network_alpha": str(max(1, _int(spec.get("network_alpha") or spec.get("alpha"), 8))),
            "resolution": str(max(64, _int(spec.get("resolution") or spec.get("res"), 1024))),
            "batch_size": str(max(1, _int(spec.get("batch_size") or spec.get("batch"), 1))),
            "lr_scheduler": _text(spec.get("lr_scheduler") or spec.get("scheduler"), "constant"),
            "lr_warmup_steps": str(max(0, _int(spec.get("lr_warmup_steps") or spec.get("warmup"), 0))),
            "gradient_accumulation_steps": str(max(1, _int(spec.get("gradient_accumulation_steps") or spec.get("accum"), 1))),
            "max_data_loader_n_workers": str(max(0, _int(spec.get("max_data_loader_n_workers") or spec.get("workers"), 0))),
            "blocks_to_swap": str(max(0, _int(spec.get("blocks_to_swap") or spec.get("blocks"), 0))),
            "timestep_sampling": _text(spec.get("timestep_sampling") or spec.get("sampling"), "sigma"),
            "weighting_scheme": _text(spec.get("weighting_scheme") or spec.get("weighting"), "none"),
            "discrete_flow_shift": _text(spec.get("discrete_flow_shift") or spec.get("shift")),
            "ltx_mode": ltx_mode,
            "ltx_lora_target_preset": _text(spec.get("ltx_lora_target_preset"), "t2v"),
            "ltx_first_frame_conditioning_p": _text(spec.get("ltx_first_frame_conditioning_p"), "0.5"),
            "ltx_gemma_load_in_4bit": _flag(spec.get("ltx_gemma_load_in_4bit"), "1"),
            "sd_unet_lr": _text(spec.get("unet_lr")),
            "sd_text_encoder_lr": _text(spec.get("text_encoder_lr")),
            "enable_compile": _flag(spec.get("compile") if "compile" in spec else spec.get("enable_compile")),
            "enable_fp8": _flag(spec.get("fp8") if "fp8" in spec else spec.get("enable_fp8")),
            "enable_grad_ckpt": _flag(spec.get("gradckpt") if "gradckpt" in spec else spec.get("enable_grad_ckpt"), "1"),
            "enable_gc": _flag(spec.get("cpu_offload") if "cpu_offload" in spec else spec.get("enable_gc")),
            "enable_tf32": _flag(spec.get("tf32") if "tf32" in spec else spec.get("enable_tf32"), "1"),
            "enable_cudnn": _flag(spec.get("cudnn") if "cudnn" in spec else spec.get("enable_cudnn"), "1"),
        }
        if masked is not None:
            job["masked_loss"] = _flag(masked)
        if model == "minimax-h3":
            for key in ("minimax_guidance_loss", "minimax_convrot_int8", "minimax_prune_adaln"):
                if key in spec:
                    job[key] = _flag(spec[key])
            for key, maximum, minimum in (
                ("minimax_text_encoder_blocks_to_swap", 50, 0),
                ("minimax_block_swap_ring_size", 2, 1),
            ):
                if key in spec:
                    try:
                        value = int(str(spec[key]))
                    except (ValueError, TypeError) as exc:
                        raise DatasetError(f"{key} must be an integer between {minimum} and {maximum}.") from exc
                    if not minimum <= value <= maximum:
                        raise DatasetError(f"{key} must be between {minimum} and {maximum}.")
                    job[key] = str(value)
        job["krea2_normalize_mask_loss"] = _flag(spec.get("krea2_normalize_mask_loss"))
        return job

    def _unused_name(self, name: str) -> str:
        candidate = name
        number = 2
        while (self.jobs_root / candidate).exists():
            candidate = f"{name}_{number}"
            number += 1
        return candidate

    def _write(self, job: dict[str, str]) -> None:
        name = job["training_name"]
        folder = self.jobs_root / name
        folder.mkdir(parents=True, exist_ok=True)
        (folder / JOB_SETTINGS_FILE_NAME).write_text(json.dumps(job, indent=2) + "\n", encoding="utf-8")
        order = self._order()
        if name not in order:
            order.append(name)
            self._save_order(order)

    def _read(self, name: str) -> dict[str, str]:
        if not is_valid_folder_name(name):
            raise DatasetError("Invalid job name.")
        path = self.jobs_root / name / JOB_SETTINGS_FILE_NAME
        if not path.is_file():
            raise DatasetError("Job not found.", 404)
        raw = json.loads(path.read_text(encoding="utf-8"))
        if not isinstance(raw, dict):
            raise DatasetError(f"Job file for {name} is unreadable.")
        return {str(key): str(value) for key, value in raw.items()}

    def _order(self) -> list[str]:
        path = self.jobs_root / JOBS_ORDER_FILE_NAME
        if not path.is_file():
            return []
        try:
            raw = json.loads(path.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError):
            return []
        if not isinstance(raw, list):
            return []
        return [str(item) for item in raw if str(item).strip()]

    def _save_order(self, names: list[str]) -> None:
        self.jobs_root.mkdir(parents=True, exist_ok=True)
        (self.jobs_root / JOBS_ORDER_FILE_NAME).write_text(json.dumps(names, indent=2) + "\n", encoding="utf-8")

    def _view(self, raw: dict[str, object]) -> dict[str, object]:
        try:
            datasets_raw = json.loads(str(raw.get("datasets_json") or "[]"))
        except json.JSONDecodeError:
            datasets_raw = []
        names = [str(item.get("name")) for item in datasets_raw if isinstance(item, dict) and item.get("name")]
        if not names and raw.get("dataset_name"):
            names = [str(raw.get("dataset_name"))]
        name = str(raw.get("training_name") or raw.get("job_name") or "")
        status = str(raw.get("status") or "queued")
        hold = str(raw.get("hold") or "0") == "1" or status == "paused"
        with self._lock:
            active = bool(name and name == self._name and self._state == "running")
            if active:
                status = "running"
            elif hold and status != "done":
                # Desktop shows PAUSED for a held job, including one just stopped.
                status = "paused"
            elif status == "running":
                status = "queued"
        if status != "running" and self._has_name_mismatch(raw):
            status = "broken"
        thumb = ""
        if name and (self.jobs_root / name / _JOB_THUMBNAIL).is_file():
            thumb = f"/api/jobs/{quote(name, safe='')}/thumbnail"
        if not thumb and names:
            from .datasets import summarize

            folder = self.datasets_root / names[0]
            if folder.is_dir():
                thumb = str(summarize(folder).get("thumb") or "")
        return {
            "name": name,
            "datasets": names,
            "model": str(raw.get("model") or ""),
            "masked": str(raw.get("masked_loss") or "0") == "1",
            "status": status,
            "hold": hold,
            "thumb": thumb,
        }

    def _has_name_mismatch(self, raw: dict[str, object]) -> bool:
        expected_name = str(raw.get("training_name") or raw.get("job_name") or "").strip()
        if not expected_name:
            return False
        training_dir = Path(str(raw.get("training_dir") or self.jobs_root / expected_name))
        output = Path(str(raw.get("output_dir") or training_dir / "output"))
        if not output.is_dir():
            return False
        expected = expected_name.casefold()
        bases = {base.casefold() for item in output.iterdir() if (base := _element_base(item))}
        return bool(bases and expected not in bases)


def _lokr_factor(raw_value: object) -> int:
    try:
        value = int(str(raw_value).strip())
    except (TypeError, ValueError):
        return -1
    return value if value == -1 or value > 0 else -1


def _int(value: object, default: int) -> int:
    try:
        return int(str(value).strip())
    except (TypeError, ValueError):
        return default


def prepare_job_folder(jobs_root: Path, datasets_root: Path, job: dict[str, str]) -> Path:
    """Write dataset.toml for one job and return its output folder."""
    name = job["training_name"]
    job_dir = jobs_root / name
    output_dir = job_dir / "output"
    output_dir.mkdir(parents=True, exist_ok=True)
    try:
        datasets = json.loads(job.get("datasets_json") or "[]")
    except json.JSONDecodeError as exc:
        raise DatasetError(f"{name} has an unreadable dataset list.") from exc
    if not isinstance(datasets, list) or not datasets:
        raise DatasetError(f"{name} has no datasets.")
    model = job.get("model", "").strip().lower()
    resolution = max(64, _int(job.get("resolution"), 1024))
    if model == "ltx-2.3" and resolution <= 64:
        width, height = 64, 64
    elif model == "ltx-2.3" and resolution == 1280:
        width, height = 1280, 720
    elif model == "ltx-2.3":
        width, height = 1920, 1080
    else:
        width, height = resolution, resolution
    batch = 1 if model == "minimax-h3" else max(1, _int(job.get("batch_size"), 1))
    lines = [
        "[general]",
        f"resolution = [{width}, {height}]",
        'caption_extension = ".txt"',
        f"batch_size = {batch}",
        "enable_bucket = true",
        "bucket_no_upscale = false",
        "",
    ]
    audio_mode = model == "ltx-2.3" and job.get("ltx_mode") == "audio"
    for index, entry in enumerate(datasets):
        if not isinstance(entry, dict):
            continue
        dataset_name = str(entry.get("name") or "").strip()
        repeats = max(1, _int(entry.get("num_repeats"), 1))
        kind, media_dir = _media_dir(job_dir, datasets_root, dataset_name, model, audio_mode, index)
        cache_dir = job_dir / "cache" if index == 0 else job_dir / f"cache_{dataset_name}"
        cache_dir.mkdir(parents=True, exist_ok=True)
        lines.append("[[datasets]]")
        if kind == "audio":
            lines.append(f'audio_directory = "{media_dir.resolve().as_posix()}"')
        elif kind == "video":
            lines.append(f'video_directory = "{media_dir.resolve().as_posix()}"')
        else:
            lines.append(f'image_directory = "{media_dir.resolve().as_posix()}"')
        lines += [
            f'cache_directory = "{cache_dir.resolve().as_posix()}"',
            f"num_repeats = {repeats}",
        ]
        if kind == "audio":
            lines += ['audio_bucket_strategy = "truncate"', "audio_bucket_interval = 15.0"]
        elif kind == "video":
            lines += ["target_frames = [124]", 'frame_extraction = "head"']
        lines.append("")
    config_path = job_dir / "dataset.toml"
    config = "\n".join(lines)
    if not config_path.is_file() or config_path.read_text(encoding="utf-8") != config:
        config_path.write_text(config, encoding="utf-8")
    return output_dir


def _media_dir(
    job_dir: Path,
    datasets_root: Path,
    dataset_name: str,
    model: str,
    audio_mode: bool,
    index: int,
) -> tuple[str, Path]:
    if audio_mode:
        audio = dataset_audio_files(datasets_root, dataset_name)
        if not audio:
            raise DatasetError(f"{dataset_name} has no audio clips.")
        return "audio", audio[0].parent
    if model == "minimax-h3":
        videos = dataset_video_files(datasets_root, dataset_name)
        images = dataset_image_files(datasets_root, dataset_name)
        audio = dataset_audio_files(datasets_root, dataset_name)
        if read_media(datasets_root / dataset_name) == "audio":
            if not audio:
                raise DatasetError(f"{dataset_name} has no audio clips for MiniMax.")
            folder = job_dir / f"minimax_audio_dataset_{index}"
            _minimax_videos_from_audio(dataset_name, audio, folder)
            return "video", folder
        if videos:
            video_stems = {video.stem for video in videos}
            if any(clip.stem not in video_stems for clip in audio):
                raise DatasetError(f"{dataset_name} contains standalone audio clips alongside videos. Move them to a separate audio dataset for MiniMax training.")
            return "video", videos[0].parent
        if audio and not images:
            folder = job_dir / f"minimax_audio_dataset_{index}"
            _minimax_videos_from_audio(dataset_name, audio, folder)
            return "video", folder
        if audio:
            raise DatasetError(f"{dataset_name} contains both images and audio clips. Move the clips to a separate audio dataset for MiniMax training.")
        if not images:
            raise DatasetError(f"{dataset_name} has no video, audio, or images for MiniMax.")
        return "image", images[0].parent
    images = dataset_image_files(datasets_root, dataset_name)
    if not images:
        raise DatasetError(f"{dataset_name} has no pictures.")
    return "image", images[0].parent


def _minimax_videos_from_audio(dataset_name: str, audio_files: list[Path], folder: Path) -> None:
    ffmpeg = shutil.which("ffmpeg")
    ffprobe = shutil.which("ffprobe")
    if not ffmpeg or not ffprobe:
        raise DatasetError("ffmpeg and ffprobe are required to prepare MiniMax audio clips.")
    folder.mkdir(parents=True, exist_ok=True)
    manifest_path = folder / ".sources.json"
    if manifest_path.exists():
        try:
            manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
            if not isinstance(manifest, dict):
                raise ValueError("expected an object")
        except (OSError, ValueError) as exc:
            raise DatasetError(f"Could not read MiniMax audio manifest {manifest_path}: {exc}") from exc
    else:
        manifest = {}
    desired = {}
    for audio in audio_files:
        stem = hashlib.sha256(audio.name.encode("utf-8")).hexdigest()
        video = folder / f"{stem}.mp4"
        output_caption = folder / f"{stem}.txt"
        caption = audio.with_suffix(".txt")
        stat = audio.stat()
        signature = {"source": str(audio.resolve()), "size": stat.st_size, "mtime_ns": stat.st_mtime_ns}
        desired[stem] = signature
        probe = subprocess.run(
            [ffprobe, "-v", "error", "-show_entries", "format=duration", "-of", "default=noprint_wrappers=1:nokey=1", str(audio)],
            capture_output=True, text=True, check=False,
        )
        if probe.returncode != 0:
            raise DatasetError(f"Could not inspect {dataset_name}/{audio.name}: {(probe.stderr or 'ffprobe failed').strip()}")
        try:
            duration = float(probe.stdout.strip())
        except ValueError as exc:
            raise DatasetError(f"Could not determine the duration of {dataset_name}/{audio.name}.") from exc
        if not duration >= 124 / 24:
            raise DatasetError(f"{dataset_name}/{audio.name} must be at least 5.17 seconds for MiniMax's 124-frame training window.")
        if caption.is_file():
            if not output_caption.is_file() or caption.read_bytes() != output_caption.read_bytes():
                shutil.copyfile(caption, output_caption)
        elif output_caption.exists():
            output_caption.unlink()
        if video.is_file() and manifest.get(stem) == signature:
            continue
        temporary = folder / f"{stem}.tmp"
        completed = subprocess.run(
            [
                ffmpeg, "-y", "-hide_banner", "-loglevel", "error",
                "-f", "lavfi", "-i", "color=c=black:s=512x512:r=24",
                "-i", str(audio), "-shortest",
                "-c:v", "libx264", "-pix_fmt", "yuv420p", "-c:a", "aac",
                "-movflags", "+faststart", "-f", "mp4", str(temporary),
            ],
            capture_output=True, text=True, check=False,
        )
        if completed.returncode != 0:
            temporary.unlink(missing_ok=True)
            detail = (completed.stderr or completed.stdout or "ffmpeg failed").strip()
            raise DatasetError(f"Could not convert {dataset_name}/{audio.name}: {detail}")
        temporary.replace(video)
        manifest[stem] = signature
        manifest_path.write_text(json.dumps(manifest, sort_keys=True), encoding="utf-8")
    for candidate in folder.iterdir():
        if candidate.suffix in {".mp4", ".txt"} and re.fullmatch(r"[0-9a-f]{64}", candidate.stem) and candidate.stem not in desired:
            candidate.unlink()
    manifest_path.write_text(json.dumps(desired, sort_keys=True), encoding="utf-8")


def _run_saved_job(job: dict[str, str], logger: Callable[[str], None], cancel: Callable[[], bool]) -> int:
    import inspect

    from .. import app_settings
    from ..train_dispatch import moss_run_job_kwargs as _moss_run_job_kwargs, run_job_for_model as _run_job_for_model
    from ..launcher_shared import get_non_negative_int_setting, get_positive_int_setting, get_train_log_backend_setting, is_truthy
    from ..runtime_config import runtime_config_for_model
    from ..train_utils import (
        DEFAULT_LEARNING_RATE,
        DEFAULT_NETWORK_ALPHA,
        DEFAULT_NETWORK_DIM,
        DEFAULT_RESOLUTION,
        DEFAULT_SAVE_EVERY_N_STEPS,
        DEFAULT_TRAIN_STEPS,
    )

    model_name = job.get("model", "").strip()
    run_job = _run_job_for_model(model_name)
    if run_job is None:
        raise DatasetError(f"Unsupported model {model_name}.")
    settings = app_settings.load_settings()
    runtime = runtime_config_for_model(settings, model_name)
    if runtime is None:
        raise DatasetError(f"No trainer is configured for {model_name}.")
    training_name = job["training_name"]
    output_dir = Path(job.get("output_dir") or (Path(job["training_dir"]) / "output"))
    kwargs: dict[str, object] = {
        "dataset_name": training_name,
        "output_name": training_name,
        "output_dir": output_dir,
        "default_caption_keyword": "",
        "resolution": get_positive_int_setting(job, "resolution", DEFAULT_RESOLUTION, minimum=64),
        "network_dim": get_positive_int_setting(job, "network_dim", DEFAULT_NETWORK_DIM),
        "network_alpha": get_positive_int_setting(job, "network_alpha", DEFAULT_NETWORK_ALPHA),
        "network_type": job.get("network_type", "lora") or "lora",
        "lokr_factor": _lokr_factor(job.get("lokr_factor", "-1")),
        "optimizer_type": job.get("optimizer_type", "adamw8bit"),
        "optimizer_args": job.get("optimizer_args", ""),
        "learning_rate": job.get("learning_rate", DEFAULT_LEARNING_RATE),
        "train_steps": get_positive_int_setting(job, "train_steps", DEFAULT_TRAIN_STEPS),
        "save_every_n_steps": get_positive_int_setting(job, "save_every_n_steps", DEFAULT_SAVE_EVERY_N_STEPS, minimum=1),
        "enable_compile_optimizations": is_truthy(job.get("enable_compile", "0")),
        "enable_cuda_allow_tf32": is_truthy(job.get("enable_tf32", "1"), default=True),
        "enable_cuda_cudnn_benchmark": is_truthy(job.get("enable_cudnn", "1"), default=True),
        "enable_fp8_dit": is_truthy(job.get("enable_fp8", "0")),
        "enable_gradient_checkpointing": is_truthy(job.get("enable_grad_ckpt", "1"), default=True),
        "enable_gradient_checkpointing_cpu_offload": is_truthy(job.get("enable_gc", "0")),
        "krea2_normalize_mask_loss": is_truthy(job.get("krea2_normalize_mask_loss", "0")),
        "enable_training_logging": is_truthy(settings.get(app_settings.TRAIN_ENABLE_LOGGING_KEY), default=True),
        "training_log_backend": get_train_log_backend_setting(settings),
        "training_log_tracker_name": settings.get(app_settings.TRAIN_LOG_TRACKER_NAME_KEY, "").strip(),
        "stream_training_output": True,
        "auto_cleanup_states": is_truthy(settings.get(app_settings.TRAIN_AUTO_CLEANUP_STATES_KEY), default=True),
        "logger": logger,
        "do_prep_dataset": True,
        "do_cache_latents": True,
        "do_cache_text": True,
        "do_train": True,
        "cancel_requested": cancel,
        "lr_scheduler": job.get("lr_scheduler", "constant") or "constant",
        "lr_warmup_steps": get_non_negative_int_setting(job, "lr_warmup_steps", 0),
        "gradient_accumulation_steps": get_positive_int_setting(job, "gradient_accumulation_steps", 1, minimum=1),
        "blocks_to_swap": get_non_negative_int_setting(job, "blocks_to_swap", 0),
        "timestep_sampling": job.get("timestep_sampling", "sigma") or "sigma",
        "weighting_scheme": job.get("weighting_scheme", "none") or "none",
        "discrete_flow_shift": job.get("discrete_flow_shift", "") or "",
        "ltx_mode": job.get("ltx_mode", "video") or "video",
        "ltx_lora_target_preset": job.get("ltx_lora_target_preset", "t2v") or "t2v",
        "ltx_gemma_load_in_4bit": is_truthy(job.get("ltx_gemma_load_in_4bit", "1"), default=True),
        "unet_lr": job.get("sd_unet_lr", "") or "",
        "text_encoder_lr": job.get("sd_text_encoder_lr", "") or "",
    }
    try:
        kwargs["ltx_first_frame_conditioning_p"] = float(job.get("ltx_first_frame_conditioning_p", "0.1") or "0.1")
    except ValueError:
        kwargs["ltx_first_frame_conditioning_p"] = 0.1
    workers = _int(job.get("max_data_loader_n_workers"), 0)
    if workers > 0:
        kwargs["max_data_loader_n_workers"] = workers
    if model_name == "moss-image":
        kwargs.update(_moss_run_job_kwargs(job))
    if model_name == "minimax-h3":
        kwargs.update({
            "minimax_guidance_loss": is_truthy(job.get("minimax_guidance_loss", "0")),
            "minimax_text_encoder_blocks_to_swap": int(job.get("minimax_text_encoder_blocks_to_swap", "0") or "0"),
            "minimax_block_swap_ring_size": int(job.get("minimax_block_swap_ring_size", "2") or "2"),
            "minimax_convrot_int8": is_truthy(job.get("minimax_convrot_int8", "0")),
            "minimax_prune_adaln": is_truthy(job.get("minimax_prune_adaln", "0")),
        })
        try:
            paths = json.loads(settings.get(app_settings.MODEL_PATHS_KEY, "{}") or "{}")["minimax-h3"]
            for component in ("video_vae", "audio_vae"):
                value = paths.get(component, "").strip()
                if not value:
                    raise ValueError(f"{component.replace('_', ' ')} is not configured")
                kwargs[f"{component}_path"] = Path(value).expanduser()
        except (json.JSONDecodeError, KeyError, TypeError, AttributeError, ValueError) as exc:
            raise DatasetError(f"MiniMax H3 model paths are invalid: {exc}") from exc
    if model_name == "krea2":
        prompts = (job.get("krea2_sample_prompts") or "").strip()
        if prompts:
            kwargs["sample_prompts_path"] = Path(prompts).expanduser()
        every = _int(job.get("krea2_sample_every_n_epochs"), 0)
        if every > 0:
            kwargs["sample_every_n_epochs"] = every
        kwargs["sample_at_first"] = is_truthy(job.get("krea2_sample_at_first", "0"))
        try:
            kwargs["guidance_scale"] = float(job.get("krea2_guidance_scale") or "1.0")
        except ValueError:
            kwargs["guidance_scale"] = 1.0
        try:
            kwargs["turbo_lora_multiplier"] = float(job.get("krea2_turbo_lora_multiplier") or "1.0")
        except ValueError:
            kwargs["turbo_lora_multiplier"] = 1.0
        mode = (job.get("krea2_turbo_mode") or "raw").strip().lower()
        if mode == "turbo_dit":
            kwargs["turbo_dit_cache"] = is_truthy(job.get("krea2_turbo_dit_cache", "0"))
        elif mode == "turbo_lora":
            lora_path = (job.get("krea2_turbo_lora_path") or "").strip()
            if lora_path:
                kwargs["turbo_lora_path"] = Path(lora_path).expanduser()
    accepted = {
        name
        for name, param in inspect.signature(run_job).parameters.items()
        if param.kind in (inspect.Parameter.POSITIONAL_OR_KEYWORD, inspect.Parameter.KEYWORD_ONLY)
    }
    return int(run_job(runtime, **{key: value for key, value in kwargs.items() if key in accepted}))
