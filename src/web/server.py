"""Local browser UI for Musubi Trainer.

Listens on 127.0.0.1 only. Dataset tools and caption models are Musubi Trainer
code. The queue starts the same trainers as the desktop app.
"""
from __future__ import annotations

import argparse
import io
import json
import logging
import math
import time
import webbrowser
import mimetypes
import os
import threading
import subprocess
from functools import lru_cache
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import parse_qs, unquote, urlparse

from .. import app_settings
from ..captioners import caption_image, captioner_by_id, list_captioners, unload_captioner
from ..trainers_bootstrap import ensure_or_update, trainer_status
from .caption_prefs import default_model, read_choices, store_choices
from ..dataset_masks import KINDS, generate_mask_preview, generate_masks, training_images
from .model_settings import browse_directory, read_model_settings, scan_model_paths, validate_model_paths, write_model_settings
from .native_pick import NativePickUnavailable, pick_path
from .reveal import RevealUnavailable, open_in_file_manager
from .train_queue import TrainQueue
from .train_view import machine_status
from .duplicates import find_duplicates, move_duplicates
from .job_presets import delete_preset, list_presets, save_preset
from .datasets import (
    DatasetError,
    archive_datasets,
    create_dataset,
    add_files,
    clear_image_masks,
    dataset_detail,
    delete_dataset,
    dataset_dir,
    edit_captions,
    dataset_archive_dir,
    list_archives,
    list_datasets,
    mask_file,
    read_media,
    remove_image,
    replace_captions,
    restore_datasets,
    save_edited_mask,
    media_file,
    training_image_file,
    write_caption,
)

STATIC_DIR = Path(__file__).resolve().parent / "static"
LOCAL_HOSTS = {"localhost", "127.0.0.1", "::1"}
PORT = 8780
_logger = logging.getLogger(__name__)


@lru_cache(maxsize=128)
def video_thumbnail(path: str, modified: int, size: int) -> bytes:
    from ..dataset_audio import ffmpeg_executable

    result = subprocess.run(
        [ffmpeg_executable(), "-nostdin", "-loglevel", "error", "-threads", "1", "-i", path,
         "-frames:v", "1", "-vf", "scale=480:270:force_original_aspect_ratio=decrease",
         "-f", "image2pipe", "-vcodec", "mjpeg", "-"],
        capture_output=True, timeout=30, check=False,
    )
    if result.returncode or not result.stdout:
        raise DatasetError(f"Video thumbnail failed: {result.stderr.decode(errors='replace')[-500:]}", 500)
    return result.stdout
mimetypes.add_type("audio/wav", ".wav")
mimetypes.add_type("audio/mpeg", ".mp3")
mimetypes.add_type("audio/flac", ".flac")
mimetypes.add_type("audio/ogg", ".ogg")
mimetypes.add_type("audio/mp4", ".m4a")
mimetypes.add_type("video/mp4", ".mp4")
mimetypes.add_type("video/webm", ".webm")
mimetypes.add_type("video/quicktime", ".mov")


def workspace_root() -> Path:
    return Path(__file__).resolve().parents[2]


def default_datasets_root() -> Path:
    override = os.environ.get("MUSUBI_DATASETS_ROOT", "").strip()
    if override:
        return Path(override).expanduser()
    return workspace_root() / "Datasets"


def default_archives_root(datasets_root: Path | None = None) -> Path:
    override = os.environ.get("MUSUBI_ARCHIVES_ROOT", "").strip()
    if override:
        return Path(override).expanduser()
    root = datasets_root if datasets_root is not None else default_datasets_root()
    return root.parent / "Archives"


def _selected_files(body: dict) -> list[str] | None:
    if "files" not in body:
        return None
    files = body["files"]
    if not isinstance(files, list) or not files or any(not isinstance(file, str) or not file for file in files):
        raise DatasetError("Select valid files.")
    return list(dict.fromkeys(files))


class ToolJobs:
    def __init__(self, datasets_root: Path) -> None:
        self.datasets_root = datasets_root
        self._lock = threading.Lock()
        self._cancel = {"mask": False, "caption": False, "audio": False, "crop": False}
        self._mask = _idle_job()
        self._caption = _idle_job()
        self._audio = _idle_job()
        self._crop = _idle_job()

    def _bucket(self, kind: str) -> dict[str, object]:
        if kind == "mask":
            return self._mask
        if kind == "audio":
            return self._audio
        if kind == "crop":
            return self._crop
        return self._caption

    def _store(self, kind: str, job: dict[str, object]) -> None:
        if kind == "mask":
            self._mask = job
        elif kind == "audio":
            self._audio = job
        elif kind == "crop":
            self._crop = job
        else:
            self._caption = job

    def snapshot(self, kind: str) -> dict[str, object]:
        with self._lock:
            return dict(self._bucket(kind))

    def start_masks(self, name: str, kind: str, floor: float, overwrite: bool, filename: str | None = None,
                    files: list[str] | None = None) -> dict[str, object]:
        if kind not in KINDS:
            raise DatasetError("Unknown mask kind.")
        if floor < 0 or floor > 1:
            raise DatasetError("Background weight must be between 0 and 1.")
        dataset = dataset_dir(self.datasets_root, name)
        if not dataset.is_dir():
            raise DatasetError("Dataset folder not found.", 404)
        images = [training_image_file(dataset, file) for file in files] if files is not None else None
        if filename is not None:
            images = [training_image_file(dataset, filename)]
        self._begin("mask", name, len(images) if images is not None else len(training_images(dataset)))

        def worker() -> None:
            try:
                counts = generate_masks(
                    dataset,
                    kind=kind,
                    background_floor=floor,
                    overwrite=overwrite,
                    log=lambda line: self._note("mask", line),
                    stop=lambda: self._cancelled("mask"),
                    progress=lambda done, line: self._progress("mask", done, line),
                    images=images,
                )
                message = (
                    f"made {counts['made']}, kept {counts['kept']}, "
                    f"skipped {counts['skipped']}, no subject {counts['no_subject']}"
                )
                if self._cancelled("mask"):
                    message = "Stopped. " + message
                self._finish("mask", message, completed=False)
            except Exception as exc:
                self._fail("mask", str(exc))

        threading.Thread(target=worker, daemon=True).start()
        return self.snapshot("mask")

    def clear_masks(self, name: str, filename: str | None = None) -> None:
        with self._lock:
            if self._mask["state"] == "running" and self._mask["dataset"] == name:
                raise DatasetError("Stop mask generation before clearing a mask.", 409)
            clear_image_masks(self.datasets_root, name, filename)

    def save_mask(self, name: str, filename: str, data: bytes) -> None:
        with self._lock:
            if self._mask["state"] == "running" and self._mask["dataset"] == name:
                raise DatasetError("Stop mask generation before saving a mask.", 409)
            save_edited_mask(self.datasets_root, name, filename, data)

    def regenerate_mask(self, name: str, filename: str, kind: str, floor: float) -> bytes:
        if kind not in KINDS:
            raise DatasetError("Unknown mask kind.")
        if not math.isfinite(floor) or not 0 <= floor <= 1:
            raise DatasetError("Background weight must be between 0 and 1.")
        dataset = dataset_dir(self.datasets_root, name)
        if not dataset.is_dir():
            raise DatasetError("Dataset folder not found.", 404)
        image = training_image_file(dataset, filename)
        self._begin("mask", name, 1)
        try:
            mask = generate_mask_preview(image, kind, floor)
            if self._cancelled("mask"):
                raise DatasetError("Mask regeneration was stopped.")
            output = io.BytesIO()
            mask.save(output, format="PNG")
            self._finish("mask", "Mask regenerated in editor.")
            return output.getvalue()
        except Exception as exc:
            self._fail("mask", str(exc))
            raise

    def cancel(self, kind: str, *, allow_idle: bool = False) -> dict[str, object]:
        if kind not in {"mask", "caption", "audio", "crop"}:
            raise DatasetError("Unknown job.", 404)
        with self._lock:
            job = self._bucket(kind)
            if job["state"] != "running":
                if allow_idle:
                    return dict(job)
                raise DatasetError("Nothing is running.")
            self._cancel[kind] = True
            job["message"] = "Stopping…"
            _logger.info("%s: stopping %s", kind, job["dataset"])
            return dict(job)

    def start_captions(
        self,
        name: str,
        model_id: str,
        task: str,
        only_missing: bool,
        stems: list[str] | None,
        trigger: str,
        max_tokens: int = 120,
        append: bool = False,
        static: bool = False,
        instruction: str = "",
        concept: str = "",
    ) -> dict[str, object]:
        item = captioner_by_id(model_id) if not static else {"label": "Trigger word", "available": True}
        if not static:
            if not str(model_id or "").strip():
                raise DatasetError("Choose a caption model first.")
            if item is None:
                raise DatasetError("Unknown caption model.")
            if not item["available"]:
                raise DatasetError(str(item["detail"]))
        word = trigger.strip().strip(",")
        if static and not word:
            raise DatasetError("Enter a trigger word.")
        dataset = dataset_dir(self.datasets_root, name)
        if not dataset.is_dir():
            raise DatasetError("Dataset folder not found.", 404)
        wanted = set(stems or [])
        targets = []
        for image in training_images(dataset):
            if wanted and image.stem not in wanted:
                continue
            caption_path = image.with_suffix(".txt")
            existing = caption_path.read_text(encoding="utf-8") if caption_path.is_file() else ""
            if only_missing and existing.strip():
                continue
            targets.append((image, existing))
        if not targets:
            raise DatasetError("Nothing to caption.")
        limit = max(16, min(1024, int(max_tokens)))
        self._begin("caption", name, len(targets))

        def worker() -> None:
            done = 0
            try:
                for image, existing in targets:
                    if self._cancelled("caption"):
                        self._finish("caption", f"Stopped after {done}.", completed=False)
                        return
                    if static:
                        text = word
                    else:
                        if done == 0:
                            self._note("caption", f"Preparing {item['label']} and captioning {image.name}…")
                        text = caption_image(
                            model_id, task, image, trigger, max_tokens=limit, instruction=instruction, concept=concept
                        )
                        if append and existing.strip():
                            text = existing.rstrip() + "\n" + text
                    image.with_suffix(".txt").write_text(text, encoding="utf-8")
                    done += 1
                    message = f"Captioned {image.name}"
                    if not static and done == 1:
                        message = f"{item['label']} ready · {message}"
                    self._progress("caption", done, message)
                    delay = float(os.environ.get("MUSUBI_CAPTION_STEP_DELAY", "0") or 0)
                    if delay > 0:
                        time.sleep(delay)
                label = "the trigger word" if static else item["label"]
                if self._cancelled("caption"):
                    self._finish("caption", f"Stopped after {done}.", completed=False)
                else:
                    self._finish("caption", f"Captioned {done} pictures with {label}.")
            except Exception as exc:
                self._fail("caption", str(exc))

        threading.Thread(target=worker, daemon=True).start()
        return self.snapshot("caption")

    def start_crops(self, name: str, body: dict[str, object]) -> dict[str, object]:
        from ..dataset_face_crop import detector_problem, is_output_name, parse_options, run_crops, source_images

        dataset = dataset_dir(self.datasets_root, name)
        if not dataset.is_dir():
            raise DatasetError("Dataset folder not found.", 404)
        if read_media(dataset) != "image":
            raise DatasetError("Image resize is for image datasets.")
        try:
            options = parse_options(body)
        except ValueError as exc:
            raise DatasetError(str(exc)) from exc
        sources = training_images(dataset) if options.mode == "resize" else source_images(dataset)
        files = _selected_files(body)
        if files is not None:
            chosen = {training_image_file(dataset, file).resolve() for file in files}
            sources = [path for path in sources if path.resolve() in chosen]
        filename = body.get("file")
        if filename is not None:
            if not isinstance(filename, str) or not filename:
                raise DatasetError("Select an image file.")
            image = training_image_file(dataset, filename)
            if options.mode != "resize" and is_output_name(image.name):
                raise DatasetError("That picture is already a crop. Face crop uses the original.")
            chosen = image.resolve()
            sources = [path for path in sources if path.resolve() == chosen]
        if not sources:
            raise DatasetError("Nothing to crop.")
        if options.mode != "resize":
            from .manual_crop import guard_automatic_crop

            for image in sources:
                guard_automatic_crop(dataset, image)
        problem = detector_problem(options)
        if problem:
            raise DatasetError(problem)
        self._begin("crop", name, len(sources))

        def worker() -> None:
            try:
                report = run_crops(
                    dataset,
                    options,
                    images=sources,
                    stop=lambda: self._cancelled("crop"),
                    progress=lambda done, line, results: self._crop_progress(done, line, results),
                )
                message = report.summary
                if self._cancelled("crop"):
                    message = "Stopped. " + message
                with self._lock:
                    self._crop["results"] = list(report.results)
                self._finish("crop", message, completed=not self._cancelled("crop"))
            except Exception as exc:
                self._fail("crop", str(exc))

        threading.Thread(target=worker, daemon=True).start()
        return self.snapshot("crop")

    def start_face_frames(self, name: str, body: dict) -> dict[str, object]:
        from ..dataset_face_crop import detector_problem, load_face_detector, parse_options
        from .manual_crop import crop_info, propose_face_crop

        files = body.get("files")
        if not isinstance(files, list) or not files or any(not isinstance(file, str) or not file for file in files):
            raise DatasetError("Select images to auto-frame.")
        files = list(dict.fromkeys(files))
        try:
            options = parse_options({**body, "mode": "face"})
        except ValueError as exc:
            raise DatasetError(str(exc)) from exc
        for file in files:
            crop_info(self.datasets_root, name, file)
        problem = detector_problem(options)
        if problem:
            raise DatasetError(problem)
        self._begin("crop", name, len(files))

        def worker() -> None:
            frames = []
            skipped = errors = 0
            try:
                detect = load_face_detector(options, log=lambda line: self._note("crop", line))
                for index, file in enumerate(files, start=1):
                    if self._cancelled("crop"):
                        break
                    try:
                        frame = propose_face_crop(self.datasets_root, name, file, options, detect)
                        if "box" in frame:
                            frames.append(frame)
                        else:
                            skipped += 1
                        message = frame["message"]
                    except Exception as exc:
                        errors += 1
                        message = f"Could not frame image: {exc}"
                        _logger.exception("Face preview failed for %s/%s", name, file)
                    self._progress("crop", index, f"{file}: {message}")
                with self._lock:
                    self._crop["frames"] = frames
                summary = f"{len(frames)} face frames ready; {skipped} skipped; {errors} errors. Review before applying."
                if self._cancelled("crop"):
                    summary = "Stopped. " + summary
                self._finish("crop", summary, completed=not self._cancelled("crop"))
            except Exception as exc:
                self._fail("crop", str(exc))

        threading.Thread(target=worker, daemon=True).start()
        return self.snapshot("crop")

    def manual_crop(self, name: str, filename: str, body: dict | None = None, *, restore: bool = False) -> dict:
        from .manual_crop import restore_crop, save_crop

        with self._lock:
            if any(job["state"] == "running" and job["dataset"] == name
                   for job in (self._mask, self._caption, self._audio, self._crop)):
                raise DatasetError("Stop dataset tools before manually cropping or restoring images.", 409)
            result = restore_crop(self.datasets_root, name, filename) if restore else save_crop(
                self.datasets_root, name, filename, body or {})
            _logger.info("Manual crop %s: %s -> %s", "restore" if restore else "save", filename, result["file"])
            return result

    def restore_resizes(self, name: str, filename: str | None = None, selected: list[str] | None = None) -> dict:
        from .manual_crop import resize_history, restore_resize

        with self._lock:
            if any(job["state"] == "running" and job["dataset"] == name
                   for job in (self._mask, self._caption, self._audio, self._crop)):
                raise DatasetError("Stop dataset tools before restoring resized images.", 409)
            files = [filename] if filename is not None else resize_history(self.datasets_root, name)["files"]
            if selected is not None and filename is None:
                dataset = dataset_dir(self.datasets_root, name)
                for file in selected:
                    training_image_file(dataset, file)
                files = [file for file in files if file in selected]
            if not files:
                raise DatasetError("No tracked resize versions to restore.")
            restored = []
            renamed = {}
            for file in files:
                try:
                    original = restore_resize(self.datasets_root, name, file)["file"]
                    restored.append(original)
                    renamed[file] = original
                except DatasetError as exc:
                    raise DatasetError(f"Restored {len(restored)} images; could not restore {file}: {exc}", exc.status) from exc
            _logger.info("Restored pre-resize versions in %s: %s", name, restored)
            return {"restored": restored, "renamed": renamed}

    def _crop_progress(self, done: int, line: str, results: list[dict[str, str]]) -> None:
        with self._lock:
            job = self._crop
            job["done"] = done
            job["message"] = line
            job["results"] = list(results)
        _logger.info("crop [%s]: %s", done, line)

    def _begin(self, kind: str, name: str, total: int) -> None:
        with self._lock:
            if any(job["state"] == "running" for job in (self._mask, self._caption, self._audio, self._crop)):
                raise DatasetError("A dataset tool is already running.", 409)
            self._cancel[kind] = False
            self._store(kind, {
                "state": "running",
                "dataset": name,
                "done": 0,
                "total": total,
                "message": "Working…",
                "results": [],
            })
        _logger.info("%s: started %s (%s items)", kind, name, total)

    def _cancelled(self, kind: str) -> bool:
        with self._lock:
            return bool(self._cancel.get(kind))

    def _note(self, kind: str, message: str) -> None:
        _logger.info("%s: %s", kind, message)
        with self._lock:
            self._bucket(kind)["message"] = message

    def _progress(self, kind: str, done: int, message: str) -> None:
        _logger.info("%s [%s]: %s", kind, done, message)
        with self._lock:
            job = self._bucket(kind)
            job["done"] = done
            job["message"] = message

    def _finish(self, kind: str, message: str, *, completed: bool = True) -> None:
        _logger.info("%s: %s", kind, message)
        with self._lock:
            job = self._bucket(kind)
            job["state"] = "done"
            if completed:
                job["done"] = job["total"]
            job["message"] = message

    def _fail(self, kind: str, message: str) -> None:
        _logger.error("%s failed: %s", kind, message)
        with self._lock:
            job = self._bucket(kind)
            job["state"] = "error"
            job["message"] = message

    def start_audio(self, name: str, task: str, body: dict[str, object]) -> dict[str, object]:
        from ..dataset_audio import (
            audio_files,
            apply_tool,
            fix_dataset,
            fix_targets,
            revert_dataset,
            revert_targets,
            split_dataset,
            trim_clip,
            video_files,
        )

        dataset = dataset_dir(self.datasets_root, name)
        if not dataset.is_dir():
            raise DatasetError("Dataset folder not found.", 404)
        raw_stems = body.get("stems", [])
        stems = {str(item) for item in raw_stems} if isinstance(raw_stems, list) and raw_stems else None
        if task == "fix":
            targets = fix_targets(dataset, stems)
            if not targets:
                raise DatasetError("Nothing to fix.")
        elif task == "revert":
            targets = revert_targets(dataset, stems)
            if not targets:
                raise DatasetError("Nothing to put back.")
        elif task == "split":
            split_min = float(body.get("split_min", 15))
            split_max = float(body.get("split_max", 25))
            silence_trim = float(body.get("silence_trim", 1))
            discard_under = float(body.get("discard_under", 1))
            import math
            if not all(math.isfinite(value) for value in (split_min, split_max, silence_trim, discard_under)) or not 0 < split_min <= split_max or min(silence_trim, discard_under) < 0:
                raise DatasetError("Check split lengths: minimum must be positive and no greater than maximum; other lengths cannot be negative.")
            targets = [path for path in audio_files(dataset) if stems is None or path.stem in stems]
            if not targets:
                raise DatasetError("Nothing to split.")
        elif task == "trim":
            targets = [path for path in audio_files(dataset) if stems and path.stem in stems]
            if len(targets) != 1:
                raise DatasetError("Choose one clip to trim.")
        elif task == "extract":
            targets = [path for path in video_files(dataset) if stems is None or path.stem in stems]
            if not targets:
                raise DatasetError("Nothing to extract.")
        elif task in {"transcribe", "normalize", "denoise", "separate"}:
            targets = [path for path in audio_files(dataset) if stems is None or path.stem in stems]
            if not targets:
                raise DatasetError("Nothing to process.")
        else:
            raise DatasetError("Unknown audio tool.")
        self._begin("audio", name, len(targets))
        if task == "transcribe":
            label = targets[0].name if len(targets) == 1 else f"{len(targets)} clips"
            self._note("audio", f"Transcribing {label}…")

        def worker() -> None:
            def log(line: str) -> None:
                self._note("audio", line)

            def progress(done: int, _total: int, line: str) -> None:
                self._progress("audio", done, line)

            try:
                if task == "revert":
                    counts = revert_dataset(dataset, log, lambda: self._cancelled("audio"), stems=stems, progress=progress)
                    message = f"Restored {counts['restored']}."
                    if counts["errors"]:
                        message += f" {counts['errors']} failed."
                        if counts["error"]:
                            message += " " + str(counts["error"])
                elif task == "split":
                    counts = split_dataset(
                        dataset, log, lambda: self._cancelled("audio"),
                        language=str(body.get("language") or "English"),
                        stems=stems,
                        split_min=float(body.get("split_min", 15)),
                        split_max=float(body.get("split_max", 25)),
                        silence_trim=float(body.get("silence_trim", 1)),
                        discard_under=float(body.get("discard_under", 1)),
                        progress=progress,
                        archive_sources=body.get("archive_sources") is True,
                        cleanup=body.get("cleanup") is True,
                        minimax=body.get("minimax") is True,
                    )
                    message = f"{counts['chunks']} clips, {counts['skipped']} skipped, {counts['errors']} errors."
                    if counts["error"]:
                        message += " " + str(counts["error"])
                elif task == "trim":
                    start = float(body.get("start", 0))
                    end = float(body.get("end", 0))
                    written = trim_clip(dataset, targets[0], start, end)
                    log(f"Trimmed {written}.")
                    counts = {"stopped": False}
                    message = f"Trimmed {written}."
                elif task in {"transcribe", "extract", "normalize", "denoise", "separate"}:
                    overwrite = True
                    if "overwrite" in body:
                        overwrite = str(body.get("overwrite")).lower() in {"1", "true", "yes", "on"}
                    counts = apply_tool(
                        dataset, log, lambda: self._cancelled("audio"),
                        tool=task,
                        language=str(body.get("language") or "English"),
                        stems=stems,
                        overwrite=overwrite,
                        progress=progress,
                    )
                    message = f"{counts['changed']} done, {counts.get('skipped', 0)} skipped, {counts['errors']} errors."
                    if counts["error"]:
                        message += " " + str(counts["error"])
                else:
                    counts = fix_dataset(
                        dataset,
                        log,
                        lambda: self._cancelled("audio"),
                        language=str(body.get("language") or "English"),
                        stems=stems,
                        progress=progress,
                        transcribe=False,
                    )
                    message = (
                        f"Fixed {counts['fixed']}, left {counts['unchanged']} as they were, "
                        f"transcribed {counts['transcribed']}, {counts['errors']} errors."
                    )
                    if counts["error"]:
                        message += " " + str(counts["error"])
                if self._cancelled("audio") or counts.get("stopped"):
                    message = "Stopped. " + message
                self._finish("audio", message)
            except Exception as exc:
                self._fail("audio", str(exc))

        threading.Thread(target=worker, daemon=True).start()
        return self.snapshot("audio")


def _idle_job() -> dict[str, object]:
    return {"state": "idle", "dataset": "", "done": 0, "total": 0, "message": ""}


def update_checkout(which: str) -> str:
    try:
        return ensure_or_update(which, logger=lambda line: print(line, flush=True))
    except ValueError as exc:
        raise DatasetError(str(exc)) from exc
    except RuntimeError as exc:
        raise DatasetError(str(exc)) from exc


def download_missing(model_name: str) -> dict[str, object]:
    from ..download_models import MODELS, download_component

    if model_name not in MODELS:
        raise DatasetError("That model is not in the catalog.")
    current = read_model_settings()
    paths = current["paths"]
    if not isinstance(paths, dict):
        paths = {}
    location = str(current.get("download_location") or "")
    general = current.get("general") if isinstance(current.get("general"), dict) else {}
    token = str(general.get("hf_token") or "").strip() or None
    saved: list[str] = []
    for component in MODELS[model_name]:
        stored = paths.get(model_name, {}).get(component, "") if isinstance(paths.get(model_name), dict) else ""
        from .model_settings import path_exists

        if stored and path_exists(str(stored)):
            continue
        try:
            written = download_component(model_name, component, location, workspace_root(), token=token)
        except Exception as exc:
            raise DatasetError(str(exc)) from exc
        paths.setdefault(model_name, {})[component] = str(written)
        saved.append(component)
    if saved:
        write_model_settings(str(current.get("comfy_path") or ""), location, paths, general)
    return {"downloaded": saved}


class App:
    def __init__(self, datasets_root: Path, archives_root: Path) -> None:
        self.datasets_root = datasets_root
        self.archives_root = archives_root
        self.jobs = ToolJobs(datasets_root)
        self.queue = TrainQueue(datasets_root.parent / "Jobs", datasets_root)


class TrainerHandler(BaseHTTPRequestHandler):
    server: "TrainerServer"

    def log_message(self, format: str, *args: object) -> None:
        return

    def do_GET(self) -> None:
        self._dispatch("GET")

    def do_POST(self) -> None:
        self._dispatch("POST")

    def do_PUT(self) -> None:
        self._dispatch("PUT")

    def do_DELETE(self) -> None:
        self._dispatch("DELETE")

    def _dispatch(self, method: str) -> None:
        try:
            if not self._local_host():
                self._json(403, {"error": "This page is only served to this computer."})
                return
            try:
                self._route(method)
            except (BrokenPipeError, ConnectionResetError):
                raise
            except DatasetError as exc:
                self._json(exc.status, {"error": str(exc)})
            except Exception as exc:
                _logger.exception("Request failed: %s %s", method, urlparse(self.path).path)
                self._json(500, {"error": str(exc)})
        except (BrokenPipeError, ConnectionResetError):
            self.close_connection = True
            logging.getLogger(__name__).debug("Client disconnected during %s %s", method, self.path)

    def _local_host(self) -> bool:
        host = (self.headers.get("Host") or "").split(":")[0].strip("[]").lower()
        return host in LOCAL_HOSTS

    def _route(self, method: str) -> None:
        parts = [unquote(part) for part in urlparse(self.path).path.split("/") if part]
        app = self.server.app
        if method == "POST" and parts == ["api", "client-log"]:
            body = self._body()
            message = body.get("message")
            level = body.get("level", "info")
            if not isinstance(message, str) or not message.strip() or len(message) > 16000:
                raise DatasetError("Log message must contain between 1 and 16000 characters.")
            if level not in ("info", "error"):
                raise DatasetError("Unknown log level.")
            _logger.log(logging.ERROR if level == "error" else logging.INFO, "[Web] %s", message)
            self._json(200, {"logged": True})
            return
        if method == "GET" and not parts:
            self._file(STATIC_DIR / "index.html", "text/html; charset=utf-8")
            return
        if method == "GET" and parts == ["favicon.ico"]:
            self._file(STATIC_DIR / "mask-toggle.png", "image/png")
            return
        if method == "GET" and len(parts) == 1 and Path(parts[0]).suffix.lower() in {".png", ".jpg", ".jpeg", ".webp", ".gif", ".svg"}:
            candidate = (STATIC_DIR / parts[0]).resolve()
            if candidate.parent == STATIC_DIR.resolve() and candidate.is_file():
                self._file(candidate)
                return
        if method == "GET" and parts == ["api", "datasets"]:
            self._json(200, {"datasets": list_datasets(app.datasets_root)})
            return
        if method == "GET" and parts == ["api", "archives"]:
            self._json(200, {"datasets": list_archives(dataset_archive_dir(app.archives_root))})
            return
        if method == "GET" and parts == ["api", "captioners"]:
            self._json(200, {"captioners": list_captioners(), "choices": read_choices(), "default_model": default_model()})
            return
        if method == "POST" and parts == ["api", "caption-settings"]:
            settings = app_settings.load_settings()
            choices = store_choices(settings, self._body())
            app_settings.save_settings(settings)
            self._json(200, {"choices": choices})
            return
        if method == "POST" and parts == ["api", "captioners", "unload"]:
            unload_captioner()
            self._json(200, {"ok": True})
            return
        if len(parts) == 4 and parts[:2] == ["api", "datasets"] and parts[3] == "face-frames" and method == "POST":
            self._json(200, app.jobs.start_face_frames(parts[2], self._body()))
            return
        if len(parts) == 4 and parts[:2] == ["api", "datasets"] and parts[3] == "resize-history" and method == "GET":
            from .manual_crop import resize_history

            self._json(200, resize_history(app.datasets_root, parts[2]))
            return
        if len(parts) == 5 and parts[:2] == ["api", "datasets"] and parts[3:] == ["resize", "restore"] and method == "POST":
            body = self._body()
            filename = body.get("file")
            if filename is not None and (not isinstance(filename, str) or not filename):
                raise DatasetError("Select an image file.")
            self._json(200, app.jobs.restore_resizes(parts[2], filename, _selected_files(body)))
            return
        if len(parts) in (5, 6) and parts[:2] == ["api", "datasets"] and parts[3] == "manual-crop":
            from .manual_crop import crop_info, crop_source

            if method == "GET" and len(parts) == 5:
                self._json(200, crop_info(app.datasets_root, parts[2], parts[4]))
                return
            if method == "GET" and len(parts) == 6 and parts[5] == "source":
                data = crop_source(app.datasets_root, parts[2], parts[4])
                self.send_response(200)
                self.send_header("Content-Type", "image/png")
                self.send_header("Content-Length", str(len(data)))
                self.send_header("Cache-Control", "no-store")
                self.end_headers()
                self.wfile.write(data)
                return
            if method == "PUT" and len(parts) == 5:
                self._json(200, app.jobs.manual_crop(parts[2], parts[4], self._body()))
                return
            if method == "POST" and len(parts) == 6 and parts[5] == "restore":
                self._json(200, app.jobs.manual_crop(parts[2], parts[4], restore=True))
                return
        if method == "GET" and parts == ["api", "mask-kinds"]:
            self._json(200, {"kinds": [[key, label] for key, label in KINDS.items()]})
            return
        if method == "GET" and parts == ["api", "model-settings"]:
            self._json(200, read_model_settings())
            return
        if method == "GET" and parts == ["api", "browse"]:
            query = parse_qs(urlparse(self.path).query)
            raw_path = (query.get("path") or [""])[0]
            only = (query.get("only") or [""])[0]
            try:
                self._json(200, browse_directory(raw_path, only))
            except FileNotFoundError as exc:
                self._json(404, {"error": str(exc)})
            except PermissionError as exc:
                self._json(403, {"error": str(exc)})
            return
        if method == "POST" and parts == ["api", "pick-path"]:
            body = self._body()
            try:
                self._json(200, pick_path(
                    kind=str(body.get("kind", "")),
                    initial=str(body.get("initial", "")),
                    only=str(body.get("only", "")),
                    title=str(body.get("title", "")),
                ))
            except NativePickUnavailable as exc:
                self._json(503, {"error": str(exc), "native": False})
            except ValueError as exc:
                self._json(400, {"error": str(exc)})
            return
        if method == "POST" and parts == ["api", "model-settings", "validate"]:
            body = self._body()
            self._json(200, validate_model_paths(body.get("paths", {})))
            return
        if method == "POST" and parts == ["api", "model-settings", "scan"]:
            body = self._body()
            self._json(200, scan_model_paths(str(body.get("comfy_path", "")), body.get("paths", {})))
            return
        if method == "POST" and parts == ["api", "model-settings"]:
            body = self._body()
            self._json(200, write_model_settings(
                str(body.get("comfy_path", "")),
                str(body.get("download_location", "")),
                body.get("paths", {}),
                body.get("general"),
            ))
            return
        if method == "POST" and parts == ["api", "trainers", "update"]:
            body = self._body()
            self._json(200, {"output": update_checkout(str(body.get("which", "")))})
            return
        if method == "POST" and parts == ["api", "models", "download"]:
            body = self._body()
            self._json(200, download_missing(str(body.get("model", ""))))
            return
        if method == "GET" and parts == ["api", "machine"]:
            self._json(200, machine_status())
            return
        if method == "GET" and parts == ["api", "job-presets"]:
            self._json(200, {"presets": list_presets()})
            return
        if method == "POST" and parts == ["api", "job-presets"]:
            body = self._body()
            self._json(200, {"preset": save_preset(
                str(body.get("model", "")),
                str(body.get("family", "")),
                str(body.get("name", "")),
                body.get("values", {}),
            )})
            return
        if method == "DELETE" and parts == ["api", "job-presets"]:
            query = parse_qs(urlparse(self.path).query)
            delete_preset((query.get("family") or [""])[0], (query.get("name") or [""])[0])
            self._json(200, {"ok": True})
            return
        if method == "GET" and parts == ["api", "jobs"]:
            app.queue.restore_legacy_thumbnails(app.archives_root)
            self._json(200, {"jobs": app.queue.list_jobs()})
            return
        if method == "GET" and parts == ["api", "jobs", "ema-checkpoints"]:
            query = parse_qs(urlparse(self.path).query)
            comfy = str(read_model_settings().get("comfy_path") or "")
            name = (query.get("name") or [""])[0]
            self._json(200, {"files": app.queue.ema_checkpoint_files(name, comfy),
                             "comfy_files": app.queue.ema_comfy_checkpoint_files(name, comfy)})
            return
        if method == "GET" and len(parts) == 4 and parts[:2] == ["api", "jobs"] and parts[3] == "thumbnail":
            self._file(app.queue.job_thumbnail(parts[2]), "image/png")
            return
        if method == "GET" and len(parts) == 3 and parts[:2] == ["api", "jobs"]:
            self._json(200, {"settings": app.queue.job_settings(parts[2])})
            return
        if method == "PUT" and len(parts) == 3 and parts[:2] == ["api", "jobs"]:
            body = self._body()
            self._json(200, {"job": app.queue.edit_job(parts[2], body)})
            return
        if method == "POST" and parts == ["api", "jobs"]:
            body = self._body()
            specs = body.get("jobs", body)
            self._json(200, {"jobs": app.queue.create_jobs(specs if isinstance(specs, list) else [specs])})
            return
        if method == "POST" and parts == ["api", "jobs", "start"]:
            self._json(200, app.queue.start())
            return
        if method == "POST" and parts == ["api", "jobs", "stop"]:
            self._json(200, app.queue.stop())
            return
        if method == "POST" and parts == ["api", "jobs", "archive"]:
            body = self._body()
            raw_names = body.get("names", [])
            if not isinstance(raw_names, list):
                raise DatasetError("Expected a list of jobs.")
            archived = app.queue.archive_finished(app.archives_root, [str(item) for item in raw_names])
            self._json(200, {"archived": archived})
            return
        if method == "GET" and parts == ["api", "job-archives"]:
            self._json(200, {"jobs": app.queue.list_archived(app.archives_root)})
            return
        if method == "POST" and parts == ["api", "jobs", "restore"]:
            body = self._body()
            names = body.get("names", [])
            if not isinstance(names, list):
                raise DatasetError("Expected a list of jobs.")
            self._json(200, {"restored": app.queue.restore_jobs(app.archives_root, [str(item) for item in names])})
            return
        if method == "POST" and parts == ["api", "jobs", "hold"]:
            body = self._body()
            self._json(200, {"job": app.queue.hold(str(body.get("name", "")), bool(body.get("hold", True)))})
            return
        if method == "POST" and parts == ["api", "jobs", "reorder"]:
            body = self._body()
            names = body.get("names", [])
            if not isinstance(names, list):
                raise DatasetError("Expected a list of jobs.")
            self._json(200, {"jobs": app.queue.reorder([str(item) for item in names])})
            return
        if method == "POST" and parts == ["api", "jobs", "delete"]:
            body = self._body()
            app.queue.delete_job(str(body.get("name", "")))
            self._json(200, {"ok": True})
            return
        if method == "POST" and parts == ["api", "jobs", "duplicate"]:
            body = self._body()
            self._json(200, {"job": app.queue.duplicate_job(str(body.get("name", "")))})
            return
        if method == "POST" and parts == ["api", "jobs", "recache"]:
            body = self._body()
            self._json(200, app.queue.force_recache(str(body.get("name", ""))))
            return
        if method == "POST" and parts == ["api", "jobs", "reset"]:
            body = self._body()
            self._json(200, app.queue.reset_job(str(body.get("name", ""))))
            return
        if method == "POST" and parts == ["api", "jobs", "fix-lora-names"]:
            body = self._body()
            self._json(200, app.queue.fix_lora_names(str(body.get("name", ""))))
            return
        if method == "POST" and parts == ["api", "jobs", "open-output"]:
            body = self._body()
            try:
                self._json(200, open_in_file_manager(app.queue.output_folder(str(body.get("name", "")))))
            except RevealUnavailable as exc:
                self._json(503, {"error": str(exc)})
            except FileNotFoundError as exc:
                self._json(404, {"error": str(exc)})
            return
        if method == "POST" and parts == ["api", "jobs", "stop-one"]:
            body = self._body()
            self._json(200, app.queue.stop_one(str(body.get("name", ""))))
            return
        if method == "GET" and parts == ["api", "jobs", "loras"]:
            query = parse_qs(urlparse(self.path).query)
            self._json(200, {"files": app.queue.list_loras((query.get("name") or [""])[0])})
            return
        if method == "POST" and parts == ["api", "jobs", "send-to-comfy"]:
            body = self._body()
            self._json(200, app.queue.send_to_comfy(
                str(body.get("name", "")),
                str(body.get("action", "")),
                str(read_model_settings().get("comfy_path") or ""),
            ))
            return
        if method == "POST" and parts == ["api", "jobs", "merge"]:
            body = self._body()
            if "files" in body and not isinstance(body.get("files"), list):
                raise DatasetError("Choose the LoRA files to merge.")
            raw_files = body.get("files")
            files = [str(item) for item in raw_files] if isinstance(raw_files, list) else None
            comfy = str(read_model_settings().get("comfy_path") or "")
            self._json(200, app.queue.merge_loras(
                str(body.get("name", "")),
                files,
                str(body.get("preset", "balanced")),
                str(body.get("mode", "beta")),
                send_to_comfy=bool(body.get("send_to_comfy")),
                comfy_path=comfy,
            ))
            return
        if method == "GET" and parts == ["api", "run"]:
            query = parse_qs(urlparse(self.path).query)
            after = (query.get("after") or ["0"])[0]
            try:
                marker = int(after)
            except ValueError:
                marker = 0
            self._json(200, app.queue.run_snapshot(marker))
            return
        if method == "GET" and len(parts) == 5 and parts[:2] == ["api", "datasets"] and parts[3] == "wave":
            from ..dataset_audio import audio_files, waveform_peaks

            dataset = dataset_dir(app.datasets_root, parts[2])
            match = next((path for path in audio_files(dataset) if path.stem == parts[4]), None)
            if match is None:
                raise DatasetError("Clip not found.", 404)
            self._json(200, waveform_peaks(match, bins=_wave_bins(self.path)))
            return
        if method == "POST" and len(parts) == 6 and parts[:2] == ["api", "datasets"] and parts[3] == "clips" and parts[5] == "session":
            from .clip_session import open_clip_session

            self._json(200, _clip_call(lambda: open_clip_session(dataset_dir(app.datasets_root, parts[2]), parts[4])))
            return
        if method == "GET" and len(parts) == 4 and parts[:2] == ["api", "clip-sessions"] and parts[3] == "media":
            from .clip_session import session_media

            self._file(_clip_call(lambda: session_media(parts[2])), "audio/wav")
            return
        if method == "GET" and len(parts) == 3 and parts[:2] == ["api", "clip-sessions"]:
            from .clip_session import read_clip_session

            self._json(200, _clip_call(lambda: read_clip_session(parts[2])))
            return
        if method == "POST" and len(parts) == 4 and parts[:2] == ["api", "clip-sessions"] and parts[3] == "edit":
            from .clip_session import edit_clip_session

            body = self._body()
            self._json(200, _clip_call(lambda: edit_clip_session(
                parts[2],
                str(body.get("tool", "")),
                float(body.get("start", 0) or 0),
                float(body.get("end", 0) or 0),
            )))
            return
        if method == "POST" and len(parts) == 4 and parts[:2] == ["api", "clip-sessions"] and parts[3] == "commit":
            from .clip_session import commit_clip_session

            self._json(200, _clip_call(lambda: commit_clip_session(parts[2])))
            return
        if method == "POST" and len(parts) == 4 and parts[:2] == ["api", "clip-sessions"] and parts[3] == "discard":
            from .clip_session import discard_clip_session

            discard_clip_session(parts[2])
            self._json(200, {"ok": True})
            return
        if method == "DELETE" and len(parts) == 3 and parts[:2] == ["api", "datasets"]:
            app.queue.snapshot_dataset_thumbnails([parts[2]], app.archives_root)
            delete_dataset(app.datasets_root, parts[2])
            self._json(200, {"deleted": parts[2]})
            return
        if method == "GET" and len(parts) == 3 and parts[:2] == ["api", "datasets"]:
            self._json(200, dataset_detail(app.datasets_root, parts[2]))
            return
        if method == "POST" and len(parts) == 4 and parts[:2] == ["api", "datasets"] and parts[3] == "open":
            folder = dataset_dir(app.datasets_root, parts[2])
            if not folder.is_dir():
                raise DatasetError("Dataset folder not found.", 404)
            try:
                self._json(200, open_in_file_manager(folder))
            except RevealUnavailable as exc:
                self._json(503, {"error": str(exc)})
            except FileNotFoundError as exc:
                self._json(404, {"error": str(exc)})
            return
        if method == "GET" and parts[:3] == ["api", "datasets", "jobs"] and len(parts) == 4:
            kind = {"masks": "mask", "captions": "caption", "audio": "audio", "crops": "crop"}.get(parts[3], "")
            if not kind:
                raise DatasetError("Unknown job.", 404)
            self._json(200, app.jobs.snapshot(kind))
            return
        if method == "GET" and len(parts) == 4 and parts[0] == "media" and parts[2] == "thumbnail":
            from ..dataset_audio import VALID_VIDEO_EXTENSIONS

            path = media_file(dataset_dir(app.datasets_root, parts[1]), parts[3])
            if path.suffix.lower() not in VALID_VIDEO_EXTENSIONS:
                raise DatasetError("Not a video.", 400)
            stat = path.stat()
            body = video_thumbnail(str(path), stat.st_mtime_ns, stat.st_size)
            self.send_response(200)
            self.send_header("Content-Type", "image/jpeg")
            self.send_header("Content-Length", str(len(body)))
            self.send_header("Cache-Control", "private, max-age=60")
            self.end_headers()
            self.wfile.write(body)
            return
        if method == "GET" and len(parts) == 3 and parts[0] == "media":
            path = media_file(dataset_dir(app.datasets_root, parts[1]), parts[2])
            self._file(path)
            return
        if method == "GET" and len(parts) == 4 and parts[0] == "media" and parts[2] == "mask":
            path = mask_file(dataset_dir(app.datasets_root, parts[1]), parts[3])
            self._file(path)
            return
        if method == "POST" and parts == ["api", "datasets"]:
            body = self._body()
            media = str(body["media"]) if body.get("media") is not None else None
            self._json(200, create_dataset(app.datasets_root, str(body.get("name", "")), media))
            return
        if method == "POST" and parts == ["api", "datasets", "archive"]:
            body = self._body()
            names = _names(body.get("names"))
            app.queue.snapshot_dataset_thumbnails(names, app.archives_root)
            self._json(200, {"archived": archive_datasets(app.datasets_root, dataset_archive_dir(app.archives_root), names)})
            return
        if method == "POST" and parts == ["api", "datasets", "restore"]:
            body = self._body()
            names = _names(body.get("names"))
            self._json(200, {"restored": restore_datasets(app.datasets_root, dataset_archive_dir(app.archives_root), names)})
            return
        if method == "PUT" and len(parts) == 6 and parts[:2] == ["api", "datasets"] and parts[3:5] == ["images", "caption"]:
            # /api/datasets/{name}/images/caption/{stem} is awkward. Use the path below.
            raise DatasetError("Not found.", 404)
        if method == "PUT" and len(parts) == 6 and parts[:2] == ["api", "datasets"] and parts[3] == "images" and parts[5] == "caption":
            body = self._body()
            write_caption(app.datasets_root, parts[2], parts[4], str(body.get("caption", "")))
            self._json(200, {"ok": True})
            return
        if method == "POST" and parts == ["api", "datasets", "jobs", "audio", "cancel"]:
            self._json(200, app.jobs.cancel("audio"))
            return
        if method == "POST" and len(parts) == 4 and parts[:2] == ["api", "datasets"] and parts[3] == "files":
            saved = add_files(app.datasets_root, parts[2], self._uploads())
            self._json(200, saved)
            return
        if method == "POST" and len(parts) == 4 and parts[:2] == ["api", "datasets"] and parts[3] == "audio":
            body = self._body()
            self._json(200, app.jobs.start_audio(parts[2], str(body.get("task", "fix")), body))
            return
        if method == "POST" and parts == ["api", "datasets", "jobs", "captions", "cancel"]:
            self._json(200, app.jobs.cancel("caption", allow_idle=self._body().get("allow_idle") is True))
            return
        if method == "POST" and parts == ["api", "datasets", "jobs", "masks", "cancel"]:
            self._json(200, app.jobs.cancel("mask", allow_idle=self._body().get("allow_idle") is True))
            return
        if method == "POST" and parts == ["api", "datasets", "jobs", "crops", "cancel"]:
            self._json(200, app.jobs.cancel("crop", allow_idle=self._body().get("allow_idle") is True))
            return
        if method == "POST" and len(parts) == 4 and parts[:2] == ["api", "datasets"] and parts[3] == "crops":
            self._json(200, app.jobs.start_crops(parts[2], self._body()))
            return
        if method == "POST" and len(parts) == 4 and parts[:2] == ["api", "datasets"] and parts[3] == "duplicates":
            self._json(200, find_duplicates(app.datasets_root, parts[2], _selected_files(self._body())))
            return
        if method == "POST" and len(parts) == 5 and parts[:2] == ["api", "datasets"] and parts[3:5] == ["duplicates", "move"]:
            body = self._body()
            files = body.get("files", [])
            if not isinstance(files, list):
                raise DatasetError("Select the copies to move.")
            self._json(200, move_duplicates(app.datasets_root, parts[2], [str(item) for item in files]))
            return
        if method == "POST" and len(parts) == 4 and parts[:2] == ["api", "datasets"] and parts[3] == "text":
            body = self._body()
            self._json(200, edit_captions(
                app.datasets_root,
                parts[2],
                find=str(body.get("find", "")),
                replacement=str(body.get("replacement", "")),
                prefix=str(body.get("prefix", "")),
                suffix=str(body.get("suffix", "")),
                trigger=str(body.get("trigger", "")),
                ignore_case=bool(body.get("ignore_case", True)),
                write=bool(body.get("write", False)),
                files=_selected_files(body),
            ))
            return
        if method == "POST" and len(parts) == 4 and parts[:2] == ["api", "datasets"] and parts[3] == "replace":
            body = self._body()
            updated = replace_captions(
                app.datasets_root,
                parts[2],
                str(body.get("find", "")),
                str(body.get("replacement", "")),
            )
            self._json(200, {"updated": updated})
            return
        if method == "DELETE" and len(parts) == 5 and parts[:2] == ["api", "datasets"] and parts[3] == "images":
            remove_image(app.datasets_root, parts[2], parts[4])
            self._json(200, {"ok": True})
            return
        if method == "POST" and len(parts) == 4 and parts[:2] == ["api", "datasets"] and parts[3] == "masks":
            body = self._body()
            filename = body.get("file")
            if filename is not None and (not isinstance(filename, str) or not filename):
                raise DatasetError("Select an image file.")
            job = app.jobs.start_masks(
                parts[2],
                str(body.get("kind", "person")),
                float(body.get("floor", 0.1)),
                bool(body.get("overwrite", False)),
                filename,
                _selected_files(body),
            )
            self._json(200, job)
            return
        if method == "POST" and len(parts) == 6 and parts[:2] == ["api", "datasets"] and parts[3] == "masks" and parts[5] == "regenerate":
            body = self._body()
            data = app.jobs.regenerate_mask(parts[2], parts[4], str(body.get("kind", "person")), float(body.get("floor", 0.1)))
            self.send_response(200)
            self.send_header("Content-Type", "image/png")
            self.send_header("Content-Length", str(len(data)))
            self.end_headers()
            self.wfile.write(data)
            return
        if method == "PUT" and len(parts) == 5 and parts[:2] == ["api", "datasets"] and parts[3] == "masks":
            length = int(self.headers.get("Content-Length", "0") or "0")
            if length <= 0 or length > 64_000_000:
                raise DatasetError("Mask upload is empty or too large.", 413)
            data = self.rfile.read(length)
            if len(data) != length:
                raise DatasetError("Mask upload was incomplete.")
            app.jobs.save_mask(parts[2], parts[4], data)
            self._json(200, {"ok": True})
            return
        if method == "DELETE" and len(parts) in (4, 5) and parts[:2] == ["api", "datasets"] and parts[3] == "masks":
            files = _selected_files(self._body()) if len(parts) == 4 else None
            if files is not None:
                for file in files:
                    training_image_file(dataset_dir(app.datasets_root, parts[2]), file)
                for file in files:
                    app.jobs.clear_masks(parts[2], file)
            else:
                app.jobs.clear_masks(parts[2], parts[4] if len(parts) == 5 else None)
            self._json(200, {"ok": True})
            return
        if method == "POST" and len(parts) == 4 and parts[:2] == ["api", "datasets"] and parts[3] == "captions":
            body = self._body()
            stems = body.get("stems")
            job = app.jobs.start_captions(
                parts[2],
                str(body.get("model", "")),
                str(body.get("task", "")),
                bool(body.get("only_missing", False)),
                [str(item) for item in stems] if isinstance(stems, list) else None,
                str(body.get("trigger", "")),
                max_tokens=int(body.get("max_tokens", 120) or 120),
                append=bool(body.get("append", False)),
                static=bool(body.get("static", False)),
                instruction=str(body.get("instruction", "") or ""),
                concept=str(body.get("concept", "") or ""),
            )
            self._json(200, job)
            return
        self._json(404, {"error": "Not found."})

    def _uploads(self) -> list[tuple[str, bytes]]:
        import re

        content_type = self.headers.get("Content-Type", "")
        match = re.search(r'boundary=(?:"([^"]+)"|([^;]+))', content_type)
        if match is None:
            raise DatasetError("Choose files to add.")
        boundary = (match.group(1) or match.group(2) or "").strip().encode("utf-8")
        length = int(self.headers.get("Content-Length", "0") or "0")
        if length <= 0 or length > 2_000_000_000:
            raise DatasetError("That upload is empty or too large.")
        payload = self.rfile.read(length)
        files: list[tuple[str, bytes]] = []
        for part in payload.split(b"--" + boundary):
            if not part or part in {b"--", b"--\r\n"}:
                continue
            chunk = part.strip(b"\r\n")
            if chunk.endswith(b"--"):
                chunk = chunk[:-2].rstrip(b"\r\n")
            header, separator, data = chunk.partition(b"\r\n\r\n")
            if not separator:
                continue
            named = re.search(br'filename="([^"]*)"', header) or re.search(br"filename=([^;\r\n]+)", header)
            if named is None:
                continue
            filename = named.group(1).decode("utf-8", "replace").strip().strip('"')
            if filename:
                files.append((filename, data))
        if not files:
            raise DatasetError("Choose files to add.")
        return files

    def _body(self) -> dict[str, object]:
        length = int(self.headers.get("Content-Length", "0") or "0")
        if length < 0 or length > 2_000_000:
            raise DatasetError("Request is too large.", 413)
        raw = self.rfile.read(length) if length else b""
        if not raw:
            return {}
        try:
            payload = json.loads(raw.decode("utf-8"))
        except (UnicodeError, json.JSONDecodeError):
            raise DatasetError("Expected JSON.") from None
        if not isinstance(payload, dict):
            raise DatasetError("Expected a JSON object.")
        return payload

    def _json(self, status: int, payload: dict[str, object]) -> None:
        if status >= 400:
            _logger.warning("%s %s [%s]: %s", self.command, urlparse(self.path).path, status, payload.get("error", payload))
        body = json.dumps(payload).encode("utf-8")
        self.send_response(status)
        self.send_header("Content-Type", "application/json; charset=utf-8")
        self.send_header("Content-Length", str(len(body)))
        self.send_header("Cache-Control", "no-store")
        self.end_headers()
        self.wfile.write(body)

    def _file(self, path: Path, content_type: str = "") -> None:
        if not path.is_file():
            self._json(404, {"error": "Not found."})
            return
        ctype = content_type or mimetypes.guess_type(path.name)[0] or "application/octet-stream"
        size = path.stat().st_size
        start, end = 0, size - 1
        range_header = self.headers.get("Range")
        if range_header:
            import re

            match = re.fullmatch(r"bytes=(\d*)-(\d*)", range_header)
            if match and any(match.groups()):
                first, last = match.groups()
                if first:
                    start = int(first)
                    end = min(int(last), end) if last else end
                else:
                    start = max(0, size - int(last))
            else:
                start = size
            if start >= size or start > end:
                self.send_response(416)
                self.send_header("Content-Range", f"bytes */{size}")
                self.send_header("Content-Length", "0")
                self.end_headers()
                return
        self.send_response(206 if range_header else 200)
        self.send_header("Content-Type", ctype)
        self.send_header("Accept-Ranges", "bytes")
        if range_header:
            self.send_header("Content-Range", f"bytes {start}-{end}/{size}")
        self.send_header("Content-Length", str(max(0, end - start + 1)))
        self.send_header("Cache-Control", "no-store")
        self.end_headers()
        with path.open("rb") as handle:
            handle.seek(start)
            remaining = end - start + 1
            while remaining > 0:
                chunk = handle.read(min(256 * 1024, remaining))
                if not chunk:
                    break
                self.wfile.write(chunk)
                remaining -= len(chunk)


def _wave_bins(path: str) -> int:
    raw = (parse_qs(urlparse(path).query).get("bins") or ["180"])[0]
    try:
        bins = int(raw)
    except ValueError:
        bins = 180
    return max(16, min(400, bins))


def _clip_call(fn):
    try:
        return fn()
    except RuntimeError as exc:
        raise DatasetError(str(exc)) from exc


def _names(value: object) -> list[str]:
    if not isinstance(value, list):
        raise DatasetError("Expected a list of dataset names.")
    return [str(item) for item in value]


class TrainerServer(ThreadingHTTPServer):
    def __init__(self, address: tuple[str, int], app: App) -> None:
        self.app = app
        super().__init__(address, TrainerHandler)


def serve(datasets_root: Path, archives_root: Path, port: int = PORT) -> TrainerServer:
    server = TrainerServer(("127.0.0.1", port), App(datasets_root, archives_root))
    return server


def warn_missing_trainers() -> None:
    for kind, row in trainer_status().items():
        if kind in ("musubi-main", "sd-scripts") and not row["configured"]:
            _logger.warning(
                "%s trainer missing at %s. Open Settings → General to link an existing folder "
                "or choose Auto-Download. Nothing is downloaded on launch.",
                row["label"], row["path"],
            )


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Musubi Trainer in the browser, on this computer only.")
    parser.add_argument("--port", type=int, default=PORT)
    parser.add_argument("--open", action="store_true", help="Open the page in the system browser.")
    parser.add_argument(
        "--skip-trainer-bootstrap",
        action="store_true",
        help="Compatibility option; trainers are never downloaded on launch.",
    )
    args = parser.parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s")
    datasets_root = default_datasets_root()
    archives_root = default_archives_root(datasets_root)
    datasets_root.mkdir(parents=True, exist_ok=True)
    warn_missing_trainers()
    server = serve(datasets_root, archives_root, args.port)
    host, port = server.server_address[:2]
    print(f"Musubi Trainer at http://{host}:{port}/", flush=True)
    if args.open:
        page = f"http://127.0.0.1:{port}/"
        threading.Thread(target=lambda: (time.sleep(0.4), webbrowser.open(page)), daemon=True).start()
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        print("\nStopped.", flush=True)
    finally:
        server.server_close()
    return 0
