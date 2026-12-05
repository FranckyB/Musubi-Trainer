"""Fix the audio in a dataset, and put the original back.

Fix checks each file and runs only the steps it needs, in order: extract a
video's audio, lift a voice off a music bed, quiet a noisy pause, set loudness
to -18 LUFS, then write a caption when the clip has none. A later Fix starts
from the saved original, so a step is never applied twice.

The original bytes and caption stay in the backup. Revert copies them back and
leaves the backup in place, so a failed or repeated revert still has the
original.
"""
from __future__ import annotations

import json
import logging
import array
import ctypes
import importlib.util
import math
import os
import re
import shutil
import subprocess
from pathlib import Path
from typing import Callable

from .download_models import workspace_root
from .launcher_shared import VALID_AUDIO_EXTENSIONS, VALID_VIDEO_EXTENSIONS

LANGUAGES = {
    "English": "en",
    "Chinese": "zh",
    "Japanese": "ja",
    "Korean": "ko",
    "German": "de",
    "French": "fr",
    "Russian": "ru",
    "Portuguese": "pt",
    "Spanish": "es",
    "Italian": "it",
}
WHISPER_MODEL = "large-v3-turbo"
NORMALIZE_FILTER = "loudnorm=I=-18:TP=-1.5:LRA=11"
MINIMAX_CLIP_SECONDS = 5.2
MINIMAX_TRAIN_SECONDS = 124 / 24
# These filenames are in the audio-separator package Setup.sh installs. The
# package downloads the weights. Nothing here is compiled.
VOCAL_MODEL = "mel_band_roformer_kim_ft2_bleedless_unwa.ckpt"
DENOISE_MODEL = "denoise_mel_band_roformer_aufr33_sdr_27.9959.ckpt"
DENOISE_STRONG_MODEL = "denoise_mel_band_roformer_aufr33_aggr_sdr_27.9768.ckpt"

Log = Callable[[str], None]
Stop = Callable[[], bool]
Progress = Callable[[int, int, str], None]
_logger = logging.getLogger(__name__)

_WHISPER = None
_WHISPER_DEVICE = ""
_WHISPER_CPU = False


def ffmpeg_executable() -> str:
    found = shutil.which("ffmpeg")
    if not found:
        raise RuntimeError("ffmpeg was not found. Install it and start the app again.")
    return found


def audio_files(dataset: Path) -> list[Path]:
    if not dataset.is_dir():
        return []
    return sorted(path for path in dataset.iterdir() if path.is_file() and path.suffix.lower() in VALID_AUDIO_EXTENSIONS)


def video_files(dataset: Path) -> list[Path]:
    if not dataset.is_dir():
        return []
    return sorted(path for path in dataset.iterdir() if path.is_file() and path.suffix.lower() in VALID_VIDEO_EXTENSIONS)


def language_code(name: str) -> str | None:
    cleaned = (name or "").strip()
    lowered = cleaned.lower()
    if not cleaned or lowered in {"auto", "auto-detect"}:
        return None
    if cleaned in LANGUAGES:
        return LANGUAGES[cleaned]
    if cleaned in LANGUAGES.values():
        return cleaned
    return None


def plan_for(probe: dict[str, object]) -> list[str]:
    """Steps a clip still needs, in the order they must run."""
    steps: list[str] = []
    duration = float(probe.get("duration") or 0)
    silence = float(probe.get("silence_ratio") or 0)
    flatness = float(probe.get("flatness") or 0)
    if duration >= 6 and silence < 0.06 and flatness >= 0.28:
        steps.append("separate")
    if _needs_denoise(probe):
        steps.append("denoise")
    if _needs_normalize(probe):
        steps.append("normalize")
    return steps


def denoise_limit_db(probe: dict[str, object]) -> float | None:
    quiet = probe.get("rms_quiet_db")
    if quiet is not None and float(quiet) > -36:
        return None
    return 12


def _needs_denoise(probe: dict[str, object]) -> bool:
    quiet = probe.get("rms_quiet_db")
    loud = probe.get("rms_loud_db")
    if quiet is None or loud is None:
        return False
    # A file with no real pauses has a loud "quiet" frame. That is the voice
    # or the music, not a noise floor.
    if float(loud) - float(quiet) < 15:
        return False
    return float(quiet) > -48


def _needs_normalize(probe: dict[str, object]) -> bool:
    lufs = probe.get("lufs")
    peak = probe.get("true_peak")
    if lufs is None:
        return True
    if float(lufs) < -20 or float(lufs) > -12:
        return True
    return peak is not None and float(peak) > -1.0


def _backup_root(dataset: Path) -> Path:
    return workspace_root() / "Temp" / "dataset_audio_backups" / dataset.name


def _safe(name: str) -> str:
    cleaned = re.sub(r"[^A-Za-z0-9._-]+", "_", name).strip("._")
    return cleaned or "clip"


def _read_manifest(folder: Path) -> dict[str, object] | None:
    path = folder / "manifest.json"
    if not path.is_file():
        return None
    try:
        loaded = json.loads(path.read_text(encoding="utf-8"))
    except json.JSONDecodeError:
        return None
    return loaded if isinstance(loaded, dict) else None


def _write_manifest(folder: Path, manifest: dict[str, object]) -> None:
    target = folder / "manifest.json"
    temporary = target.with_suffix(".json.partial")
    temporary.write_text(json.dumps(manifest), encoding="utf-8")
    os.replace(temporary, target)


def _records(dataset: Path) -> list[tuple[Path, dict[str, object]]]:
    root = _backup_root(dataset)
    if not root.is_dir():
        return []
    found: list[tuple[Path, dict[str, object]]] = []
    for folder in sorted(root.iterdir()):
        if not folder.is_dir():
            continue
        manifest = _read_manifest(folder)
        if manifest and manifest.get("source"):
            found.append((folder, manifest))
    return found


def _record_for(dataset: Path, clip: Path) -> tuple[Path, dict[str, object]] | None:
    for folder, manifest in _records(dataset):
        if manifest.get("source") == clip.name or manifest.get("result") == clip.name:
            return folder, manifest
    return None


def _original_file(folder: Path, manifest: dict[str, object]) -> Path:
    suffix = Path(str(manifest.get("source") or "")).suffix.lower()
    return folder / f"original{suffix}"


def has_backup(dataset: Path, clip: Path) -> bool:
    found = _record_for(dataset, clip)
    if not found:
        return False
    folder, manifest = found
    return _original_file(folder, manifest).is_file()


def can_revert(dataset: Path, clip: Path) -> bool:
    found = _record_for(dataset, clip)
    if not found or not clip.is_file():
        return False
    original = _original_file(*found)
    if not original.is_file():
        return False
    if clip.stat().st_size != original.stat().st_size:
        return True
    with clip.open("rb") as current, original.open("rb") as saved:
        while True:
            chunk = current.read(1024 * 1024)
            if chunk != saved.read(1024 * 1024):
                return True
            if not chunk:
                return False


def discard_backup(dataset: Path, clip: Path) -> None:
    found = _record_for(dataset, clip)
    if found:
        shutil.rmtree(found[0], ignore_errors=True)


def ensure_backup(dataset: Path, clip: Path) -> tuple[Path, dict[str, object]]:
    found = _record_for(dataset, clip)
    if found and _original_file(found[0], found[1]).is_file():
        return found
    root = _backup_root(dataset)
    root.mkdir(parents=True, exist_ok=True)
    folder = root / _safe(clip.name)
    if folder.exists() and _read_manifest(folder):
        folder = root / f"{_safe(clip.name)}-{abs(hash(clip.name)) % 100000}"
    folder.mkdir(parents=True, exist_ok=True)
    suffix = clip.suffix.lower()
    shutil.copy2(clip, folder / f"original{suffix}")
    caption = clip.with_suffix(".txt")
    had_caption = caption.is_file()
    if had_caption:
        shutil.copy2(caption, folder / "caption.txt")
    manifest: dict[str, object] = {"source": clip.name, "result": clip.name, "had_caption": had_caption}
    _write_manifest(folder, manifest)
    return folder, manifest


def publish(dataset: Path, clip: Path, produced: Path) -> Path:
    """Put a finished wav in the dataset. The saved original is not moved."""
    if not produced.is_file():
        raise RuntimeError(f"Processed audio was not written for {clip.name}.")
    found = _record_for(dataset, clip)
    if not found:
        raise RuntimeError(f"No original is saved for {clip.name}.")
    folder, manifest = found
    target = dataset / f"{Path(str(manifest['source'])).stem}.wav"
    temporary = target.with_name(target.name + ".partial")
    shutil.copy2(produced, temporary)
    os.replace(temporary, target)
    manifest["result"] = target.name
    _write_manifest(folder, manifest)
    source = dataset / str(manifest["source"])
    if source.is_file() and source.resolve() != target.resolve() and source.suffix.lower() not in VALID_VIDEO_EXTENSIONS:
        source.unlink()
    return target


def revert_clip(dataset: Path, clip: Path) -> str:
    found = _record_for(dataset, clip)
    if not found:
        raise RuntimeError(f"No original is saved for {clip.name}.")
    folder, manifest = found
    original = _original_file(folder, manifest)
    if not original.is_file():
        raise RuntimeError(f"No original is saved for {clip.name}.")
    source_name = str(manifest["source"])
    target = dataset / source_name
    temporary = target.with_name(target.name + ".partial")
    shutil.copy2(original, temporary)
    os.replace(temporary, target)
    result_name = str(manifest.get("result") or source_name)
    if result_name != source_name:
        result = dataset / result_name
        if result.is_file() and result.resolve() != target.resolve():
            result.unlink()
    caption = target.with_suffix(".txt")
    saved_caption = folder / "caption.txt"
    if manifest.get("had_caption") and saved_caption.is_file():
        shutil.copy2(saved_caption, caption)
    else:
        caption.unlink(missing_ok=True)
        if result_name != source_name:
            (dataset / result_name).with_suffix(".txt").unlink(missing_ok=True)
    return source_name


def _wanted(path: Path, stems: set[str] | None) -> bool:
    if not stems:
        return True
    if path.stem in stems:
        return True
    if path.stem.endswith("_audio") and path.stem[: -len("_audio")] in stems:
        return True
    return False


def fix_targets(dataset: Path, stems: set[str] | None = None) -> list[Path]:
    clips = [path for path in audio_files(dataset) if _wanted(path, stems)]
    videos = []
    for video in video_files(dataset):
        extracted = video.with_name(f"{video.stem}_audio.wav")
        if extracted.exists():
            continue
        if _wanted(video, stems):
            videos.append(video)
    return videos + clips


def revert_targets(dataset: Path, stems: set[str] | None = None) -> list[Path]:
    found: list[Path] = []
    for folder, manifest in _records(dataset):
        if not _original_file(folder, manifest).is_file():
            continue
        source_name = str(manifest.get("source") or "")
        result_name = str(manifest.get("result") or source_name)
        if not source_name:
            continue
        if stems and not _wanted(Path(source_name), stems) and not _wanted(Path(result_name), stems):
            continue
        source = dataset / source_name
        result = dataset / result_name
        found.append(result if result.is_file() else source)
    return found


def _run(command: list[str]) -> subprocess.CompletedProcess[str]:
    return subprocess.run(command, capture_output=True, text=True, check=False)


def _ffmpeg(arguments: list[str]) -> subprocess.CompletedProcess[str]:
    result = _run([ffmpeg_executable(), "-y", "-nostdin", *arguments])
    if result.returncode != 0:
        detail = (result.stderr or result.stdout or "").strip()
        raise RuntimeError(detail or "ffmpeg failed.")
    return result


def _numbers(text: str, key: str) -> list[float]:
    values: list[float] = []
    prefix = key + "="
    for line in text.splitlines():
        if prefix not in line:
            continue
        raw = line.split(prefix, 1)[1].strip()
        try:
            number = float(raw)
        except ValueError:
            continue
        if number != number or number == float("-inf"):
            continue
        values.append(number)
    return values


def _percentile(values: list[float], fraction: float) -> float | None:
    if not values:
        return None
    ordered = sorted(values)
    index = min(len(ordered) - 1, max(0, int(round((len(ordered) - 1) * fraction))))
    return ordered[index]


def _optional_float(value: object) -> float | None:
    if value is None or value == "":
        return None
    try:
        number = float(value)
    except (TypeError, ValueError):
        return None
    if number != number or number == float("-inf"):
        return None
    return number


def _duration(path: Path) -> float:
    ffprobe = shutil.which("ffprobe")
    if not ffprobe:
        return 0.0
    result = _run([
        ffprobe, "-v", "error", "-show_entries", "format=duration",
        "-of", "default=noprint_wrappers=1:nokey=1", str(path),
    ])
    return _optional_float(result.stdout.strip()) or 0.0


def probe_audio(path: Path) -> dict[str, object]:
    duration = _duration(path)
    levels = _ffmpeg([
        "-loglevel", "error", "-i", str(path),
        "-af", "astats=metadata=1:reset=1,ametadata=print:key=lavfi.astats.Overall.RMS_level:file=-",
        "-f", "null", "-",
    ])
    rms = _numbers(levels.stdout, "lavfi.astats.Overall.RMS_level")
    spectrum = _ffmpeg([
        "-loglevel", "error", "-i", str(path),
        "-af", "aspectralstats=win_size=1024,ametadata=print:key=lavfi.aspectralstats.1.flatness:file=-",
        "-f", "null", "-",
    ])
    flatness = _numbers(spectrum.stdout, "lavfi.aspectralstats.1.flatness")
    silence = _run([
        ffmpeg_executable(), "-nostdin", "-i", str(path),
        "-af", "silencedetect=noise=-35dB:d=0.3", "-f", "null", "-",
    ])
    pauses = [float(item) for item in re.findall(r"silence_duration:\s*([0-9.]+)", silence.stderr or "")]
    loud = _run([
        ffmpeg_executable(), "-nostdin", "-hide_banner", "-i", str(path),
        "-af", f"{NORMALIZE_FILTER}:print_format=json", "-f", "null", "-",
    ])
    measured: dict[str, object] = {}
    match = re.search(r"\{[^{}]*\"input_i\"[^{}]*\}", loud.stderr or "", re.S)
    if match:
        try:
            loaded = json.loads(match.group(0))
        except json.JSONDecodeError:
            loaded = None
        if isinstance(loaded, dict):
            measured = loaded
    return {
        "duration": duration,
        "lufs": _optional_float(measured.get("input_i")),
        "true_peak": _optional_float(measured.get("input_tp")),
        "loudnorm": measured,
        "silence_ratio": min(1.0, sum(pauses) / duration) if duration else 1.0,
        "flatness": (sum(flatness) / len(flatness)) if flatness else 0.0,
        "rms_quiet_db": _percentile(rms, 0.10),
        "rms_loud_db": _percentile(rms, 0.95),
    }


def extract_wav(video: Path, dest: Path) -> None:
    dest.parent.mkdir(parents=True, exist_ok=True)
    temporary = dest.with_name(dest.name + ".partial")
    try:
        _ffmpeg([
            "-loglevel", "error", "-i", str(video),
            "-vn", "-ac", "1", "-ar", "44100", "-c:a", "pcm_s16le", "-f", "wav", str(temporary),
        ])
        os.replace(temporary, dest)
    finally:
        temporary.unlink(missing_ok=True)


def _separate_stem(source: Path, dest: Path, model: str, stem: str) -> None:
    try:
        from audio_separator.separator import Separator
    except ImportError as exc:
        raise RuntimeError("audio-separator is not installed. Run Setup and start the app again.") from exc
    work = dest.parent / "separated"
    if work.exists():
        shutil.rmtree(work)
    work.mkdir(parents=True)
    models = workspace_root() / "Models" / "audio-separator"
    models.mkdir(parents=True, exist_ok=True)
    try:
        separator = Separator(
            log_level=40,
            output_dir=str(work),
            output_format="WAV",
            output_single_stem=stem,
            model_file_dir=str(models),
            sample_rate=44100,
        )
        separator.load_model(model_filename=model)
        separation_source = source
        original_duration = None
        runner = separator.model_instance
        if getattr(runner, "is_roformer", False):
            import soundfile as sf

            info = sf.info(str(source))
            config = runner.model_data_cfgdict
            segment = runner.segment_size if runner.override_model_segment_size else config.inference.dim_t
            minimum_duration = config.audio.hop_length * (segment - 1) / config.audio.sample_rate
            if info.duration < minimum_duration:
                original_duration = info.duration
                separation_source = work / "padded-input.wav"
                _ffmpeg([
                    "-loglevel", "error", "-i", str(source), "-af",
                    f"apad,atrim=duration={minimum_duration + 0.01:.9f}",
                    "-ar", str(config.audio.sample_rate), "-c:a", "pcm_s16le", str(separation_source),
                ])
        produced: list[Path] = []
        for item in separator.separate(str(separation_source)) or []:
            path = Path(str(item))
            if not path.is_file():
                path = work / str(item)
            if path.is_file():
                produced.append(path)
        if not produced:
            produced = [path for path in work.rglob("*.wav") if path.is_file() and path != separation_source]
        matches = [path for path in produced if stem.lower() in path.name.lower()]
        chosen = matches[-1] if matches else (produced[-1] if produced else None)
        if chosen is None:
            raise RuntimeError(f"No {stem} file was written for {source.name}.")
        trim = ["-t", f"{original_duration:.9f}"] if original_duration is not None else []
        _ffmpeg(["-loglevel", "error", "-i", str(chosen), *trim, "-ac", "1", "-ar", "44100", "-c:a", "pcm_s16le", str(dest)])
    finally:
        shutil.rmtree(work, ignore_errors=True)


def separate_vocals(source: Path, dest: Path) -> None:
    _separate_stem(source, dest, VOCAL_MODEL, "vocals")


def _cuda() -> bool:
    try:
        import torch
    except Exception:
        return False
    return bool(torch.cuda.is_available())


def denoise_clip(source: Path, dest: Path, limit_db: float | None) -> None:
    model = DENOISE_STRONG_MODEL if limit_db is None else DENOISE_MODEL
    _separate_stem(source, dest, model, "dry")


def normalize_clip(source: Path, dest: Path, probe: dict[str, object]) -> None:
    measured = probe.get("loudnorm")
    audio_filter = NORMALIZE_FILTER
    if isinstance(measured, dict) and _optional_float(measured.get("input_i")) is not None:
        linear = "true" if str(measured.get("normalization_type") or "").lower() == "linear" else "false"
        audio_filter = (
            NORMALIZE_FILTER +
            f":measured_I={measured.get('input_i')}:measured_TP={measured.get('input_tp')}"
            f":measured_LRA={measured.get('input_lra')}:measured_thresh={measured.get('input_thresh')}"
            f":offset={measured.get('target_offset')}:linear={linear}"
        )
    _ffmpeg([
        "-loglevel", "error", "-i", str(source),
        "-af", audio_filter, "-ac", "1", "-ar", "44100", "-c:a", "pcm_s16le", str(dest),
    ])


def _cuda_library_error(exc: BaseException) -> bool:
    text = str(exc).lower()
    return "cublas" in text or "cudnn" in text or "cannot be loaded" in text


def _preload_cuda_libs() -> None:
    """Load libcublas.so.12 from the installed wheels before ctranslate2 asks for it."""
    names = ("libcublas.so.12", "libcublasLt.so.12", "libcudnn.so.9")
    roots: list[Path] = []
    for package in ("nvidia.cublas", "nvidia.cudnn", "nvidia.cuda_runtime"):
        spec = importlib.util.find_spec(package)
        if spec is None or not spec.submodule_search_locations:
            continue
        for folder in spec.submodule_search_locations:
            lib = Path(folder) / "lib"
            if lib.is_dir():
                roots.append(lib)
    for soname in names:
        for root in roots:
            path = root / soname
            if not path.is_file():
                continue
            try:
                ctypes.CDLL(str(path), mode=ctypes.RTLD_GLOBAL)
            except OSError:
                continue
            break


def _whisper():
    global _WHISPER, _WHISPER_DEVICE, _WHISPER_CPU
    if _WHISPER is not None:
        return _WHISPER
    try:
        from faster_whisper import WhisperModel
    except ImportError as exc:
        raise RuntimeError("faster-whisper is not installed. Run Setup and start the app again.") from exc
    folder = workspace_root() / "Models" / "faster-whisper"
    folder.mkdir(parents=True, exist_ok=True)
    if _cuda() and not _WHISPER_CPU:
        try:
            _preload_cuda_libs()
            _WHISPER = WhisperModel(
                WHISPER_MODEL,
                device="cuda",
                compute_type="float16",
                download_root=str(folder),
            )
            _WHISPER_DEVICE = "cuda"
            return _WHISPER
        except Exception as exc:
            if not _cuda_library_error(exc):
                raise
            _logger.warning("Whisper CUDA libraries unavailable; retrying on CPU (slower): %s", exc)
    _WHISPER_CPU = True
    _WHISPER = WhisperModel(
        WHISPER_MODEL,
        device="cpu",
        compute_type="int8",
        download_root=str(folder),
    )
    _WHISPER_DEVICE = "cpu"
    return _WHISPER


def _drop_cuda_whisper(exc: BaseException) -> bool:
    global _WHISPER, _WHISPER_DEVICE, _WHISPER_CPU
    if _WHISPER_DEVICE != "cuda" or not _cuda_library_error(exc):
        return False
    _logger.warning("Whisper CUDA libraries unavailable; retrying on CPU (slower): %s", exc)
    _WHISPER = None
    _WHISPER_DEVICE = ""
    _WHISPER_CPU = True
    return True


def _transcribe(path: Path, **kwargs):
    try:
        segments, info = _whisper().transcribe(str(path), **kwargs)
        # Inference runs while consuming the segments, not when transcribe returns.
        return list(segments), info
    except Exception as exc:
        if not _drop_cuda_whisper(exc):
            raise
        segments, info = _whisper().transcribe(str(path), **kwargs)
        return list(segments), info


def transcribe_clip(path: Path, language: str) -> None:
    segments, _info = _transcribe(path, language=language_code(language), vad_filter=False)
    text = " ".join(segment.text.strip() for segment in segments).strip()
    path.with_suffix(".txt").write_text(text, encoding="utf-8")


def _caption_empty(path: Path) -> bool:
    caption = path.with_suffix(".txt")
    return not caption.is_file() or not caption.read_text(encoding="utf-8").strip()


def _repair(dataset: Path, clip: Path, stop: Stop) -> tuple[Path, list[str]]:
    folder, manifest = ensure_backup(dataset, clip)
    original = _original_file(folder, manifest)
    current = original if original.is_file() else clip
    try:
        current, done = clean_audio(current, folder, stop)
        if done and not stop():
            return publish(dataset, clip, current), done
        return clip, []
    finally:
        for name in ("step-separate.wav", "step-denoise.wav", "step-normalize.wav"):
            (folder / name).unlink(missing_ok=True)


def clean_audio(current: Path, folder: Path, stop: Stop) -> tuple[Path, list[str]]:
    done: list[str] = []
    probe = probe_audio(current)
    for tool in ("separate", "denoise", "normalize"):
        if tool in plan_for(probe):
            if stop():
                return current, []
            step = folder / f"step-{tool}.wav"
            if tool == "separate":
                separate_vocals(current, step)
            elif tool == "denoise":
                denoise_clip(current, step, denoise_limit_db(probe))
            else:
                normalize_clip(current, step, probe)
            current = step
            done.append("remove music" if tool == "separate" else tool)
            if tool != "normalize":
                probe = probe_audio(current)
    return current, done


def phrase_segments(
    words: list[dict[str, object]],
    *,
    min_duration: float = 15,
    max_duration: float = 25,
    silence_trim: float = 1,
    discard_under: float = 1,
) -> list[tuple[float, float, str]]:
    """Cut word timings into clips. Silence starts a new clip. Short clips join the next one."""
    if min_duration <= 0 or max_duration < min_duration or silence_trim < 0 or discard_under < 0:
        raise RuntimeError("Split lengths are not usable. Min must be above 0 and max must be at least min.")
    rows: list[tuple[str, float, float]] = []
    for word in words:
        text = str(word.get("word", "")).strip()
        if not text:
            continue
        start = float(word.get("start", 0) or 0)
        end = float(word.get("end", start) or start)
        rows.append((text, start, end if end >= start else start))
    if not rows:
        return []
    groups: list[list[tuple[str, float, float]]] = [[rows[0]]]
    for previous, word in zip(rows, rows[1:]):
        if silence_trim > 0 and (word[1] - previous[2]) > silence_trim:
            groups.append([word])
        else:
            groups[-1].append(word)

    def emit(group: list[tuple[str, float, float]]) -> tuple[float, float, str]:
        start = group[0][1]
        end = group[-1][2] + 0.35
        text = re.sub(r"\s+", " ", " ".join(item[0] for item in group)).strip()
        return start, end, text

    pending: list[tuple[float, float, str]] = []
    for group in groups:
        pieces: list[list[tuple[str, float, float]]] = []
        cursor = 0
        while cursor < len(group):
            stop_at = cursor
            while stop_at + 1 < len(group) and (group[stop_at + 1][2] - group[cursor][1]) <= max_duration:
                stop_at += 1
            pieces.append(group[cursor:stop_at + 1])
            cursor = stop_at + 1
        for piece in pieces:
            pending.append(emit(piece))

    merged: list[tuple[float, float, str]] = []
    index = 0
    while index < len(pending):
        start, end, text = pending[index]
        while (end - start) < min_duration and index + 1 < len(pending):
            index += 1
            _next_start, end, next_text = pending[index]
            text = f"{text} {next_text}".strip()
        merged.append((start, end, text))
        index += 1
    if discard_under > 0:
        merged = [segment for segment in merged if (segment[1] - segment[0]) >= discard_under]
    return merged


def _word_rows(path: Path, language: str) -> list[dict[str, object]]:
    segments, _info = _transcribe(
        path,
        language=language_code(language),
        word_timestamps=True,
        vad_filter=False,
    )
    rows: list[dict[str, object]] = []
    for segment in segments:
        for word in getattr(segment, "words", None) or []:
            text = str(getattr(word, "word", "") or "").strip()
            if not text:
                continue
            rows.append({"word": text, "start": float(word.start), "end": float(word.end)})
    return rows


def minimax_segments(
    words: list[dict[str, object]], duration: float, silence_trim: float,
) -> list[tuple[float, float, str]]:
    """Keep complete words within the training window, preferring sentence and pause boundaries."""
    rows: list[tuple[str, float, float]] = []
    for word in words:
        text = str(word.get("word", "")).strip()
        if not text:
            continue
        start, end = float(word["start"]), float(word["end"])
        if not math.isfinite(start) or not math.isfinite(end) or not 0 <= start <= end <= duration:
            raise RuntimeError(f"Invalid Whisper timestamps for {text!r}: {start}-{end} seconds.")
        if rows and start < rows[-1][1]:
            raise RuntimeError("Whisper word timestamps are out of order; cannot split safely.")
        if end - start > MINIMAX_TRAIN_SECONDS:
            raise RuntimeError(f"Word {text!r} exceeds the MiniMax training window; cannot cut it intact.")
        rows.append((text, start, end))

    # A zero-duration word has no reliable cut boundary; keep it with timed speech.
    timed_rows: list[tuple[str, float, float]] = []
    pending: list[tuple[str, float, float]] = []
    zero_count = 0
    for text, start, end in rows:
        if start == end:
            pending.append((text, start, end))
            zero_count += 1
            continue
        if pending:
            text = " ".join([word[0] for word in pending] + [text])
            start = pending[0][1]
            pending.clear()
        timed_rows.append((text, start, end))
    if pending:
        if not timed_rows:
            raise RuntimeError("Whisper returned only zero-duration words; no usable speech boundaries.")
        text, start, end = timed_rows[-1]
        timed_rows[-1] = (
            " ".join([text] + [word[0] for word in pending]), start, max(end, pending[-1][2]),
        )
    if any(end - start > MINIMAX_TRAIN_SECONDS for _, start, end in timed_rows):
        raise RuntimeError("Zero-duration Whisper words cannot fit with neighboring speech in the MiniMax window.")
    if zero_count:
        _logger.warning("Keeping %d zero-duration Whisper word(s) with neighboring speech.", zero_count)
    rows = timed_rows

    groups: list[list[tuple[str, float, float]]] = []
    for word in rows:
        if groups:
            group = groups[-1]
            previous = group[-1]
            end = max(item[2] for item in group)
            boundary = (
                re.search(r'[.!?][\'")]*$', previous[0]) is not None
                or (silence_trim > 0 and word[1] - end > silence_trim)
                or max(end, word[2]) - group[0][1] > MINIMAX_TRAIN_SECONDS
            )
            if boundary and word[1] >= end:
                groups.append([])
            elif max(end, word[2]) - group[0][1] > MINIMAX_TRAIN_SECONDS:
                raise RuntimeError("Overlapping Whisper words exceed the MiniMax window; cannot split safely.")
        else:
            groups.append([])
        groups[-1].append(word)

    segments: list[tuple[float, float, str]] = []
    for index, group in enumerate(groups):
        start = group[0][1]
        word_end = max(word[2] for word in group)
        next_start = groups[index + 1][0][1] if index + 1 < len(groups) else duration
        end = min(word_end + 0.35, next_start, start + MINIMAX_TRAIN_SECONDS, duration)
        text = re.sub(r"\s+", " ", " ".join(word[0] for word in group)).strip()
        segments.append((start, end, text))
    return segments


def archive_processed_clip(dataset: Path, clip: Path) -> None:
    folder = dataset / "processed"
    folder.mkdir(parents=True, exist_ok=True)
    if folder.resolve().parent != dataset.resolve():
        raise RuntimeError("Processed folder must stay inside the dataset.")
    target = folder / clip.name
    number = 1
    while target.exists() or target.with_suffix(".txt").exists():
        target = folder / f"{clip.stem}_{number}{clip.suffix}"
        number += 1
    caption = clip.with_suffix(".txt")
    shutil.move(str(clip), str(target))
    if caption.is_file():
        shutil.move(str(caption), str(target.with_suffix(".txt")))


def split_dataset(
    dataset: Path,
    log: Log,
    stop: Stop,
    *,
    language: str = "English",
    stems: set[str] | None = None,
    split_min: float = 15,
    split_max: float = 25,
    silence_trim: float = 1,
    discard_under: float = 1,
    progress: Progress | None = None,
    archive_sources: bool = False,
    cleanup: bool = False,
    minimax: bool = False,
) -> dict[str, object]:
    if not 0 < split_min <= split_max or silence_trim < 0 or discard_under < 0:
        raise RuntimeError("Use positive minimum/maximum lengths, with minimum no greater than maximum.")
    targets = [path for path in audio_files(dataset) if _wanted(path, stems)]
    if not targets:
        raise RuntimeError("Nothing to split.")
    created = 0
    skipped = 0
    errors = 0
    last_error = ""
    stopped = False
    total = len(targets)
    for index, clip in enumerate(targets, start=1):
        if stop():
            stopped = True
            break
        line = ""
        try:
            if cleanup:
                clip, _steps = _repair(dataset, clip, stop)
                if stop():
                    stopped = True
                    break
            words = _word_rows(clip, language)
            if minimax:
                duration = _duration(clip)
                if not math.isfinite(duration) or duration <= 0:
                    raise RuntimeError(f"Could not determine audio duration for {clip.name}; ffprobe is required.")
                segments = minimax_segments(words, duration, silence_trim)
            else:
                segments = phrase_segments(
                    words,
                    min_duration=split_min,
                    max_duration=split_max,
                    silence_trim=silence_trim,
                    discard_under=0 if archive_sources else discard_under,
                )
            if not segments:
                skipped += 1
                line = f"{clip.name}: no phrases to split."
            else:
                made = 0
                number = 1
                rejected = []
                for start, end, text in segments:
                    if stop():
                        stopped = True
                        break
                    if (end - start) <= 0 or (not minimax and (not text or (not archive_sources and end - start < 0.35))):
                        continue
                    target = clip.with_name(f"{clip.stem}_chunk_{number:03d}.wav")
                    while target.exists() or target.with_suffix(".txt").exists():
                        number += 1
                        target = clip.with_name(f"{clip.stem}_chunk_{number:03d}.wav")
                    if minimax:
                        _ffmpeg([
                            "-loglevel", "error", "-ss", f"{start:.6f}", "-t", f"{end - start:.6f}", "-i", str(clip),
                            "-vn", "-ac", "1", "-ar", "44100", "-af", "apad",
                            "-t", f"{MINIMAX_CLIP_SECONDS:.3f}", "-c:a", "pcm_s16le", str(target),
                        ])
                    else:
                        _ffmpeg([
                            "-loglevel", "error", "-ss", f"{start:.3f}", "-to", f"{end:.3f}",
                            "-i", str(clip), "-vn", "-ac", "1", "-ar", "44100", "-c:a", "pcm_s16le", str(target),
                        ])
                    target.with_suffix(".txt").write_text(text, encoding="utf-8")
                    if not minimax and archive_sources and end - start < max(0.35, discard_under):
                        rejected.append(target)
                    else:
                        made += 1
                        created += 1
                    number += 1
                for target in rejected:
                    archive_processed_clip(dataset, target)
                if archive_sources and made and not stopped:
                    archive_processed_clip(dataset, clip)
                line = f"{clip.name}: {made} clips." if made else f"{clip.name}: no phrases to split."
                if not made:
                    skipped += 1
        except Exception as exc:
            errors += 1
            last_error = str(exc)
            line = f"{clip.name}: {exc}"
        log(line)
        if progress:
            progress(index, total, line)
        if stopped:
            break
    return {"chunks": created, "skipped": skipped, "errors": errors, "error": last_error, "stopped": stopped}


def waveform_peaks(path: Path, bins: int = 180) -> dict[str, object]:
    duration = _duration(path)
    completed = subprocess.run(
        [ffmpeg_executable(), "-hide_banner", "-nostdin", "-loglevel", "error", "-i", str(path), "-ac", "1", "-ar", "8000", "-f", "s16le", "-"],
        capture_output=True,
        check=False,
    )
    if completed.returncode != 0:
        detail = completed.stderr.decode("utf-8", "replace").strip()
        raise RuntimeError(detail or "Could not read the waveform.")
    raw = completed.stdout
    count = len(raw) // 2
    peaks = [0.0] * bins
    if count:
        samples = array.array("h")
        samples.frombytes(raw[: count * 2])
        width = max(1, len(samples) // bins)
        for index in range(bins):
            chunk = samples[index * width : (index + 1) * width]
            if chunk:
                peaks[index] = round(max(abs(value) for value in chunk) / 32768, 4)
    return {"duration": duration, "peaks": peaks}


def apply_tool(
    dataset: Path,
    log: Log,
    stop: Stop,
    *,
    tool: str,
    language: str = "English",
    stems: set[str] | None = None,
    overwrite: bool = True,
    progress: Progress | None = None,
) -> dict[str, object]:
    if tool == "extract":
        targets = [
            path for path in video_files(dataset)
            if _wanted(path, stems) and not (dataset / f"{path.stem}_audio.wav").is_file()
        ]
    elif tool in {"transcribe", "normalize", "denoise", "separate"}:
        targets = [path for path in audio_files(dataset) if _wanted(path, stems)]
    else:
        raise RuntimeError("Unknown audio tool.")
    if not targets:
        raise RuntimeError("Nothing to process.")
    changed = 0
    skipped = 0
    errors = 0
    last_error = ""
    stopped = False
    total = len(targets)
    for index, clip in enumerate(targets, start=1):
        if stop():
            stopped = True
            break
        line = ""
        produced: Path | None = None
        try:
            if tool == "transcribe":
                if not overwrite and not _caption_empty(clip):
                    skipped += 1
                    line = f"{clip.name}: left as it is (caption already there)."
                else:
                    if progress:
                        progress(index - 1, total, f"Transcribing {clip.name}…")
                    transcribe_clip(clip, language)
                    changed += 1
                    line = f"{clip.name}: caption written."
            elif tool == "extract":
                dest = dataset / f"{clip.stem}_audio.wav"
                extract_wav(clip, dest)
                caption = clip.with_suffix(".txt")
                written = dest.with_suffix(".txt")
                if caption.is_file() and not written.is_file():
                    written.write_text(caption.read_text(encoding="utf-8"), encoding="utf-8")
                archive_processed_clip(dataset, clip)
                line = f"{clip.name}: {dest.name}"
                changed += 1
            else:
                folder, _manifest = ensure_backup(dataset, clip)
                produced = folder / f"step-{tool}.wav"
                if tool == "normalize":
                    normalize_clip(clip, produced, probe_audio(clip))
                elif tool == "denoise":
                    probe = probe_audio(clip)
                    denoise_clip(clip, produced, denoise_limit_db(probe))
                else:
                    separate_vocals(clip, produced)
                publish(dataset, clip, produced)
                line = f"{clip.name}: {tool}."
                changed += 1
        except Exception as exc:
            errors += 1
            last_error = str(exc)
            line = f"{clip.name}: {exc}"
        finally:
            if produced is not None:
                produced.unlink(missing_ok=True)
        log(line)
        if progress:
            progress(index, total, line)
        if stopped:
            break
    return {
        "changed": changed,
        "skipped": skipped,
        "errors": errors,
        "error": last_error,
        "stopped": stopped,
    }


def trim_clip(dataset: Path, clip: Path, start: float, end: float) -> str:
    if end <= start:
        raise RuntimeError("Trim length must be greater than 0.")
    folder, _manifest = ensure_backup(dataset, clip)
    produced = folder / "step-trim.wav"
    try:
        _ffmpeg([
            "-loglevel", "error", "-ss", f"{start:.3f}", "-to", f"{end:.3f}",
            "-i", str(clip), "-vn", "-ac", "1", "-ar", "44100", "-c:a", "pcm_s16le", str(produced),
        ])
        published = publish(dataset, clip, produced)
    finally:
        produced.unlink(missing_ok=True)
    return published.name


def fix_one(dataset: Path, item: Path, language: str, stop: Stop, *, transcribe: bool = True) -> dict[str, object]:
    steps: list[str] = []
    clip = item
    if item.suffix.lower() in VALID_VIDEO_EXTENSIONS:
        if stop():
            return {"changed": False, "transcribed": False, "stopped": True, "line": f"Stopped before {item.name}."}
        wav = item.with_name(f"{item.stem}_audio.wav")
        if not wav.exists():
            extract_wav(item, wav)
            steps.append("extract")
        video_caption = item.with_suffix(".txt")
        if video_caption.is_file() and _caption_empty(wav):
            wav.with_suffix(".txt").write_text(video_caption.read_text(encoding="utf-8"), encoding="utf-8")
        clip = wav
    published, repaired = _repair(dataset, clip, stop)
    steps.extend(repaired)
    if stop() and not repaired:
        return {"changed": False, "transcribed": False, "stopped": True, "line": f"Stopped before {item.name}."}
    transcribed = False
    if transcribe and not stop() and _caption_empty(published):
        transcribe_clip(published, language)
        transcribed = True
        steps.append("caption")
    if steps:
        line = f"{published.name}: {', '.join(steps)}."
    else:
        line = f"{published.name}: left as it is."
    return {"changed": bool(repaired or "extract" in steps), "transcribed": transcribed, "stopped": False, "line": line}


def _tally(dataset: Path, targets: list[Path], worker, log: Log, stop: Stop, progress: Progress | None) -> dict[str, object]:
    fixed = unchanged = transcribed = errors = 0
    last_error = ""
    stopped = False
    total = len(targets)
    for index, item in enumerate(targets, start=1):
        if stop():
            stopped = True
            break
        try:
            outcome = worker(item)
        except Exception as exc:
            errors += 1
            last_error = str(exc)
            line = f"{item.name}: {exc}"
            log(line)
        else:
            line = str(outcome.get("line") or "")
            if outcome.get("stopped"):
                stopped = True
            elif outcome.get("changed"):
                fixed += 1
            else:
                unchanged += 1
            if outcome.get("transcribed"):
                transcribed += 1
            if line:
                log(line)
        if progress:
            progress(index, total, line)
        if stopped:
            break
    return {
        "fixed": fixed,
        "unchanged": unchanged,
        "transcribed": transcribed,
        "errors": errors,
        "error": last_error,
        "stopped": stopped,
    }


def fix_dataset(
    dataset: Path,
    log: Log,
    stop: Stop,
    *,
    language: str = "English",
    stems: set[str] | None = None,
    progress: Progress | None = None,
    transcribe: bool = True,
) -> dict[str, object]:
    targets = fix_targets(dataset, stems)
    if not targets:
        raise RuntimeError("Nothing to fix.")

    def worker(item: Path) -> dict[str, object]:
        return fix_one(dataset, item, language, stop, transcribe=transcribe)

    return _tally(dataset, targets, worker, log, stop, progress)


def revert_dataset(
    dataset: Path,
    log: Log,
    stop: Stop,
    *,
    stems: set[str] | None = None,
    progress: Progress | None = None,
) -> dict[str, object]:
    targets = revert_targets(dataset, stems)
    if not targets:
        raise RuntimeError("Nothing to put back.")
    restored = 0
    errors = 0
    last_error = ""
    stopped = False
    total = len(targets)
    for index, clip in enumerate(targets, start=1):
        if stop():
            stopped = True
            break
        try:
            name = revert_clip(dataset, clip)
        except Exception as exc:
            errors += 1
            last_error = str(exc)
            line = f"{clip.name}: {exc}"
        else:
            restored += 1
            line = f"Restored {name}."
        log(line)
        if progress:
            progress(index, total, line)
    return {"restored": restored, "errors": errors, "error": last_error, "stopped": stopped}
