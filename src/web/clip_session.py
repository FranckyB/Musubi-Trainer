"""A working copy of one clip, edited until the bench accepts or cancels it.

Trim, normalize, denoise, and remove-music change only the copy. OK writes that
copy into the dataset and keeps the original. Cancel deletes the copy.
"""
from __future__ import annotations

import os
import shutil
import threading
import uuid
from pathlib import Path

from .. import dataset_audio
from ..dataset_audio import (
    _ffmpeg,
    audio_files,
    can_revert,
    denoise_clip,
    denoise_limit_db,
    ensure_backup,
    has_backup,
    normalize_clip,
    probe_audio,
    publish,
    separate_vocals,
    waveform_peaks,
)

_LOCK = threading.Lock()
_SESSIONS: dict[str, dict[str, object]] = {}


def _folder(session_id: str) -> Path:
    return dataset_audio.workspace_root() / "Temp" / "clip_sessions" / session_id


def _session(session_id: str) -> dict[str, object]:
    with _LOCK:
        found = _SESSIONS.get(session_id)
    if found is None or not Path(str(found["working"])).is_file():
        raise RuntimeError("That clip editor is no longer open.")
    return found


def _clip(dataset: Path, stem: str) -> Path:
    match = next((path for path in audio_files(dataset) if path.stem == stem), None)
    if match is None:
        raise RuntimeError("Clip not found.")
    return match


def _view(session: dict[str, object]) -> dict[str, object]:
    working = Path(str(session["working"]))
    wave = waveform_peaks(working, bins=320)
    return {
        "id": session["id"],
        "file": session["file"],
        "stem": session["stem"],
        "duration": wave["duration"],
        "peaks": wave["peaks"],
        "dirty": bool(session["dirty"]),
        "has_backup": bool(session["has_backup"]),
        "can_revert": bool(session["can_revert"]) or (bool(session["dirty"]) and bool(session["has_backup"])),
        "media": f"/api/clip-sessions/{session['id']}/media?v={session['revision']}",
    }


def _replace(working: Path, produced: Path) -> None:
    temporary = working.with_name("next.wav")
    shutil.copy2(produced, temporary)
    os.replace(temporary, working)
    if produced.resolve() != working.resolve():
        produced.unlink(missing_ok=True)


def open_clip_session(dataset: Path, stem: str) -> dict[str, object]:
    clip = _clip(dataset, stem)
    session_id = uuid.uuid4().hex
    folder = _folder(session_id)
    folder.mkdir(parents=True, exist_ok=True)
    working = folder / "working.wav"
    try:
        _ffmpeg([
            "-loglevel", "error", "-i", str(clip),
            "-vn", "-ac", "1", "-ar", "44100", "-c:a", "pcm_s16le", str(working),
        ])
    except Exception:
        shutil.rmtree(folder, ignore_errors=True)
        raise
    session = {
        "id": session_id,
        "dataset": dataset.resolve(),
        "stem": clip.stem,
        "file": clip.name,
        "working": working,
        "dirty": False,
        "has_backup": has_backup(dataset, clip),
        "can_revert": can_revert(dataset, clip),
        "revision": 1,
    }
    with _LOCK:
        _SESSIONS[session_id] = session
    return _view(session)


def read_clip_session(session_id: str) -> dict[str, object]:
    return _view(_session(session_id))


def session_media(session_id: str) -> Path:
    return Path(str(_session(session_id)["working"]))


def edit_clip_session(session_id: str, tool: str, start: float = 0, end: float = 0) -> dict[str, object]:
    session = _session(session_id)
    working = Path(str(session["working"]))
    produced = working.with_name("step.wav")
    try:
        if tool == "trim":
            if end <= start:
                raise RuntimeError("Trim length must be greater than 0.")
            _ffmpeg([
                "-loglevel", "error", "-ss", f"{start:.3f}", "-to", f"{end:.3f}",
                "-i", str(working), "-vn", "-ac", "1", "-ar", "44100", "-c:a", "pcm_s16le", str(produced),
            ])
        elif tool == "normalize":
            normalize_clip(working, produced, probe_audio(working))
        elif tool == "denoise":
            probe = probe_audio(working)
            denoise_clip(working, produced, denoise_limit_db(probe))
        elif tool == "separate":
            separate_vocals(working, produced)
        elif tool == "fix":
            cleaned, steps = dataset_audio.clean_audio(working, working.parent, lambda: False)
            if not steps:
                return _view(session)
            shutil.copy2(cleaned, produced)
        else:
            raise RuntimeError("Unknown clip tool.")
        _replace(working, produced)
    finally:
        produced.unlink(missing_ok=True)
        for name in ("step-separate.wav", "step-denoise.wav", "step-normalize.wav"):
            working.with_name(name).unlink(missing_ok=True)
    session["dirty"] = True
    session["revision"] = int(session["revision"]) + 1
    return _view(session)


def commit_clip_session(session_id: str) -> dict[str, object]:
    session = _session(session_id)
    dataset = Path(str(session["dataset"]))
    clip = _clip(dataset, str(session["stem"]))
    ensure_backup(dataset, clip)
    published = publish(dataset, clip, Path(str(session["working"])))
    discard_clip_session(session_id)
    return {"file": published.name}


def discard_clip_session(session_id: str) -> None:
    with _LOCK:
        session = _SESSIONS.pop(session_id, None)
    if session is None:
        return
    shutil.rmtree(_folder(session_id), ignore_errors=True)
