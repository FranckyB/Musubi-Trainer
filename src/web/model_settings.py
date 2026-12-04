"""Model file paths shown on the Settings models page.

The same records the launcher stores: ``model_paths`` is a JSON map of
model name to component path, and ``extra_search_paths`` holds the ComfyUI
models folder used by Scan.
"""
from __future__ import annotations

import json
import os
from pathlib import Path

from .. import app_settings
from ..download_models import (
    COMPONENT_FRIENDLY_NAMES,
    DOWNLOAD_LOCATION_MODELS_FOLDER,
    DOWNLOAD_LOCATIONS,
    MODELS,
    find_component,
    workspace_root,
)
from ..trainers_bootstrap import (
    configured_trainers_root,
    default_trainers_root,
    preferred_backend_dir,
    trainer_status,
)

_LABELS = {
    "dit": "Model",
    "dit_low": "Model low noise",
    "dit_turbo": "Model turbo",
    "vae": "VAE",
    "video_vae": "Video VAE",
    "audio_vae": "Audio VAE",
    "text_encoder": "Text Encoder",
    "t5": "T5",
    "clip": "CLIP",
}


def component_label(component: str, info: dict) -> str:
    base = _LABELS.get(component, component.replace("_", " ").capitalize())
    folder = str(info.get("folder_name", ""))
    friendly = COMPONENT_FRIENDLY_NAMES.get(folder, "")
    if folder == "zimage-te":
        friendly = "Qwen3 4B"
    elif folder == "minimax-h3-vae":
        friendly = "MiniMax-H3"
    elif folder == "qwen-image-layered-vae":
        friendly = "Qwen-Image Layered VAE"
    if component.startswith("dit"):
        for suffix in (" DiT", " Checkpoint"):
            if friendly.endswith(suffix):
                friendly = friendly.removesuffix(suffix)
                break
    elif component == "text_encoder":
        friendly = friendly.removesuffix(" Text Encoder")
    elif component == "clip":
        friendly = friendly.removeprefix("CLIP ")
    return f"{base} - {friendly}" if friendly else base


def catalog() -> dict[str, list[dict[str, str]]]:
    listed: dict[str, list[dict[str, str]]] = {}
    for model_name, components in MODELS.items():
        listed[model_name] = [
            {"key": component, "label": component_label(component, info)}
            for component, info in components.items()
        ]
    return listed


def _load_json(raw: str, fallback: object) -> object:
    text = (raw or "").strip()
    if not text:
        return fallback
    try:
        return json.loads(text)
    except json.JSONDecodeError:
        return fallback


def _clean_paths(paths: object) -> dict[str, dict[str, str]]:
    if not isinstance(paths, dict):
        return {}
    cleaned: dict[str, dict[str, str]] = {}
    for model_name, component_map in paths.items():
        if model_name not in MODELS or not isinstance(component_map, dict):
            continue
        kept = {
            str(component): str(path).strip()
            for component, path in component_map.items()
            if component in MODELS[model_name] and str(path).strip()
        }
        if kept:
            cleaned[str(model_name)] = kept
    return cleaned


def path_exists(path: str) -> bool:
    raw = str(path or "").strip()
    if len(raw) >= 2 and raw[0] == raw[-1] and raw[0] in {'"', "'"}:
        raw = raw[1:-1].strip()
    if not raw:
        return False
    candidate = Path(os.path.expandvars(raw)).expanduser()
    if candidate.is_file():
        return True
    if not candidate.is_absolute() and (workspace_root() / candidate).is_file():
        return True
    return False


def _found_map(paths: dict[str, dict[str, str]]) -> dict[str, dict[str, bool]]:
    return {
        model_name: {component: path_exists(file_path) for component, file_path in components.items()}
        for model_name, components in paths.items()
    }


def validate_model_paths(paths: object) -> dict[str, object]:
    """Check user-selected files without auto-matching names or saving settings."""
    cleaned = _clean_paths(paths)
    return {"found": _found_map(cleaned)}


def read_model_settings(settings: dict[str, str] | None = None) -> dict[str, object]:
    current = settings if settings is not None else app_settings.load_settings()
    paths = _clean_paths(_load_json(current.get(app_settings.MODEL_PATHS_KEY, ""), {}))
    extra = _load_json(current.get(app_settings.EXTRA_SEARCH_PATHS_KEY, ""), [])
    comfy = ""
    if isinstance(extra, list) and extra:
        comfy = str(extra[0] or "").strip()
    location = current.get(app_settings.MODEL_DOWNLOAD_LOCATION_KEY, DOWNLOAD_LOCATION_MODELS_FOLDER)
    if location not in DOWNLOAD_LOCATIONS:
        location = DOWNLOAD_LOCATION_MODELS_FOLDER
    return {
        "comfy_path": comfy,
        "download_location": location,
        "download_locations": list(DOWNLOAD_LOCATIONS),
        "components": catalog(),
        "paths": paths,
        "found": _found_map(paths),
        "general": read_general(current),
    }


def read_general(settings: dict[str, str] | None = None) -> dict[str, object]:
    current = settings if settings is not None else app_settings.load_settings()
    preferred = _load_json(current.get(app_settings.PREFERRED_PRESETS_BY_FAMILY_KEY, ""), {})
    status = trainer_status(current)
    trainers_root = current.get(app_settings.TRAINERS_ROOT_KEY, "").strip() or str(default_trainers_root())
    musubi = status.get("musubi-main", {})
    sd_scripts = status.get("sd-scripts", {})
    musubi_path = str(musubi.get("path") or preferred_backend_dir(current, "musubi-main"))
    sd_path = str(sd_scripts.get("path") or preferred_backend_dir(current, "sd-scripts"))
    return {
        "trainers_root": trainers_root or str(configured_trainers_root(current)),
        "musubi_main_dir": current.get(app_settings.MUSUBI_MAIN_DIR_KEY, "").strip() or musubi_path,
        "sd_scripts_dir": current.get(app_settings.SD_SCRIPTS_DIR_KEY, "").strip() or sd_path,
        "musubi_main_status": "configured" if musubi.get("configured") else "missing",
        "musubi_main_action": str(musubi.get("action") or "Auto Download"),
        "sd_scripts_status": "configured" if sd_scripts.get("configured") else "missing",
        "sd_scripts_action": str(sd_scripts.get("action") or "Auto Download"),
        "hf_token": current.get(app_settings.HF_TOKEN_KEY, ""),
        "save_every": current.get(app_settings.TRAIN_SAVE_EVERY_N_STEPS_KEY, "250"),
        "preferred": preferred if isinstance(preferred, dict) else {},
    }


def apply_general(settings: dict[str, str], general: object) -> None:
    if not isinstance(general, dict):
        return
    settings[app_settings.TRAINERS_ROOT_KEY] = str(general.get("trainers_root", "") or "").strip()
    settings[app_settings.MUSUBI_MAIN_DIR_KEY] = str(general.get("musubi_main_dir", "") or "").strip()
    settings[app_settings.SD_SCRIPTS_DIR_KEY] = str(general.get("sd_scripts_dir", "") or "").strip()
    settings[app_settings.HF_TOKEN_KEY] = str(general.get("hf_token", "") or "").strip()
    try:
        every = int(str(general.get("save_every", "250")).strip() or "250")
    except ValueError:
        every = 250
    settings[app_settings.TRAIN_SAVE_EVERY_N_STEPS_KEY] = str(every if every > 0 else 250)
    preferred = general.get("preferred")
    if isinstance(preferred, dict):
        kept = {
            str(family): str(name)
            for family, name in preferred.items()
            if str(name).strip() and str(name) != "--------"
        }
        settings[app_settings.PREFERRED_PRESETS_BY_FAMILY_KEY] = json.dumps(kept)


def _sync_legacy_keys(settings: dict[str, str], paths: dict[str, dict[str, str]]) -> None:
    active = (settings.get(app_settings.KLEIN_MODEL_VERSION_KEY, "") or "klein-base-9b").strip() or "klein-base-9b"
    klein = paths.get(active, {})
    settings[app_settings.KLEIN_MODEL_VERSION_KEY] = active
    settings[app_settings.KLEIN_DIT_KEY] = klein.get("dit", "")
    settings[app_settings.KLEIN_VAE_KEY] = klein.get("vae", "")
    settings[app_settings.KLEIN_TEXT_ENCODER_KEY] = klein.get("text_encoder", "")
    ltx = paths.get("ltx-2.3", {})
    settings[app_settings.LTX_MODEL_VERSION_KEY] = "ltx-2.3" if ltx else ""
    settings[app_settings.LTX_DIT_KEY] = ltx.get("dit", "")
    settings[app_settings.LTX_VAE_KEY] = ltx.get("vae", "")
    settings[app_settings.LTX_TEXT_ENCODER_KEY] = ltx.get("text_encoder", "")


def write_model_settings(
    comfy_path: str,
    download_location: str,
    paths: object,
    general: object | None = None,
) -> dict[str, object]:
    settings = app_settings.load_settings()
    cleaned = _clean_paths(paths)
    location = download_location if download_location in DOWNLOAD_LOCATIONS else DOWNLOAD_LOCATION_MODELS_FOLDER
    comfy = str(comfy_path or "").strip()
    settings[app_settings.MODEL_PATHS_KEY] = json.dumps(cleaned)
    settings[app_settings.EXTRA_SEARCH_PATHS_KEY] = json.dumps([comfy] if comfy else [])
    settings[app_settings.MODEL_DOWNLOAD_LOCATION_KEY] = location
    apply_general(settings, general)
    _sync_legacy_keys(settings, cleaned)
    app_settings.save_settings(settings)
    return read_model_settings(app_settings.load_settings())


def scan_model_paths(comfy_path: str, paths: object) -> dict[str, object]:
    """Fill empty component paths from Models/, the Hugging Face cache, and ComfyUI."""
    cleaned = _clean_paths(paths)
    extra = [comfy_path.strip()] if str(comfy_path or "").strip() else None
    found_count = 0
    root = workspace_root()
    for model_name, components in MODELS.items():
        for component in components:
            current = cleaned.get(model_name, {}).get(component, "")
            if current and path_exists(current):
                continue
            hit = find_component(model_name, component, root, extra)
            if hit is None:
                continue
            cleaned.setdefault(model_name, {})[component] = str(hit)
            found_count += 1
    snapshot = read_model_settings()
    snapshot["paths"] = cleaned
    snapshot["found"] = _found_map(cleaned)
    snapshot["comfy_path"] = str(comfy_path or "").strip()
    snapshot["found_count"] = found_count
    return snapshot


def browse_directory(path: str, only: str = "") -> dict[str, object]:
    """List one folder so the settings page can pick a model file.

    ``only="safetensors"`` hides every file that is not a ``.safetensors`` weight.
    Missing paths open their nearest existing parent directory.
    """
    raw = str(path or "").strip() or str(Path.home())
    if len(raw) >= 2 and raw[0] == raw[-1] and raw[0] in {'"', "'"}:
        raw = raw[1:-1].strip()
    candidate = Path(os.path.expandvars(raw)).expanduser()
    if not candidate.is_absolute():
        candidate = workspace_root() / candidate
    missing = not candidate.exists()
    if candidate.is_file():
        candidate = candidate.parent
    while not candidate.exists() and candidate != candidate.parent:
        candidate = candidate.parent
    if not candidate.is_dir():
        raise FileNotFoundError("Folder not found.")
    try:
        resolved = candidate.resolve()
        entries = list(resolved.iterdir())
    except OSError as exc:
        raise PermissionError(str(exc)) from exc
    dirs: list[str] = []
    files: list[str] = []
    for entry in entries:
        if entry.name.startswith("."):
            continue
        if entry.is_dir():
            dirs.append(entry.name)
        elif entry.is_file():
            if only == "safetensors" and not entry.name.casefold().endswith(".safetensors"):
                continue
            files.append(entry.name)
    dirs.sort(key=str.casefold)
    files.sort(key=str.casefold)
    parent = None if resolved.parent == resolved else str(resolved.parent)
    return {
        "path": str(resolved),
        "parent": parent,
        "dirs": dirs,
        "files": files,
        "notice": "The original path was not found. Showing the nearest existing parent folder." if missing else "",
    }
