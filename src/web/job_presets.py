"""Job presets stored in the same Presets folder the desktop app uses."""

from __future__ import annotations

import json
import re
from pathlib import Path

from ..download_models import workspace_root
from ..launcher_shared import JOB_PRESET_FILE_SUFFIX
from .datasets import DatasetError


def presets_dir() -> Path:
    return workspace_root() / "Presets"


def _slug(value: str) -> str:
    token = re.sub(r"[^A-Za-z0-9._-]+", "-", value.strip()).strip("-._")
    return token or "preset"


def preset_path(family: str, name: str, folder: Path | None = None) -> Path:
    root = (folder or presets_dir()).resolve()
    path = (root / f"{_slug(family)}__{_slug(name)}{JOB_PRESET_FILE_SUFFIX}").resolve()
    if path.parent != root:
        raise DatasetError("That preset name is not allowed.")
    return path


def list_presets(folder: Path | None = None) -> list[dict[str, object]]:
    folder = folder or presets_dir()
    if not folder.is_dir():
        return []
    found: list[dict[str, object]] = []
    for path in sorted(folder.glob(f"*{JOB_PRESET_FILE_SUFFIX}"), key=lambda item: item.name.casefold()):
        try:
            raw = json.loads(path.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError):
            continue
        if not isinstance(raw, dict):
            continue
        name = str(raw.get("name", "")).strip()
        family = str(raw.get("family", "")).strip()
        model = str(raw.get("model", "")).strip()
        values = raw.get("values", {})
        if not name or not (family or model) or not isinstance(values, dict):
            continue
        found.append({
            "name": name,
            "family": family or model,
            "model": model,
            "values": {str(key): str(value) for key, value in values.items() if isinstance(key, str)},
        })
    return found


def save_preset(model: str, family: str, name: str, values: object, folder: Path | None = None) -> dict[str, object]:
    model_name = model.strip()
    family_name = family.strip() or model_name
    preset_name = name.strip()
    if not model_name or not preset_name:
        raise DatasetError("Name the preset and choose a model.")
    if not isinstance(values, dict):
        raise DatasetError("Preset values are missing.")
    stored = {str(key): str(value) for key, value in values.items() if isinstance(key, str)}
    path = preset_path(family_name, preset_name, folder)
    path.parent.mkdir(parents=True, exist_ok=True)
    payload = {"model": model_name, "family": family_name, "name": preset_name, "values": stored}
    path.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    return {"name": preset_name, "family": family_name, "model": model_name, "values": stored}


def delete_preset(family: str, name: str, folder: Path | None = None) -> None:
    path = preset_path(family.strip(), name.strip(), folder)
    if not path.is_file():
        raise DatasetError("Preset not found.", 404)
    path.unlink()
