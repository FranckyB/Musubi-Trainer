"""Open a local folder in the OS file manager.

Used by the web UI so right-click Open Dataset can reveal the dataset folder
the same way a desktop app would (xdg-open / open / explorer).
"""
from __future__ import annotations

import os
import platform
import subprocess
from pathlib import Path


class RevealUnavailable(RuntimeError):
    """Raised when the machine cannot open a folder in a file manager."""


def open_in_file_manager(path: Path) -> dict[str, object]:
    """Reveal ``path`` in the OS file manager and return the absolute path."""
    target = Path(path).expanduser().resolve()
    if not target.is_dir():
        raise FileNotFoundError(f"Folder not found: {target}")

    system = platform.system()
    try:
        if system == "Windows":
            os.startfile(str(target))  # type: ignore[attr-defined]
        elif system == "Darwin":
            subprocess.Popen(["open", str(target)], stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
        else:
            subprocess.Popen(["xdg-open", str(target)], stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    except OSError as exc:
        raise RevealUnavailable(str(exc) or "Could not open the folder.") from exc

    return {"ok": True, "path": str(target)}
