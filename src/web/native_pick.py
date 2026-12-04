"""Optional OS file and folder dialogs for Settings path fields.

Settings Browse defaults to the in-page path browser so the picker stays
visible in the web UI. Native dialogs (tkinter) remain available only as an
explicit advanced fallback from that browser — they can open behind the
browser window and look broken.
"""
from __future__ import annotations

import os
import threading
from pathlib import Path

_PICK_LOCK = threading.Lock()


class NativePickUnavailable(RuntimeError):
    """Raised when the machine cannot show a native file dialog."""


def _initial_dir(raw: str) -> str:
    text = str(raw or "").strip()
    if not text:
        return str(Path.home())
    candidate = Path(os.path.expandvars(text)).expanduser()
    if candidate.is_file():
        candidate = candidate.parent
    for path in (candidate, *candidate.parents):
        if path.is_dir():
            return str(path)
    return str(Path.home())


def pick_path(*, kind: str, initial: str = "", only: str = "", title: str = "") -> dict[str, object]:
    """Open a native OS dialog and return the chosen path.

    ``kind`` is ``"dir"`` or ``"file"``. ``only="safetensors"`` limits the file
    dialog to weight files, matching the old Settings filter.
    """
    mode = str(kind or "").strip().lower()
    if mode not in {"dir", "file"}:
        raise ValueError("Pick either a folder or a file.")
    start = _initial_dir(initial)
    label = str(title or "").strip() or ("Select folder" if mode == "dir" else "Select file")
    filter_only = str(only or "").strip().lower()

    with _PICK_LOCK:
        try:
            from tkinter import Tk, filedialog
        except Exception as exc:  # pragma: no cover - missing Tk bindings
            raise NativePickUnavailable("Native file dialog is not available.") from exc
        root = Tk()
        root.withdraw()
        try:
            root.attributes("-topmost", True)
            root.lift()
            root.focus_force()
        except Exception:
            pass
        try:
            root.update()
            if mode == "dir":
                picked = filedialog.askdirectory(parent=root, title=label, initialdir=start)
            else:
                filetypes = [("All files", "*.*")]
                if filter_only == "safetensors":
                    filetypes = [
                        ("Safetensors / PTH", "*.safetensors *.pth"),
                        ("All files", "*.*"),
                    ]
                picked = filedialog.askopenfilename(
                    parent=root,
                    title=label,
                    initialdir=start,
                    filetypes=filetypes,
                )
        except Exception as exc:
            raise NativePickUnavailable(str(exc) or "Native file dialog failed.") from exc
        finally:
            root.destroy()

    path = str(picked or "").strip()
    if not path:
        return {"cancelled": True, "path": ""}
    return {"cancelled": False, "path": path}
