"""OS file and folder dialogs for Settings path fields.

The browser file input used to add dataset media cannot give absolute paths.
Settings needs real disk paths, so Browse opens a native desktop dialog and
returns the absolute path.

On Linux, prefer the same class of dialog Firefox uses (xdg-desktop-portal),
then zenity / kdialog, and only then fall back to tkinter. On macOS, prefer
osascript. Tk remains the last-resort fallback on every platform.
"""
from __future__ import annotations

import os
import platform
import secrets
import shutil
import subprocess
import threading
from pathlib import Path
from typing import Callable
from urllib.parse import unquote, urlparse
from urllib.request import url2pathname

_PICK_LOCK = threading.Lock()
_PORTAL_TIMEOUT_MS = 600_000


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


def _path_from_file_uri(uri: str) -> str:
    parsed = urlparse(str(uri or "").strip())
    if parsed.scheme != "file":
        return ""
    return url2pathname(unquote(parsed.path))


def _result(path: str) -> dict[str, object]:
    text = str(path or "").strip()
    if not text:
        return {"cancelled": True, "path": ""}
    return {"cancelled": False, "path": text}


def _desktop_names() -> str:
    return " ".join(
        filter(
            None,
            (
                os.environ.get("XDG_CURRENT_DESKTOP", ""),
                os.environ.get("DESKTOP_SESSION", ""),
                os.environ.get("XDG_SESSION_DESKTOP", ""),
            ),
        )
    ).lower()


def _portal_available() -> bool:
    if platform.system() != "Linux":
        return False
    try:
        import dbus  # type: ignore
    except Exception:
        return False
    try:
        bus = dbus.SessionBus()
        if not bus.name_has_owner("org.freedesktop.portal.Desktop"):
            return False
        portal = bus.get_object(
            "org.freedesktop.portal.Desktop",
            "/org/freedesktop/portal/desktop",
        )
        iface = dbus.Interface(portal, "org.freedesktop.DBus.Introspectable")
        xml = str(iface.Introspect() or "")
        return "org.freedesktop.portal.FileChooser" in xml
    except Exception:
        return False


def _portal_options(*, mode: str, start: str, filter_only: str, token: str) -> dict[str, object]:
    import dbus  # type: ignore

    options: dict[str, object] = {
        "handle_token": token,
        "modal": True,
        "multiple": False,
        "directory": mode == "dir",
        "current_folder": dbus.ByteArray(start.encode("utf-8") + b"\0"),
    }
    if mode == "file" and filter_only == "safetensors":
        weights = ("Safetensors / PTH", [(0, "*.safetensors"), (0, "*.pth")])
        all_files = ("All files", [(0, "*")])
        options["filters"] = [weights, all_files]
        options["current_filter"] = weights
    return dbus.Dictionary(options, signature="sv")


def _portal_result_from_response(response: int, results: object) -> dict[str, object]:
    if int(response) != 0:
        return _result("")
    try:
        uris = list((results or {}).get("uris", []))  # type: ignore[union-attr]
    except Exception:
        uris = []
    if not uris:
        return _result("")
    return _result(_path_from_file_uri(str(uris[0])))


def _pick_portal(*, mode: str, start: str, label: str, filter_only: str) -> dict[str, object]:
    import dbus  # type: ignore
    from dbus.mainloop.glib import DBusGMainLoop  # type: ignore
    from gi.repository import GLib  # type: ignore

    DBusGMainLoop(set_as_default=True)
    bus = dbus.SessionBus()
    portal = bus.get_object(
        "org.freedesktop.portal.Desktop",
        "/org/freedesktop/portal/desktop",
    )
    chooser = dbus.Interface(portal, "org.freedesktop.portal.FileChooser")

    token = f"musubi{secrets.token_hex(8)}"
    sender = bus.get_unique_name()[1:].replace(".", "_")
    request_path = f"/org/freedesktop/portal/desktop/request/{sender}/{token}"
    options = _portal_options(mode=mode, start=start, filter_only=filter_only, token=token)

    loop = GLib.MainLoop()
    holder: dict[str, object] = {}

    def on_response(response: object, results: object) -> None:
        holder["response"] = int(response)  # type: ignore[arg-type]
        holder["results"] = results
        loop.quit()

    def on_timeout() -> bool:
        holder["timed_out"] = True
        try:
            request = bus.get_object("org.freedesktop.portal.Desktop", request_path)
            dbus.Interface(request, "org.freedesktop.portal.Request").Close()
        except Exception:
            pass
        loop.quit()
        return False

    bus.add_signal_receiver(
        on_response,
        dbus_interface="org.freedesktop.portal.Request",
        signal_name="Response",
        path=request_path,
    )
    chooser.OpenFile("", label, options)
    GLib.timeout_add(_PORTAL_TIMEOUT_MS, on_timeout)
    loop.run()

    if holder.get("timed_out"):
        raise NativePickUnavailable("Desktop portal file dialog timed out.")
    return _portal_result_from_response(int(holder.get("response", 1)), holder.get("results"))


def _zenity_available() -> bool:
    return platform.system() == "Linux" and shutil.which("zenity") is not None


def _pick_zenity(*, mode: str, start: str, label: str, filter_only: str) -> dict[str, object]:
    cmd = [
        "zenity",
        "--file-selection",
        f"--title={label}",
        f"--filename={start.rstrip(os.sep) + os.sep}",
    ]
    if mode == "dir":
        cmd.append("--directory")
    elif filter_only == "safetensors":
        cmd.append("--file-filter=Safetensors / PTH | *.safetensors *.pth")
        cmd.append("--file-filter=All files | *")
    try:
        completed = subprocess.run(cmd, capture_output=True, text=True, check=False)
    except OSError as exc:
        raise NativePickUnavailable(str(exc) or "zenity failed.") from exc
    if completed.returncode == 1:
        return _result("")
    if completed.returncode != 0:
        detail = (completed.stderr or completed.stdout or "zenity failed.").strip()
        raise NativePickUnavailable(detail)
    return _result(completed.stdout.strip().splitlines()[0] if completed.stdout.strip() else "")


def _kdialog_available() -> bool:
    return platform.system() == "Linux" and shutil.which("kdialog") is not None


def _pick_kdialog(*, mode: str, start: str, label: str, filter_only: str) -> dict[str, object]:
    if mode == "dir":
        cmd = ["kdialog", "--getexistingdirectory", start, label]
    else:
        cmd = ["kdialog", "--getopenfilename", start]
        if filter_only == "safetensors":
            cmd.append("*.safetensors *.pth|Safetensors / PTH\n*|All files")
        cmd.append(label)
    try:
        completed = subprocess.run(cmd, capture_output=True, text=True, check=False)
    except OSError as exc:
        raise NativePickUnavailable(str(exc) or "kdialog failed.") from exc
    if completed.returncode == 1:
        return _result("")
    if completed.returncode != 0:
        detail = (completed.stderr or completed.stdout or "kdialog failed.").strip()
        raise NativePickUnavailable(detail)
    return _result(completed.stdout.strip().splitlines()[0] if completed.stdout.strip() else "")


def _osascript_available() -> bool:
    return platform.system() == "Darwin" and shutil.which("osascript") is not None


def _pick_osascript(*, mode: str, start: str, label: str, filter_only: str) -> dict[str, object]:
    prompt = label.replace("\\", "\\\\").replace('"', '\\"')
    default = start.replace("\\", "\\\\").replace('"', '\\"')
    if mode == "dir":
        script = (
            f'set theFolder to choose folder with prompt "{prompt}" '
            f'default location POSIX file "{default}"\n'
            "return POSIX path of theFolder"
        )
    else:
        # macOS type codes cannot express "*.safetensors *.pth" cleanly; open any
        # file and let Settings validate the extension when only=safetensors.
        script = (
            f'set theFile to choose file with prompt "{prompt}" '
            f'default location POSIX file "{default}"\n'
            "return POSIX path of theFile"
        )
    try:
        completed = subprocess.run(
            ["osascript", "-e", script],
            capture_output=True,
            text=True,
            check=False,
        )
    except OSError as exc:
        raise NativePickUnavailable(str(exc) or "osascript failed.") from exc
    # User cancel is typically -128 / non-zero with empty or "User canceled."
    err = (completed.stderr or "").lower()
    if completed.returncode != 0:
        if "user canceled" in err or "user cancelled" in err or completed.returncode == 1:
            return _result("")
        detail = (completed.stderr or completed.stdout or "osascript failed.").strip()
        raise NativePickUnavailable(detail)
    return _result(completed.stdout.strip())


def _tk_available() -> bool:
    try:
        from tkinter import Tk, filedialog  # noqa: F401
    except Exception:
        return False
    return True


def _pick_tk(*, mode: str, start: str, label: str, filter_only: str) -> dict[str, object]:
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
    return _result(str(picked or ""))


def _linux_backends() -> list[tuple[str, Callable[[], bool], Callable[..., dict[str, object]]]]:
    desktop = _desktop_names()
    kde_first = "kde" in desktop or "plasma" in desktop
    ordered: list[tuple[str, Callable[[], bool], Callable[..., dict[str, object]]]] = [
        ("portal", _portal_available, _pick_portal),
    ]
    if kde_first:
        ordered.extend(
            [
                ("kdialog", _kdialog_available, _pick_kdialog),
                ("zenity", _zenity_available, _pick_zenity),
            ]
        )
    else:
        ordered.extend(
            [
                ("zenity", _zenity_available, _pick_zenity),
                ("kdialog", _kdialog_available, _pick_kdialog),
            ]
        )
    ordered.append(("tk", _tk_available, _pick_tk))
    return ordered


def _backends() -> list[tuple[str, Callable[[], bool], Callable[..., dict[str, object]]]]:
    system = platform.system()
    if system == "Linux":
        return _linux_backends()
    if system == "Darwin":
        return [
            ("osascript", _osascript_available, _pick_osascript),
            ("tk", _tk_available, _pick_tk),
        ]
    return [("tk", _tk_available, _pick_tk)]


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

    errors: list[str] = []
    with _PICK_LOCK:
        for _name, available, picker in _backends():
            try:
                if not available():
                    continue
            except Exception as exc:
                errors.append(str(exc) or _name)
                continue
            try:
                return picker(mode=mode, start=start, label=label, filter_only=filter_only)
            except NativePickUnavailable as exc:
                errors.append(str(exc) or _name)
                continue
            except Exception as exc:
                errors.append(str(exc) or _name)
                continue

    detail = "; ".join(errors)
    raise NativePickUnavailable(detail or "Native file dialog is not available.")
