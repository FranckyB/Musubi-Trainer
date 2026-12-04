"""Clone and refresh Kohya trainer checkouts under ``Trainers/``.

Desktop Settings had Auto Download / Update for Musubi Main and sd-scripts.
The browser path uses the same clone/pull helpers so first launch can fetch
missing checkouts without a manual git step.
"""
from __future__ import annotations

import subprocess
from collections.abc import Callable
from pathlib import Path

from . import app_settings

MUSUBI_MAIN_REPO_URL = "https://github.com/kohya-ss/musubi-tuner.git"
MUSUBI_LTX_REPO_URL = "https://github.com/AkaneTendo25/musubi-tuner.git"
MUSUBI_LTX_REPO_BRANCH = "ltx-2-dev"
SD_SCRIPTS_REPO_URL = "https://github.com/kohya-ss/sd-scripts.git"

DEFAULT_BOOTSTRAP_KINDS = ("musubi-main", "sd-scripts")

Logger = Callable[[str], None]


def workspace_dir() -> Path:
    return Path(__file__).resolve().parent.parent


def default_trainers_root(workspace: Path | None = None) -> Path:
    return (workspace or workspace_dir()) / "Trainers"


def configured_trainers_root(settings: dict[str, str], workspace: Path | None = None) -> Path:
    raw = settings.get(app_settings.TRAINERS_ROOT_KEY, "").strip()
    if raw:
        return Path(raw).expanduser()
    legacy = settings.get(app_settings.BACKENDS_ROOT_KEY, "").strip()
    if legacy:
        return Path(legacy).expanduser()
    return default_trainers_root(workspace)


def backend_repo_rows() -> list[tuple[str, str, str, str, str, str]]:
    """label, kind, settings key, default folder name, repo url, optional branch."""
    return [
        ("Musubi Main", "musubi-main", app_settings.MUSUBI_MAIN_DIR_KEY, "musubi-main", MUSUBI_MAIN_REPO_URL, ""),
        ("Musubi LTX", "musubi-ltx", app_settings.MUSUBI_LTX_DIR_KEY, "musubi-ltx", MUSUBI_LTX_REPO_URL, MUSUBI_LTX_REPO_BRANCH),
        ("sd-scripts", "sd-scripts", app_settings.SD_SCRIPTS_DIR_KEY, "sd-scripts", SD_SCRIPTS_REPO_URL, ""),
    ]


def _row_for(kind: str) -> tuple[str, str, str, str, str, str]:
    for row in backend_repo_rows():
        if row[1] == kind:
            return row
    raise KeyError(f"Unknown trainer kind: {kind}")


def configured_backend_dir(settings: dict[str, str], kind: str, workspace: Path | None = None) -> Path:
    label, row_kind, key, folder_name, _url, _branch = _row_for(kind)
    _ = (label, row_kind)
    raw = settings.get(key, "").strip()
    if raw:
        return Path(raw).expanduser()
    if kind == "musubi-main":
        legacy = settings.get(app_settings.MUSUBI_DIR_KEY, "").strip()
        if legacy:
            return Path(legacy).expanduser()
    return configured_trainers_root(settings, workspace) / folder_name


def preferred_backend_dir(settings: dict[str, str], kind: str, workspace: Path | None = None) -> Path:
    _label, _kind, _key, folder_name, _url, _branch = _row_for(kind)
    return configured_trainers_root(settings, workspace) / folder_name


def is_valid_musubi_tuner_dir(path: Path) -> bool:
    if not path.exists() or not path.is_dir():
        return False
    return (
        (path / "pyproject.toml").exists()
        or (path / "src" / "musubi_tuner").is_dir()
        or (path / "flux_2_train_network.py").exists()
    )


def is_valid_sd_scripts_dir(path: Path) -> bool:
    if not path.exists() or not path.is_dir():
        return False
    has_project_marker = (
        (path / "pyproject.toml").exists()
        or (path / "setup.py").exists()
        or (path / "requirements.txt").exists()
    )
    has_train_entry = any(
        (path / name).exists()
        for name in (
            "train_network.py",
            "flux_train_network.py",
            "sdxl_train_network.py",
            "anima_train_network.py",
        )
    )
    return has_project_marker and has_train_entry


def backend_is_valid(kind: str, path: Path) -> bool:
    if kind == "sd-scripts":
        return is_valid_sd_scripts_dir(path)
    return is_valid_musubi_tuner_dir(path)


def _run_git_streaming(command: list[str], logger: Logger | None = None) -> tuple[int, str]:
    try:
        process = subprocess.Popen(
            command,
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            text=True,
            encoding="utf-8",
            errors="replace",
        )
    except OSError as exc:
        return 1, str(exc)

    output_lines: list[str] = []
    assert process.stdout is not None
    for raw_line in process.stdout:
        line = raw_line.rstrip("\r\n")
        output_lines.append(line)
        if logger is not None and line:
            logger(f"[git] {line}")
    process.wait()
    return int(process.returncode or 0), "\n".join(output_lines).strip()


def clone_backend_repo(
    target_dir: Path,
    repo_url: str,
    branch: str = "",
    logger: Logger | None = None,
) -> tuple[bool, str]:
    try:
        target_dir.parent.mkdir(parents=True, exist_ok=True)
    except OSError as exc:
        return False, f"Could not create parent folder:\n{exc}"

    if target_dir.exists():
        if any(target_dir.iterdir()):
            return False, f"Target folder is not empty:\n{target_dir}"
    else:
        try:
            target_dir.mkdir(parents=True, exist_ok=True)
        except OSError as exc:
            return False, f"Could not create target folder:\n{exc}"

    cmd = ["git", "clone"]
    if branch:
        cmd += ["--branch", branch]
    cmd += [repo_url, str(target_dir)]
    if logger is not None:
        logger(f"[Trainers] Running: {' '.join(cmd)}")
    return_code, combined_output = _run_git_streaming(cmd, logger=logger)
    if return_code != 0:
        err_tail = (combined_output or "").strip()
        if len(err_tail) > 1500:
            err_tail = err_tail[-1500:]
        return False, err_tail or "git clone failed."
    return True, ""


def update_backend_repo(repo_dir: Path, logger: Logger | None = None) -> tuple[bool, str]:
    if not repo_dir.exists() or not repo_dir.is_dir():
        return False, f"Backend folder does not exist:\n{repo_dir}"
    if not (repo_dir / ".git").exists():
        return False, f"Backend folder is not a git checkout:\n{repo_dir}"
    cmd = ["git", "-C", str(repo_dir), "pull", "--ff-only"]
    if logger is not None:
        logger(f"[Trainers] Running: {' '.join(cmd)}")
    return_code, combined_output = _run_git_streaming(cmd, logger=logger)
    if return_code != 0:
        err_tail = (combined_output or "").strip()
        if len(err_tail) > 1500:
            err_tail = err_tail[-1500:]
        return False, err_tail or "git pull failed."
    return True, combined_output or "Already up to date."


def _persist_backend_paths(settings: dict[str, str], kind: str, path: Path) -> None:
    trainers_root = configured_trainers_root(settings)
    settings[app_settings.TRAINERS_ROOT_KEY] = str(trainers_root)
    label, row_kind, key, _folder, _url, _branch = _row_for(kind)
    _ = (label, row_kind)
    settings[key] = str(path)
    if kind == "musubi-main":
        settings[app_settings.MUSUBI_DIR_KEY] = str(path)
        settings[app_settings.MUSUBI_PYTHON_KEY] = ""


def ensure_backend(
    kind: str,
    settings: dict[str, str] | None = None,
    *,
    logger: Logger | None = None,
    prefer_trainers_root: bool = True,
) -> tuple[bool, str, Path]:
    """Make sure one trainer checkout exists; clone into Trainers/ when missing."""
    current = settings if settings is not None else app_settings.load_settings()
    label, _kind, _key, _folder, repo_url, branch = _row_for(kind)
    log = logger or (lambda _line: None)

    preferred = preferred_backend_dir(current, kind)
    configured = configured_backend_dir(current, kind)
    target = preferred if prefer_trainers_root else configured

    if backend_is_valid(kind, configured) and (not prefer_trainers_root or configured.resolve() == preferred.resolve()):
        _persist_backend_paths(current, kind, configured)
        return True, f"{label} already configured.", configured

    if prefer_trainers_root and backend_is_valid(kind, preferred):
        _persist_backend_paths(current, kind, preferred)
        return True, f"{label} already present under Trainers.", preferred

    if backend_is_valid(kind, configured) and configured.resolve() != preferred.resolve():
        # Keep an existing custom checkout; do not clone a second copy on startup.
        _persist_backend_paths(current, kind, configured)
        return True, f"{label} already configured outside Trainers.", configured

    log(f"[Trainers] {label}: download started → {target}")
    ok, err = clone_backend_repo(target, repo_url, branch, logger=logger)
    if not ok:
        log(f"[Trainers] {label}: download failed")
        return False, err, target

    _persist_backend_paths(current, kind, target)
    log(f"[Trainers] {label}: download done")
    return True, f"Cloned {label}.", target


def ensure_default_trainers(
    settings: dict[str, str] | None = None,
    *,
    logger: Logger | None = None,
    kinds: tuple[str, ...] = DEFAULT_BOOTSTRAP_KINDS,
) -> dict[str, object]:
    """Clone missing default trainers and write their paths into settings."""
    current = settings if settings is not None else app_settings.load_settings()
    log = logger or print
    results: list[dict[str, object]] = []
    ok_all = True

    current.setdefault(app_settings.TRAINERS_ROOT_KEY, str(default_trainers_root()))
    try:
        Path(current[app_settings.TRAINERS_ROOT_KEY]).expanduser().mkdir(parents=True, exist_ok=True)
    except OSError as exc:
        return {"ok": False, "message": f"Could not create Trainers root: {exc}", "results": []}

    for kind in kinds:
        ok, message, path = ensure_backend(kind, current, logger=log, prefer_trainers_root=True)
        results.append({"kind": kind, "ok": ok, "message": message, "path": str(path)})
        ok_all = ok_all and ok

    app_settings.save_settings(current)
    missing = [row["kind"] for row in results if not row["ok"]]
    if missing:
        message = "Trainer setup incomplete: " + ", ".join(str(item) for item in missing)
    else:
        message = "Trainer checkouts ready."
    return {"ok": ok_all, "message": message, "results": results}


def trainer_status(settings: dict[str, str] | None = None) -> dict[str, dict[str, object]]:
    current = settings if settings is not None else app_settings.load_settings()
    status: dict[str, dict[str, object]] = {}
    for label, kind, _key, _folder, _url, _branch in backend_repo_rows():
        path = configured_backend_dir(current, kind)
        valid = backend_is_valid(kind, path)
        status[kind] = {
            "label": label,
            "path": str(path),
            "configured": valid,
            "action": "Update" if valid else "Auto Download",
        }
    return status


def ensure_or_update(
    which: str,
    settings: dict[str, str] | None = None,
    *,
    logger: Logger | None = None,
) -> str:
    """Settings button helper: pull when present, otherwise clone."""
    kind = {
        "musubi": "musubi-main",
        "musubi-main": "musubi-main",
        "musubi-ltx": "musubi-ltx",
        "sd-scripts": "sd-scripts",
    }.get(which)
    if kind is None:
        raise ValueError("Choose Musubi or sd-scripts.")

    current = settings if settings is not None else app_settings.load_settings()
    path = configured_backend_dir(current, kind)

    if backend_is_valid(kind, path) and (path / ".git").exists():
        ok, output = update_backend_repo(path, logger=logger)
        if not ok:
            raise RuntimeError(output)
        _persist_backend_paths(current, kind, path)
        app_settings.save_settings(current)
        return output

    # Prefer cloning into Trainers/<name> when the configured path is empty/invalid.
    ok, message, _resolved = ensure_backend(kind, current, logger=logger, prefer_trainers_root=True)
    app_settings.save_settings(current)
    if not ok:
        raise RuntimeError(message)
    return message
