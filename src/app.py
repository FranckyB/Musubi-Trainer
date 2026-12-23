import sys
import argparse
import os
import re
import inspect
import json
import ctypes
import socket
import shutil
import subprocess
import threading
import time
import traceback
import webbrowser
from pathlib import Path
from typing import Callable

from . import app_settings
from .download_models import (
    MODELS as DOWNLOAD_MODELS,
    MODEL_FAMILIES as DOWNLOAD_MODEL_FAMILIES,
    MODEL_DISPLAY_NAMES as DOWNLOAD_MODEL_DISPLAY_NAMES,
    JOB_NAME_EQUIVALENCE_BY_MODEL as DOWNLOAD_JOB_NAME_EQUIVALENCE_BY_MODEL,
    COMPONENT_FRIENDLY_NAMES as DOWNLOAD_COMPONENT_FRIENDLY_NAMES,
    DOWNLOAD_LOCATIONS,
    DOWNLOAD_LOCATION_MODELS_FOLDER,
    DOWNLOAD_LOCATION_HUGGINGFACE,
    find_component,
    find_in_extra_paths,
    auto_resolve_klein,
    workspace_root as download_workspace_root,
)
from .runtime_config import RuntimeConfig, runtime_config_from_settings, runtime_config_for_model, resolve_musubi_python
from .train_utils import (
    DEFAULT_LEARNING_RATE,
    DEFAULT_NETWORK_ALPHA,
    DEFAULT_NETWORK_DIM,
    DEFAULT_RESOLUTION,
    DEFAULT_SAVE_EVERY_N_STEPS,
    DEFAULT_TRAIN_STEPS,
    JOB_EXIT_CANCELLED,
    JOB_EXIT_FAILED,
    JOB_EXIT_SUCCESS,
)
from .train_flux2 import run_job as _run_job_flux2, train_models
from .train_sdxl import run_job as _run_job_sdxl
from .train_ltx import run_job as _run_job_ltx
from .train_wan import run_job as _run_job_wan
from .train_zimage import run_job as _run_job_zimage
from .train_qwen import run_job as _run_job_qwen
from .train_krea2 import run_job as _run_job_krea2
from .train_minimax import run_job as _run_job_minimax
from .train_moss import run_job as _run_job_moss
from .lora_merge_utils import (
    compact_merge_selection_token,
    merge_preset_file_token,
    merge_preset_tooltip_text,
    merge_mode_tooltip_text,
    next_merged_output_path,
    post_hoc_ema_mode_args_for_preset,
)
from .launcher_shared import (
    VALID_IMAGE_EXTENSIONS,
    VALID_AUDIO_EXTENSIONS,
    LATENT_SUFFIX,
    DATASET_ORDER_KEY,
    DRAG_START_THRESHOLD_PX,
    DATASET_NAME_PATTERN,
    TRAIN_DIM_ALPHA_CHOICES,
    RESOLUTION_CHOICES,
    OPTIMIZER_TYPE_CHOICES,
    DEFAULT_PRODIGY_OPTIMIZER_ARGS,
    JOB_SETTINGS_FILE_NAME,
    JOBS_ORDER_FILE_NAME,
    JOB_PRESET_FILE_SUFFIX,
    JOB_PROGRESS_FILE_NAME,
    get_positive_int_setting,
    get_non_negative_int_setting,
    get_train_log_backend_setting,
    is_truthy,
    is_valid_folder_name,
    load_dataset_order,
    save_dataset_order,
    latest_checkpoint_for_dataset,
    scan_training_folders,
    dataset_image_files,
    dataset_audio_files,
    dataset_video_files,
    is_step1_ready,
    is_step2_ready,
    is_step3_ready,
    dataset_status,
)

# Model name → run_job function
_KLEIN_MODELS = {"flux2-dev", "klein-base-9b", "klein-9b", "klein-base-4b", "klein-4b"}
_SDXL_MODELS = {"sdxl", "pony", "illustrious"}
_LTX_MODELS = {"ltx-2.3"}
_WAN_MODELS = {"wan2.1-t2v-14b", "wan2.1-i2v-720p-14b", "wan2.1-i2v-480p-14b", "wan2.2-t2v-14b", "wan2.2-i2v-720p-14b", "wan2.2-i2v-480p-14b"}
_ZIMAGE_MODELS = {"zimage-de-turbo"}
_QWEN_MODELS = {"qwen-image", "qwen-image-edit", "qwen-image-edit-2509", "qwen-image-edit-2511", "qwen-image-layered"}
_KREA2_MODELS = {"krea2"}
_MINIMAX_MODELS = {"minimax-h3"}
_MOSS_MODELS = {"moss-image"}
_SD_SCRIPTS_MODELS = _SDXL_MODELS | _MOSS_MODELS

MUSUBI_MAIN_REPO_URL = "https://github.com/kohya-ss/musubi-tuner.git"
MUSUBI_LTX_REPO_URL = "https://github.com/AkaneTendo25/musubi-tuner.git"
MUSUBI_LTX_REPO_BRANCH = "ltx-2-dev"
SD_SCRIPTS_REPO_URL = "https://github.com/kohya-ss/sd-scripts.git"


def _run_job_for_model(model_name: str):
    """Return the appropriate run_job function for a given model name."""
    if model_name in _KLEIN_MODELS:
        return _run_job_flux2
    if model_name in _SDXL_MODELS:
        return _run_job_sdxl
    if model_name in _LTX_MODELS:
        return _run_job_ltx
    if model_name in _WAN_MODELS:
        return _run_job_wan
    if model_name in _ZIMAGE_MODELS:
        return _run_job_zimage
    if model_name in _QWEN_MODELS:
        return _run_job_qwen
    if model_name in _KREA2_MODELS:
        return _run_job_krea2
    if model_name in _MINIMAX_MODELS:
        return _run_job_minimax
    if model_name in _MOSS_MODELS:
        return _run_job_moss
    return None


def _moss_run_job_kwargs(job: dict[str, str]) -> dict[str, object]:
    return {
        "timestep_sampling": str(job.get("timestep_sampling", "sigma") or "sigma"),
        "weighting_scheme": str(job.get("weighting_scheme", "logit_normal") or "logit_normal"),
        "discrete_flow_shift": str(job.get("discrete_flow_shift", "") or ""),
    }


def _load_model_paths_payload(settings: dict[str, str]) -> dict[str, dict[str, str]]:
    try:
        payload = json.loads(settings.get(app_settings.MODEL_PATHS_KEY, "{}") or "{}")
    except Exception:
        payload = {}
    return payload if isinstance(payload, dict) else {}


def _required_model_components_for_launch(model_name: str) -> list[tuple[str, str]]:
    normalized_model_name = (model_name or "").strip().lower()
    if normalized_model_name in _MINIMAX_MODELS:
        return [
            ("dit", "Model (DiT)"),
            ("video_vae", "Video VAE"),
            ("audio_vae", "Audio VAE"),
            ("text_encoder", "Text Encoder"),
        ]
    if normalized_model_name in _WAN_MODELS:
        required = [
            ("dit", "Model (DiT)"),
            ("vae", "VAE"),
            ("text_encoder", "Text Encoder"),
        ]
        if "i2v" in normalized_model_name:
            required.append(("clip", "CLIP"))
        return required
    if normalized_model_name in _LTX_MODELS:
        return [
            ("dit", "Model"),
            ("text_encoder", "Text Encoder"),
        ]
    if normalized_model_name in _SDXL_MODELS:
        return [("dit", "Model")]
    return [
        ("dit", "Model (DiT)"),
        ("vae", "VAE"),
        ("text_encoder", "Text Encoder"),
    ]


def _legacy_component_path(settings: dict[str, str], model_name: str, component: str) -> str:
    normalized_model_name = (model_name or "").strip().lower()
    if normalized_model_name in _KLEIN_MODELS:
        selected_model = (settings.get(app_settings.KLEIN_MODEL_VERSION_KEY, "").strip() or "klein-base-9b").lower()
        if normalized_model_name != selected_model:
            return ""
        key_map = {
            "dit": app_settings.KLEIN_DIT_KEY,
            "vae": app_settings.KLEIN_VAE_KEY,
            "text_encoder": app_settings.KLEIN_TEXT_ENCODER_KEY,
        }
        legacy_key = key_map.get(component)
        return settings.get(legacy_key, "").strip() if legacy_key else ""
    if normalized_model_name in _LTX_MODELS:
        key_map = {
            "dit": app_settings.LTX_DIT_KEY,
            "vae": app_settings.LTX_VAE_KEY,
            "text_encoder": app_settings.LTX_TEXT_ENCODER_KEY,
        }
        legacy_key = key_map.get(component)
        return settings.get(legacy_key, "").strip() if legacy_key else ""
    return ""


def _missing_model_components_for_launch(settings: dict[str, str], model_name: str) -> list[str]:
    model_paths_payload = _load_model_paths_payload(settings)
    stored_paths = model_paths_payload.get(model_name, {})
    if not isinstance(stored_paths, dict):
        stored_paths = {}

    missing_labels: list[str] = []
    for component_key, component_label in _required_model_components_for_launch(model_name):
        raw_path = str(stored_paths.get(component_key, "") or "").strip()
        if not raw_path:
            raw_path = _legacy_component_path(settings, model_name, component_key)
        if not raw_path:
            missing_labels.append(component_label)
    return missing_labels


class LauncherApplication:
    """Phase-1 class wrapper for incremental migration from nested functions."""

    def run(self) -> int:
        return _launch_ui_impl()


def launch_ui() -> int:
    return LauncherApplication().run()


def _launch_ui_impl() -> int:
    try:
        import tkinter as tk
        from tkinter import filedialog, messagebox, simpledialog
        from tkinter import ttk
        from PIL import Image, ImageDraw, ImageTk
        try:
            from tkinterdnd2 import DND_FILES, TkinterDnD  # type: ignore
            tkdnd_available = True
        except Exception:
            DND_FILES = None  # type: ignore[assignment]
            TkinterDnD = None  # type: ignore[assignment]
            tkdnd_available = False
    except ImportError:
        print("Tkinter and Pillow are required for the visual launcher.")
        print("Use CLI mode with names and step flags, or install Pillow.")
        return 1

    class _FileDialogAdapter:
        def __init__(self, tk_filedialog: object) -> None:
            self._tk_filedialog = tk_filedialog
            self._use_kdialog = bool(sys.platform.startswith("linux") and shutil.which("kdialog"))

        def askopenfilename(self, **kwargs: object) -> str:
            if not self._use_kdialog:
                return str(self._tk_filedialog.askopenfilename(**kwargs))

            selection = self._run_kdialog(
                mode="open-file",
                title=str(kwargs.get("title") or "Select file"),
                initialdir=str(kwargs.get("initialdir") or ""),
                filetypes=kwargs.get("filetypes"),
                multiple=False,
            )
            return selection[0] if selection else ""

        def askopenfilenames(self, **kwargs: object) -> tuple[str, ...]:
            if not self._use_kdialog:
                return tuple(self._tk_filedialog.askopenfilenames(**kwargs))

            selection = self._run_kdialog(
                mode="open-file",
                title=str(kwargs.get("title") or "Select files"),
                initialdir=str(kwargs.get("initialdir") or ""),
                filetypes=kwargs.get("filetypes"),
                multiple=True,
            )
            return tuple(selection)

        def askdirectory(self, **kwargs: object) -> str:
            if not self._use_kdialog:
                return str(self._tk_filedialog.askdirectory(**kwargs))

            selection = self._run_kdialog(
                mode="directory",
                title=str(kwargs.get("title") or "Select folder"),
                initialdir=str(kwargs.get("initialdir") or ""),
                filetypes=None,
                multiple=False,
            )
            return selection[0] if selection else ""

        def _resolve_initialdir(self, initialdir: str) -> str:
            candidate = Path(initialdir).expanduser() if initialdir else Path.home()
            if candidate.exists():
                return str(candidate)
            if candidate.parent.exists():
                return str(candidate.parent)
            return str(Path.home())

        def _build_filter(self, filetypes: object) -> str:
            if not isinstance(filetypes, (list, tuple)):
                return "*|All Files"

            filters: list[str] = []
            for entry in filetypes:
                if not isinstance(entry, (list, tuple)) or len(entry) < 2:
                    continue
                label = str(entry[0]).strip() or "Files"
                raw_patterns = str(entry[1]).split()
                patterns = ["*" if pattern == "*.*" else pattern for pattern in raw_patterns if pattern.strip()]
                if not patterns:
                    patterns = ["*"]
                filters.append(f"{' '.join(patterns)}|{label}")

            return "\n".join(filters) if filters else "*|All Files"

        def _run_kdialog(
            self,
            *,
            mode: str,
            title: str,
            initialdir: str,
            filetypes: object,
            multiple: bool,
        ) -> list[str]:
            command = ["kdialog", "--title", title]
            if mode == "directory":
                command.extend(["--getexistingdirectory", self._resolve_initialdir(initialdir)])
            else:
                if multiple:
                    command.extend(["--multiple", "--separate-output"])
                command.extend([
                    "--getopenfilename",
                    self._resolve_initialdir(initialdir),
                    self._build_filter(filetypes),
                ])

            result = subprocess.run(command, capture_output=True, text=True, check=False)
            if result.returncode == 0:
                return [line.strip() for line in result.stdout.splitlines() if line.strip()]
            if result.returncode == 1:
                return []

            print(f"[UI] kdialog failed (exit {result.returncode}), falling back to Tk file dialog.")
            self._use_kdialog = False
            return []

    filedialog = _FileDialogAdapter(filedialog)

    bg_root = "#181818"
    bg_panel = "#242424"
    bg_card = "#2d2d2d"
    fg_text = "#e6e6e6"
    fg_muted = "#a9a9a9"
    border_dark = "#3a3a3a"
    color_green = "#35c46a"
    color_start_enabled = "#35c46a"
    color_start_enabled_active = "#4dd97f"
    color_start_disabled = "#3b3b3b"
    color_start_in_progress = "#ff8c00"
    color_create_job_enabled = "#2f7de1"
    color_create_job_enabled_active = "#4b93ec"
    color_create_job_disabled = "#3b3b3b"
    workspace_dir = Path(__file__).resolve().parent.parent
    default_models_dir = workspace_dir / "Models"
    app_user_model_id = "MusubiTrainer.Launcher"

    if sys.platform == "win32":
        try:
            ctypes.windll.shell32.SetCurrentProcessExplicitAppUserModelID(app_user_model_id)
        except Exception:
            pass

    def set_dark_title_bar(window: tk.Misc) -> None:
        if sys.platform != "win32":
            return
        try:
            hwnd = window.winfo_id()
            value = ctypes.c_int(1)
            # DWMWA_USE_IMMERSIVE_DARK_MODE = 20 (Win10 1809+)
            ctypes.windll.dwmapi.DwmSetWindowAttribute(hwnd, 20, ctypes.byref(value), ctypes.sizeof(value))
        except Exception:
            return

    def center_window(window: tk.Misc) -> None:
        window.update_idletasks()
        width = max(window.winfo_width(), window.winfo_reqwidth())
        height = max(window.winfo_height(), window.winfo_reqheight())
        screen_w = window.winfo_screenwidth()
        screen_h = window.winfo_screenheight()
        pos_x = max(0, (screen_w - width) // 2)
        pos_y = max(0, (screen_h - height) // 2)
        window.geometry(f"+{pos_x}+{pos_y}")

    if tkdnd_available and TkinterDnD is not None:
        try:
            root = TkinterDnD.Tk()
        except Exception as exc:
            # Keep launcher usable even when tkdnd native DLL fails (common 32/64-bit mismatch).
            print(f"[UI] Drag-and-drop disabled: tkinterdnd2/tkdnd failed to load: {exc}")
            tkdnd_available = False

            # TkinterDnD may leave behind a partially-initialized default root window.
            # Clean it up before creating our fallback root to avoid a floating ghost "tk" window.
            try:
                ghost_root = getattr(tk, "_default_root", None)
                if ghost_root is not None:
                    ghost_root.destroy()
                tk._default_root = None  # type: ignore[attr-defined]
            except Exception:
                pass

            root = tk.Tk()
    else:
        root = tk.Tk()
    root.withdraw()
    root.title("Musubi Training Launcher")
    root.geometry("780x1000")
    root.resizable(False, True)
    root.minsize(780, 1000)
    root.configure(bg=bg_root)
    ico_path = Path(__file__).resolve().parent / "icons" / "logo.ico"
    if sys.platform == "win32" and ico_path.exists():
        try:
            root.iconbitmap(default=str(ico_path))
        except Exception:
            pass
    set_dark_title_bar(root)

    settings_state = app_settings.load_settings()
    dataset_order: list[str] = load_dataset_order(settings_state)
    window_position_applied = False
    settings_reset_requested = False

    def default_trainers_root() -> Path:
        return workspace_dir / "Trainers"

    def default_backend_dir(kind: str) -> Path:
        root = default_trainers_root()
        if kind == "musubi-main":
            return root / "musubi-main"
        if kind == "musubi-ltx":
            return root / "musubi-ltx"
        if kind == "sd-scripts":
            return root / "sd-scripts"
        return root / kind

    def configured_trainers_root() -> Path:
        raw = settings_state.get(app_settings.TRAINERS_ROOT_KEY, "").strip()
        if raw:
            return Path(raw).expanduser()

        legacy_raw = settings_state.get(app_settings.BACKENDS_ROOT_KEY, "").strip()
        if legacy_raw:
            return Path(legacy_raw).expanduser()

        return default_trainers_root()

    def configured_backend_dir(setting_key: str, default_kind: str) -> Path:
        raw = settings_state.get(setting_key, "").strip()
        if raw:
            return Path(raw).expanduser()
        return configured_trainers_root() / default_kind

    def has_any_backend_setting() -> bool:
        keys = [app_settings.MUSUBI_DIR_KEY, app_settings.MUSUBI_MAIN_DIR_KEY, app_settings.MUSUBI_LTX_DIR_KEY, app_settings.SD_SCRIPTS_DIR_KEY]
        return any(settings_state.get(key, "").strip() for key in keys)

    def has_any_model_setting() -> bool:
        raw_model_paths = settings_state.get(app_settings.MODEL_PATHS_KEY, "").strip()
        if raw_model_paths:
            try:
                payload = json.loads(raw_model_paths)
            except Exception:
                payload = None
            if isinstance(payload, dict):
                for comp_map in payload.values():
                    if not isinstance(comp_map, dict):
                        continue
                    for path_value in comp_map.values():
                        if str(path_value or "").strip():
                            return True

        legacy_keys = [app_settings.KLEIN_DIT_KEY, app_settings.KLEIN_VAE_KEY, app_settings.KLEIN_TEXT_ENCODER_KEY, app_settings.LTX_DIT_KEY, app_settings.LTX_VAE_KEY, app_settings.LTX_TEXT_ENCODER_KEY]
        return any(settings_state.get(key, "").strip() for key in legacy_keys)

    def is_first_launch_unconfigured() -> bool:
        return (not has_any_backend_setting()) and (not has_any_model_setting())

    def apply_initial_main_window_position() -> None:
        nonlocal window_position_applied
        root.update_idletasks()

        min_width = root.winfo_reqwidth()
        min_height = root.winfo_reqheight()

        saved_size = app_settings.load_window_size(settings_state)
        if saved_size is None:
            width = max(root.winfo_width(), min_width)
            height = max(root.winfo_height(), min_height, 1000)
        else:
            saved_width, saved_height = saved_size
            width = max(min_width, saved_width)
            height = max(min_height, 1000, saved_height)

        screen_w = root.winfo_screenwidth()
        screen_h = root.winfo_screenheight()

        width = min(width, screen_w)
        height = min(height, screen_h)

        saved_pos = app_settings.load_window_position(settings_state)
        if saved_pos is None:
            target_x = max(0, (screen_w - width) // 2)
            target_y = max(0, (screen_h - height) // 2)
        else:
            target_x, target_y = saved_pos

        target_x = min(max(0, target_x), max(0, screen_w - width))
        target_y = min(max(0, target_y), max(0, screen_h - height))
        root.geometry(f"{width}x{height}+{target_x}+{target_y}")
        root.deiconify()
        window_position_applied = True

        def restore_sash() -> None:
            saved_sash = app_settings.parse_int_setting(settings_state, app_settings.SASH_POSITION_KEY)
            if saved_sash is not None and saved_sash > 0:
                try:
                    paned.sashpos(0, saved_sash)
                except Exception:
                    pass
            else:
                try:
                    paned.sashpos(0, int(paned.winfo_height() * 3 / 5))
                except Exception:
                    pass
        root.after(50, restore_sash)

    def save_main_window_position_now() -> None:
        nonlocal settings_state
        if settings_reset_requested:
            return
        settings_state[app_settings.WINDOW_X_KEY] = str(root.winfo_x())
        settings_state[app_settings.WINDOW_Y_KEY] = str(root.winfo_y())
        settings_state[app_settings.WINDOW_WIDTH_KEY] = str(root.winfo_width())
        settings_state[app_settings.WINDOW_HEIGHT_KEY] = str(root.winfo_height())
        try:
            settings_state[app_settings.SASH_POSITION_KEY] = str(paned.sashpos(0))
        except Exception:
            pass
        app_settings.save_settings(settings_state)

    _save_after_id: str | None = None

    def schedule_main_window_position_save(_event: tk.Event) -> None:
        nonlocal _save_after_id
        if not window_position_applied:
            return
        if root.state() != "normal":
            return
        if _save_after_id is not None:
            root.after_cancel(_save_after_id)
        _save_after_id = root.after(300, save_main_window_position_now)

    def on_root_close() -> None:
        if (not settings_reset_requested) and window_position_applied and root.winfo_exists():
            save_main_window_position_now()
        stop_tensorboard_started_by_app()
        root.destroy()

    root.bind("<Configure>", schedule_main_window_position_save)
    root.protocol("WM_DELETE_WINDOW", on_root_close)
    root.after(0, apply_initial_main_window_position)

    style = ttk.Style(root)
    style.theme_use("clam")
    style.configure(".", background=bg_panel, foreground=fg_text, font=("Segoe UI", 9))
    style.configure("TFrame", background=bg_panel)
    style.configure("TLabel", background=bg_panel, foreground=fg_text)
    style.configure(
        "TLabelframe",
        background=bg_panel,
        foreground=fg_text,
        bordercolor=border_dark,
        lightcolor=border_dark,
        darkcolor=border_dark,
    )
    style.configure("TLabelframe.Label", background=bg_panel, foreground=fg_text)
    style.configure(
        "TButton",
        background="#353535",
        foreground=fg_text,
        padding=(10, 2),
        bordercolor=border_dark,
        lightcolor=border_dark,
        darkcolor=border_dark,
        focuscolor="#353535",
        relief="flat",
    )
    style.map("TButton", background=[("active", "#404040")])
    style.configure(
        "TEntry",
        fieldbackground="#1f1f1f",
        foreground=fg_text,
        bordercolor=border_dark,
        lightcolor=border_dark,
        darkcolor=border_dark,
    )
    style.map(
        "TEntry",
        fieldbackground=[("readonly", "#1f1f1f"), ("disabled", "#2a2a2a")],
        foreground=[("disabled", fg_muted)],
    )
    style.configure(
        "Flat.TEntry",
        fieldbackground="#1f1f1f",
        foreground=fg_text,
        borderwidth=0,
        relief="flat",
    )
    style.map(
        "Flat.TEntry",
        fieldbackground=[("readonly", "#1f1f1f"), ("disabled", "#2a2a2a")],
        foreground=[("disabled", fg_muted)],
    )
    # Ensure insertion caret is visible on dark entry backgrounds.
    style.configure("TEntry", insertcolor=fg_text)
    style.configure("Flat.TEntry", insertcolor=fg_text)
    style.configure("PathDisplay.TLabel", background="#1f1f1f", foreground=fg_text)
    style.configure(
        "FamilyHeader.TButton",
        background="#2d2d2d",
        foreground=fg_text,
        font=("Segoe UI", 9, "bold"),
        anchor="w",
        padding=(8, 4),
        focuscolor="#2d2d2d",
    )
    style.map(
        "FamilyHeader.TButton",
        background=[("active", "#383838"), ("pressed", "#383838")],
    )
    style.configure(
        "TCombobox",
        fieldbackground="#1f1f1f",
        background="#1f1f1f",
        foreground=fg_text,
        arrowcolor=fg_text,
        bordercolor=border_dark,
        lightcolor=border_dark,
        darkcolor=border_dark,
    )
    style.map(
        "TCombobox",
        fieldbackground=[("readonly", "#1f1f1f"), ("disabled", "#2a2a2a")],
        foreground=[("readonly", fg_text), ("disabled", fg_muted)],
        background=[("readonly", "#1f1f1f")],
        selectbackground=[("readonly", "#2f4f66")],
        selectforeground=[("readonly", "#ffffff")],
    )
    style.configure("TCombobox", insertcolor=fg_text)
    # Option database fallbacks help classic tk.Entry and themed entries on some platforms.
    root.option_add("*insertBackground", fg_text)
    root.option_add("*insertWidth", 2)
    # Style ttk.Combobox dropdown list to avoid OS-default bright colors.
    root.option_add("*TCombobox*Listbox.background", "#1f1f1f")
    root.option_add("*TCombobox*Listbox.foreground", fg_text)
    root.option_add("*TCombobox*Listbox.selectBackground", "#2f4f66")
    root.option_add("*TCombobox*Listbox.selectForeground", "#ffffff")
    root.option_add("*TCombobox*Listbox.highlightThickness", 0)
    root.option_add("*TCombobox*Listbox.borderWidth", 0)
    style.configure("TCheckbutton", background=bg_panel, foreground=fg_text)
    style.map("TCheckbutton", background=[("active", bg_panel)], foreground=[("disabled", fg_muted)])
    style.configure(
        "TNotebook",
        background=bg_panel,
        borderwidth=0,
        tabmargins=(0, 0, 0, 0),
    )
    style.configure(
        "TNotebook.Tab",
        background="#1f1f1f",
        foreground=fg_muted,
        padding=(10, 5),
        borderwidth=0,
        focuscolor=bg_panel,
    )
    style.map(
        "TNotebook.Tab",
        background=[("selected", bg_panel), ("active", "#2e2e2e")],
        foreground=[("selected", fg_text), ("active", fg_text)],
    )
    style.configure(
        "Card.TFrame",
        background=bg_card,
        relief="solid",
        borderwidth=1,
        bordercolor=border_dark,
        lightcolor=border_dark,
        darkcolor=border_dark,
    )
    style.configure(
        "ActiveCard.TFrame",
        background=bg_card,
        relief="solid",
        borderwidth=2,
        bordercolor="#5a5a5a",
        lightcolor="#5a5a5a",
        darkcolor="#5a5a5a",
    )
    style.configure(
        "SelectedCard.TFrame",
        background=bg_card,
        relief="solid",
        borderwidth=2,
        bordercolor="#5db6ff",
        lightcolor="#5db6ff",
        darkcolor="#5db6ff",
    )
    style.configure(
        "DoneCard.TFrame",
        background="#262626",
        relief="solid",
        borderwidth=1,
        bordercolor="#3e5a47",
        lightcolor="#3e5a47",
        darkcolor="#3e5a47",
    )
    style.configure(
        "DragSourceCard.TFrame",
        background=bg_card,
        relief="solid",
        borderwidth=2,
        bordercolor="#e3b45c",
        lightcolor="#e3b45c",
        darkcolor="#e3b45c",
    )
    style.configure(
        "DropTargetCard.TFrame",
        background=bg_card,
        relief="solid",
        borderwidth=2,
        bordercolor="#7ec4ff",
        lightcolor="#7ec4ff",
        darkcolor="#7ec4ff",
    )
    style.configure("CardTitle.TLabel", background=bg_card, foreground=fg_text)
    style.configure("CardMeta.TLabel", background=bg_card, foreground=fg_muted)
    style.configure("DoneCardTitle.TLabel", background="#262626", foreground=fg_text)
    style.configure("DoneCardMeta.TLabel", background="#262626", foreground=fg_muted)
    style.configure("Card.TCheckbutton", background=bg_card, foreground=fg_text)
    style.map("Card.TCheckbutton", background=[("active", bg_card)], foreground=[("disabled", fg_muted)])
    style.configure(
        "Dataset.Vertical.TScrollbar",
        background="#3a3a3a",
        troughcolor="#2a2a2a",
        bordercolor="#323232",
        lightcolor="#323232",
        darkcolor="#323232",
        arrowcolor="#8c8c8c",
        relief="flat",
        arrowsize=12,
        width=12,
    )
    style.map(
        "Dataset.Vertical.TScrollbar",
        background=[("active", "#454545")],
        arrowcolor=[("active", "#b0b0b0")],
    )
    style.configure(
        "Dark.Vertical.TScrollbar",
        background="#3a3a3a",
        troughcolor="#2a2a2a",
        bordercolor="#323232",
        lightcolor="#323232",
        darkcolor="#323232",
        arrowcolor="#8c8c8c",
        relief="flat",
        arrowsize=12,
        width=12,
    )
    style.map(
        "Dark.Vertical.TScrollbar",
        background=[("active", "#454545")],
        arrowcolor=[("active", "#b0b0b0")],
    )
    style.configure(
        "Dark.Horizontal.TScrollbar",
        background="#3a3a3a",
        troughcolor="#2a2a2a",
        bordercolor="#323232",
        lightcolor="#323232",
        darkcolor="#323232",
        arrowcolor="#8c8c8c",
        relief="flat",
        arrowsize=12,
        width=12,
    )
    style.map(
        "Dark.Horizontal.TScrollbar",
        background=[("active", "#454545")],
        arrowcolor=[("active", "#b0b0b0")],
    )
    style.configure(
        "Queue.Treeview",
        background="#141924",
        fieldbackground="#141924",
        foreground=fg_text,
        font=("Segoe UI", 10),
        borderwidth=0,
        bordercolor="#141924",
        lightcolor="#141924",
        darkcolor="#141924",
        relief="flat",
        rowheight=52,
    )
    style.layout(
        "Queue.Treeview",
        [("Treeview.treearea", {"sticky": "nswe"})],
    )
    style.map(
        "Queue.Treeview",
        background=[("selected", "#1e4a7a")],
    )
    style.configure(
        "Queue.Treeview.Heading",
        background="#1a2233",
        foreground="#8ba7cc",
        font=("Segoe UI", 8, "bold"),
        borderwidth=0,
        relief="flat",
        padding=(4, 6),
    )
    style.map(
        "Queue.Treeview.Heading",
        background=[("active", "#1e2a40")],
    )
    style.configure(
        "QueueAction.TButton",
        background="#3b3b3b",
        foreground=fg_text,
        padding=(10, 3),
        borderwidth=1,
        bordercolor="#505050",
        lightcolor="#6a6a6a",
        darkcolor="#2d2d2d",
        relief="raised",
        focuscolor="#3b3b3b",
        font=("Segoe UI", 9),
    )
    style.map(
        "QueueAction.TButton",
        background=[("active", "#4a4a4a"), ("disabled", "#2f2f2f")],
        foreground=[("disabled", "#8a8a8a")],
    )
    style.configure(
        "StartDisabled.TButton",
        background=color_start_disabled,
        foreground="#c6c6c6",
        padding=(10, 4),
        borderwidth=1,
        bordercolor="#4a4a4a",
        lightcolor="#565656",
        darkcolor="#2f2f2f",
        focuscolor=color_start_disabled,
        relief="raised",
        font=("Segoe UI", 9, "bold"),
    )
    style.map(
        "StartDisabled.TButton",
        background=[("active", color_start_disabled), ("disabled", color_start_disabled)],
        foreground=[("disabled", "#c6c6c6")],
    )
    style.configure(
        "StartPlay.TButton",
        background=color_start_disabled,
        foreground="#ffffff",
        padding=(10, 4),
        borderwidth=1,
        bordercolor="#2ea95a",
        lightcolor="#63e394",
        darkcolor="#238149",
        focuscolor=color_start_disabled,
        relief="raised",
        font=("Segoe UI", 9, "bold"),
    )
    style.map(
        "StartPlay.TButton",
        background=[("active", "#484848"), ("disabled", color_start_disabled)],
        foreground=[("active", "#ffffff"), ("disabled", "#c6c6c6")],
    )
    style.configure(
        "StartEnabled.TButton",
        background=color_start_enabled,
        foreground="#ffffff",
        padding=(10, 4),
        borderwidth=1,
        bordercolor="#2ea95a",
        lightcolor="#63e394",
        darkcolor="#238149",
        focuscolor=color_start_enabled,
        relief="raised",
        font=("Segoe UI", 9, "bold"),
    )
    style.map(
        "StartEnabled.TButton",
        background=[("active", color_start_enabled_active), ("disabled", color_start_disabled)],
        foreground=[("active", "#ffffff"), ("disabled", "#c6c6c6")],
    )
    style.configure(
        "StartInProgress.TButton",
        background=color_start_in_progress,
        foreground="#ffffff",
        padding=(10, 4),
        borderwidth=1,
        bordercolor="#cc7000",
        lightcolor="#ffb347",
        darkcolor="#a85b00",
        focuscolor=color_start_in_progress,
        relief="raised",
        font=("Segoe UI", 9, "bold"),
    )
    style.map(
        "StartInProgress.TButton",
        background=[("active", color_start_in_progress), ("disabled", color_start_in_progress)],
        foreground=[("active", "#ffffff"), ("disabled", "#ffffff")],
    )
    style.configure(
        "CreateJobLarge.TButton",
        background=color_create_job_enabled,
        foreground="#ffffff",
        padding=(10, 4),
        borderwidth=1,
        bordercolor="#2a64ad",
        lightcolor="#6fa8f4",
        darkcolor="#1f4d84",
        focuscolor=color_create_job_enabled,
        relief="raised",
        font=("Segoe UI", 9, "bold"),
    )
    style.map(
        "CreateJobLarge.TButton",
        background=[("active", color_create_job_enabled_active), ("disabled", color_create_job_disabled)],
        foreground=[("active", "#ffffff"), ("disabled", "#c6c6c6")],
    )
    style.configure(
        "Sash",
        sashthickness=6,
        sashrelief="flat",
        background="#2e2e2e",
    )
    style.configure("TPanedwindow", background="#2e2e2e")

    vars_by_name: dict[str, tk.BooleanVar] = {}
    card_widgets: list[tk.Widget] = []
    thumbnail_cache: dict[tuple[str, str, int, int], ImageTk.PhotoImage] = {}
    first_image_cache: dict[str, Path | None] = {}
    audio_count_cache: dict[str, int] = {}
    video_count_cache: dict[str, int] = {}
    checkpoint_cache: dict[str, tuple[Path | None, int]] = {}
    run_state_by_name: dict[str, str] = {}
    card_frame_by_name: dict[str, ttk.Frame] = {}
    card_thumb_by_name: dict[str, ImageTk.PhotoImage] = {}
    resize_after_id: str | None = None
    last_canvas_width = 0
    run_in_progress = False
    run_cancel_event: threading.Event | None = None
    drag_dataset_name: str | None = None
    drag_hover_dataset_name: str | None = None
    drag_preview: tk.Toplevel | None = None
    drag_preview_photo: ImageTk.PhotoImage | None = None
    drag_moved = False
    drag_start_x: int | None = None
    drag_start_y: int | None = None
    last_card_click_name: str | None = None
    last_card_click_time: float = 0.0
    tensorboard_launch_in_progress = False
    tensorboard_started_by_app = False
    tensorboard_process: subprocess.Popen | None = None
    metrics_viewer_button: ttk.Button | None = None
    job_queue: list[dict[str, str]] = []
    queue_drag_index: int | None = None
    queue_drag_moved = False
    queue_drag_allowed = False
    queue_range_selecting = False
    queue_range_anchor: int | None = None
    queue_row_drag_handles: dict[str, tk.Label] = {}
    queue_row_action_buttons: dict[str, tk.Label] = {}
    queue_row_thumb_labels: dict[str, tk.Label] = {}
    queue_row_checkbox_labels: dict[str, tk.Label] = {}
    queue_row_dividers: dict[str, tk.Frame] = {}
    queue_col_dividers: list[tk.Frame] = []
    queue_thumb_by_item: dict[str, ImageTk.PhotoImage] = {}
    queue_selection_anchor: int | None = None
    queue_select_toggle_var: tk.StringVar | None = None
    queue_select_toggle_button: ttk.Button | None = None
    queue_hold_toggle_var: tk.StringVar | None = None
    queue_hold_toggle_button: ttk.Button | None = None
    queue_archive_button: ttk.Button | None = None
    queue_restore_button: ttk.Button | None = None
    queue_delete_button: ttk.Button | None = None
    queue_play_mode = False
    queue_worker_thread: threading.Thread | None = None
    runtime_config = runtime_config_from_settings(settings_state)
    tensorboard_host = "127.0.0.1"
    tensorboard_port = 6006
    tensorboard_url = f"http://{tensorboard_host}:{tensorboard_port}"

    def is_tensorboard_running() -> bool:
        try:
            with socket.create_connection((tensorboard_host, tensorboard_port), timeout=0.3):
                return True
        except OSError:
            return False

    def python_has_module(python_path: Path, module_name: str) -> bool:
        if not python_path.is_file():
            return False
        try:
            result = subprocess.run(
                [str(python_path), "-c", f"import {module_name}"],
                stdout=subprocess.DEVNULL,
                stderr=subprocess.DEVNULL,
                timeout=8,
            )
        except Exception:
            return False
        return result.returncode == 0

    def resolve_tensorboard_python() -> Path | None:
        if runtime_config is None or runtime_config.musubi_python is None:
            return None

        musubi_python = runtime_config.musubi_python
        if python_has_module(musubi_python, "tensorboard"):
            return musubi_python

        return None

    def launch_tensorboard_background() -> bool:
        nonlocal tensorboard_started_by_app, tensorboard_process
        if is_tensorboard_running():
            return True
        if runtime_config is None:
            return False

        logs_root = runtime_config.training_dir
        try:
            logs_root.mkdir(parents=True, exist_ok=True)
        except OSError as exc:
            print(f"[Metrics Viewer] Could not create logs directory: {exc}")
            return False

        python_path = resolve_tensorboard_python()
        if python_path is None:
            print(
                "[Metrics Viewer] TensorBoard is not installed in the app venv Python."
            )
            return False

        command = [
            str(python_path),
            "-m",
            "tensorboard.main",
            "--logdir",
            str(logs_root),
            "--port",
            str(tensorboard_port),
            "--reload_interval",
            "5",
        ]

        popen_kwargs: dict[str, object] = {
            "cwd": str(logs_root),
            "stdout": subprocess.DEVNULL,
            "stderr": subprocess.DEVNULL,
        }
        if sys.platform == "win32":
            popen_kwargs["creationflags"] = (
                getattr(subprocess, "CREATE_NO_WINDOW", 0)
                | getattr(subprocess, "DETACHED_PROCESS", 0)
                | getattr(subprocess, "CREATE_NEW_PROCESS_GROUP", 0)
            )

        try:
            process = subprocess.Popen(command, **popen_kwargs)
            tensorboard_process = process
            tensorboard_started_by_app = True
        except OSError as exc:
            print(f"[Metrics Viewer] Could not start TensorBoard: {exc}")
            return False

        for _ in range(30):
            if is_tensorboard_running():
                return True
            if process.poll() is not None:
                print("[Metrics Viewer] TensorBoard process exited before becoming ready.")
                return False
            time.sleep(0.1)

        # Slow startup is common; if the process is still alive, treat this as launched.
        if process.poll() is None:
            print("[Metrics Viewer] TensorBoard is still starting in the background.")
            return True

        return False

    def stop_tensorboard_started_by_app() -> None:
        nonlocal tensorboard_started_by_app, tensorboard_process
        if not tensorboard_started_by_app:
            return
        if tensorboard_process is None:
            return

        if tensorboard_process.poll() is not None:
            tensorboard_started_by_app = False
            tensorboard_process = None
            return

        try:
            tensorboard_process.terminate()
            tensorboard_process.wait(timeout=3)
        except Exception:
            try:
                tensorboard_process.kill()
                tensorboard_process.wait(timeout=3)
            except Exception:
                pass
        finally:
            tensorboard_started_by_app = False
            tensorboard_process = None

    def maybe_autostart_tensorboard() -> None:
        if runtime_config is None:
            return
        if settings_state.get(app_settings.TRAIN_AUTO_START_TENSORBOARD_KEY, "0").strip().lower() not in {"1", "true", "yes", "on"}:
            return
        threading.Thread(target=launch_tensorboard_background, daemon=True).start()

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
        has_train_entry = any((path / name).exists() for name in (
            "train_network.py",
            "flux_train_network.py",
            "sdxl_train_network.py",
            "anima_train_network.py",
        ))
        return has_project_marker and has_train_entry

    def backend_kind_for_model(model_name: str) -> str:
        if model_name in _SD_SCRIPTS_MODELS:
            return "sd-scripts"
        if model_name in _LTX_MODELS:
            return "musubi-ltx"
        return "musubi-main"

    def backend_repo_rows() -> list[tuple[str, str, str, str, str, str]]:
        return [
            (
                "Musubi Main",
                "musubi-main",
                app_settings.MUSUBI_MAIN_DIR_KEY,
                str(default_backend_dir("musubi-main")),
                MUSUBI_MAIN_REPO_URL,
                "",
            ),
            (
                "Musubi LTX",
                "musubi-ltx",
                app_settings.MUSUBI_LTX_DIR_KEY,
                str(default_backend_dir("musubi-ltx")),
                MUSUBI_LTX_REPO_URL,
                MUSUBI_LTX_REPO_BRANCH,
            ),
            (
                "sd-scripts",
                "sd-scripts",
                app_settings.SD_SCRIPTS_DIR_KEY,
                str(default_backend_dir("sd-scripts")),
                SD_SCRIPTS_REPO_URL,
                "",
            ),
        ]

    def configured_backend_dirs() -> dict[str, Path]:
        root = configured_trainers_root()
        main_raw = settings_state.get(app_settings.MUSUBI_MAIN_DIR_KEY, "").strip()
        ltx_raw = settings_state.get(app_settings.MUSUBI_LTX_DIR_KEY, "").strip()
        sd_raw = settings_state.get(app_settings.SD_SCRIPTS_DIR_KEY, "").strip()

        legacy_raw = settings_state.get(app_settings.MUSUBI_DIR_KEY, "").strip()
        legacy_path = Path(legacy_raw).expanduser() if legacy_raw else None

        main_dir = Path(main_raw).expanduser() if main_raw else (legacy_path if legacy_path is not None else root / "musubi-main")
        ltx_dir = Path(ltx_raw).expanduser() if ltx_raw else (root / "musubi-ltx")
        sd_dir = Path(sd_raw).expanduser() if sd_raw else (root / "sd-scripts")
        return {
            "musubi-main": main_dir,
            "musubi-ltx": ltx_dir,
            "sd-scripts": sd_dir,
        }

    def backend_is_valid(kind: str, path: Path) -> bool:
        if kind == "sd-scripts":
            return is_valid_sd_scripts_dir(path)
        return is_valid_musubi_tuner_dir(path)

    def required_backends_ready() -> bool:
        # Keep compatibility with older call sites; startup no longer requires all backends.
        # A backend should only gate model visibility, not app launch.
        return True

    def apply_musubi_dir_setting(musubi_dir: Path) -> bool:
        nonlocal runtime_config, settings_state
        if not is_valid_musubi_tuner_dir(musubi_dir):
            return False
        settings_state[app_settings.MUSUBI_DIR_KEY] = str(musubi_dir)
        settings_state[app_settings.MUSUBI_MAIN_DIR_KEY] = str(musubi_dir)
        settings_state[app_settings.MUSUBI_PYTHON_KEY] = ""
        settings_state.setdefault(app_settings.TRAINERS_ROOT_KEY, str(default_trainers_root()))
        app_settings.save_settings(settings_state)
        runtime_config = runtime_config_from_settings(settings_state)
        return runtime_config is not None

    def _run_git_streaming(
        command: list[str],
        logger: Callable[[str], None] | None = None,
    ) -> tuple[int, str]:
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
        output = "\n".join(output_lines).strip()
        return int(process.returncode or 0), output

    def clone_backend_repo(
        target_dir: Path,
        repo_url: str,
        branch: str = "",
        logger: Callable[[str], None] | None = None,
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

    def update_backend_repo(repo_dir: Path, logger: Callable[[str], None] | None = None) -> tuple[bool, str]:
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

    def persist_dataset_order() -> None:
        nonlocal settings_state
        save_dataset_order(settings_state, dataset_order)
        app_settings.save_settings(settings_state)

    def datasets_root_dir() -> Path:
        return runtime_config.training_dir.parent / "Datasets"

    def ensure_datasets_root_dir() -> Path:
        path = datasets_root_dir()
        path.mkdir(parents=True, exist_ok=True)
        return path

    def dataset_dir_path(dataset_name: str) -> Path:
        return datasets_root_dir() / dataset_name

    def training_job_dir_path(training_name: str) -> Path:
        return runtime_config.training_dir / training_name

    def resolve_ffmpeg_executable() -> str:
        ffmpeg_path = shutil.which("ffmpeg")
        if not ffmpeg_path:
            raise RuntimeError(
                "ffmpeg was not found in PATH. Install ffmpeg to convert MiniMax audio clips into video clips."
            )
        ffmpeg_executable = str(Path(ffmpeg_path).resolve())
        if not Path(ffmpeg_executable).exists():
            raise RuntimeError(f"Resolved ffmpeg path does not exist: {ffmpeg_executable}")
        return ffmpeg_executable

    def unique_media_stem(base_stem: str, used_stems: set[str], fallback_suffix: str) -> str:
        candidate = base_stem
        if candidate not in used_stems:
            used_stems.add(candidate)
            return candidate

        normalized_suffix = fallback_suffix.strip().lower() or "audio"
        candidate = f"{base_stem}_{normalized_suffix}"
        if candidate not in used_stems:
            used_stems.add(candidate)
            return candidate

        counter = 2
        while True:
            candidate = f"{base_stem}_{normalized_suffix}_{counter}"
            if candidate not in used_stems:
                used_stems.add(candidate)
                return candidate
            counter += 1

    def prepare_minimax_audio_only_videos(
        dataset_name: str,
        audio_files: list[Path],
        synthetic_dir: Path,
        caption_text: str,
        create_missing_captions: bool,
    ) -> tuple[Path, int]:
        def _source_key(path: Path) -> str:
            return str(path.resolve())

        def _path_signature(path: Path | None) -> dict[str, int] | None:
            if path is None or not path.exists() or not path.is_file():
                return None
            try:
                stat_result = path.stat()
            except OSError:
                return None
            return {
                "size": int(stat_result.st_size),
                "mtime_ns": int(stat_result.st_mtime_ns),
            }

        def _manifest_path() -> Path:
            return synthetic_dir / ".synthetic_audio_videos.json"

        def _load_manifest() -> dict[str, dict[str, object]]:
            manifest_path = _manifest_path()
            if not manifest_path.exists() or not manifest_path.is_file():
                return {}
            try:
                payload = json.loads(manifest_path.read_text(encoding="utf-8"))
            except Exception:
                return {}
            if not isinstance(payload, dict):
                return {}
            entries = payload.get("entries", {})
            return entries if isinstance(entries, dict) else {}

        def _save_manifest(entries: dict[str, dict[str, object]]) -> None:
            payload = {
                "dataset_name": dataset_name,
                "entries": entries,
            }
            _manifest_path().write_text(json.dumps(payload, indent=2, sort_keys=True) + "\n", encoding="utf-8")

        ffmpeg_executable = resolve_ffmpeg_executable()
        synthetic_dir.mkdir(parents=True, exist_ok=True)
        created_caption_count = 0
        used_stems: set[str] = set()
        existing_entries = _load_manifest()
        current_audio_paths = [path.resolve() for path in audio_files]
        current_audio_keys = {_source_key(path) for path in current_audio_paths}
        desired_entries: dict[str, dict[str, object]] = {}
        removed_outputs = 0
        generated_videos = 0
        refreshed_videos = 0
        reused_videos = 0
        synced_captions = 0

        for source_key, entry in existing_entries.items():
            if source_key not in current_audio_keys:
                output_stem = str(entry.get("output_stem", "") or "").strip()
                if not output_stem:
                    continue
                for stale_path in (synthetic_dir / f"{output_stem}.mp4", synthetic_dir / f"{output_stem}.txt"):
                    if stale_path.exists() and stale_path.is_file():
                        try:
                            stale_path.unlink()
                            removed_outputs += 1
                        except OSError:
                            pass

        for audio_path in current_audio_paths:
            caption_path = audio_path.with_suffix(".txt")
            if create_missing_captions and not caption_path.exists():
                caption_path.write_text(caption_text, encoding="utf-8")
                created_caption_count += 1

            source_key = _source_key(audio_path)
            prior_entry = existing_entries.get(source_key, {})
            output_stem = str(prior_entry.get("output_stem", "") or "").strip()
            if output_stem:
                used_stems.add(output_stem)
            else:
                output_stem = unique_media_stem(audio_path.stem, used_stems, audio_path.suffix.lstrip("."))

            output_video_path = synthetic_dir / f"{output_stem}.mp4"
            output_caption_path = synthetic_dir / f"{output_stem}.txt"
            audio_signature = _path_signature(audio_path)
            caption_signature = _path_signature(caption_path)
            needs_video_refresh = (
                not output_video_path.exists()
                or prior_entry.get("audio_signature") != audio_signature
                or prior_entry.get("caption_signature") != caption_signature
            )

            if needs_video_refresh:
                was_existing_video = output_video_path.exists()
                ffmpeg_cmd = [
                    ffmpeg_executable,
                    "-y",
                    "-hide_banner",
                    "-loglevel",
                    "error",
                    "-f",
                    "lavfi",
                    "-i",
                    "color=c=black:s=512x512:r=24",
                    "-i",
                    str(audio_path),
                    "-shortest",
                    "-c:v",
                    "libx264",
                    "-pix_fmt",
                    "yuv420p",
                    "-c:a",
                    "aac",
                    "-movflags",
                    "+faststart",
                    str(output_video_path),
                ]
                completed = subprocess.run(ffmpeg_cmd, capture_output=True, text=True, check=False)
                if completed.returncode != 0:
                    stderr_text = (completed.stderr or completed.stdout or "").strip()
                    raise RuntimeError(
                        f"Failed to convert audio-only dataset '{dataset_name}' clip '{audio_path.name}' into a synthetic video: "
                        f"{stderr_text or 'ffmpeg failed'}"
                    )
                if was_existing_video:
                    refreshed_videos += 1
                else:
                    generated_videos += 1
            else:
                reused_videos += 1

            if caption_path.exists():
                if (
                    needs_video_refresh
                    or not output_caption_path.exists()
                    or prior_entry.get("caption_signature") != caption_signature
                ):
                    shutil.copyfile(caption_path, output_caption_path)
                    synced_captions += 1
            elif output_caption_path.exists():
                try:
                    output_caption_path.unlink()
                    removed_outputs += 1
                except OSError:
                    pass

            desired_entries[source_key] = {
                "output_stem": output_stem,
                "audio_signature": audio_signature,
                "caption_signature": caption_signature,
            }

        desired_stems = {
            str(entry.get("output_stem", "") or "").strip()
            for entry in desired_entries.values()
            if str(entry.get("output_stem", "") or "").strip()
        }
        for candidate in synthetic_dir.iterdir():
            if not candidate.is_file():
                continue
            if candidate.name == ".synthetic_audio_videos.json":
                continue
            if candidate.suffix.lower() not in {".mp4", ".txt"}:
                continue
            if candidate.stem in desired_stems:
                continue
            try:
                candidate.unlink()
                removed_outputs += 1
            except OSError:
                pass

        _save_manifest(desired_entries)
        log(
            "[MiniMax] Synthetic audio-video sync for "
            f"'{dataset_name}': generated={generated_videos}, refreshed={refreshed_videos}, "
            f"reused={reused_videos}, captions_synced={synced_captions}, removed={removed_outputs}"
        )

        return synthetic_dir, created_caption_count

    def ensure_training_job_structure(
        training_name: str,
        default_caption_keyword: str,
        datasets: list[dict] | None = None,
        dataset_name: str = "",
        resolution: int = DEFAULT_RESOLUTION,
        batch_size: int = 1,
        model_name: str = "",
        create_missing_captions: bool = True,
    ) -> tuple[Path, Path, int]:
        # Normalise: support legacy single-dataset callers via dataset_name=
        if not datasets:
            if dataset_name:
                datasets = [{"name": dataset_name, "num_repeats": 1}]
            else:
                raise RuntimeError("No datasets specified for training job structure.")

        job_dir = training_job_dir_path(training_name)
        output_dir = job_dir / "output"
        output_dir.mkdir(parents=True, exist_ok=True)

        created_captions = 0
        caption_text = default_caption_keyword.strip()

        model_name_key = (model_name or "").strip().lower()
        if model_name_key == "ltx-2.3":
            resolution_int = int(resolution)
            if resolution_int <= 64:
                toml_width, toml_height = 64, 64
            elif resolution_int == 1280:
                toml_width, toml_height = 1280, 720
            else:
                toml_width, toml_height = 1920, 1080
        else:
            toml_width, toml_height = int(resolution), int(resolution)

        toml_lines: list[str] = [
            "[general]",
            f"resolution = [{toml_width}, {toml_height}]",
            'caption_extension = ".txt"',
            f"batch_size = {1 if model_name_key == 'minimax-h3' else batch_size}",
            "enable_bucket = true",
            "bucket_no_upscale = false",
            "",
        ]

        is_ltx_audio_mode = model_name_key == "ltx-2.3" and int(resolution) <= 64

        for ds_idx, ds in enumerate(datasets):
            ds_name = ds["name"]
            num_repeats = int(ds.get("num_repeats", 1))
            dataset_entry_kind = "image"

            if is_ltx_audio_mode:
                audio_files = dataset_audio_files(datasets_root_dir(), ds_name)
                if not audio_files:
                    raise RuntimeError(f"Dataset audio clips not found for: {ds_name}")
                media_dir = audio_files[0].parent

                if create_missing_captions:
                    for audio_path in audio_files:
                        caption_path = audio_path.with_suffix(".txt")
                        if caption_path.exists():
                            continue
                        caption_path.write_text(caption_text, encoding="utf-8")
                        created_captions += 1
            elif model_name_key == "minimax-h3":
                video_files = dataset_video_files(datasets_root_dir(), ds_name)
                image_files = dataset_image_files(datasets_root_dir(), ds_name)
                audio_files = dataset_audio_files(datasets_root_dir(), ds_name)

                if video_files:
                    media_dir = video_files[0].parent
                    dataset_entry_kind = "video"

                    if create_missing_captions:
                        for video_path in video_files:
                            caption_path = video_path.with_suffix(".txt")
                            if caption_path.exists():
                                continue
                            caption_path.write_text(caption_text, encoding="utf-8")
                            created_captions += 1
                elif audio_files and not image_files:
                    synthetic_dir = job_dir / ("video_dataset" if ds_idx == 0 else f"video_dataset_{ds_name}")
                    media_dir, created_caption_count = prepare_minimax_audio_only_videos(
                        ds_name,
                        audio_files,
                        synthetic_dir,
                        caption_text,
                        create_missing_captions,
                    )
                    created_captions += created_caption_count
                    dataset_entry_kind = "video"
                else:
                    if not image_files:
                        raise RuntimeError(
                            f"Dataset media not found for: {ds_name}. MiniMax expects video clips, audio clips, or images."
                        )
                    media_dir = image_files[0].parent

                    if create_missing_captions:
                        for image_path in image_files:
                            caption_path = image_path.with_suffix(".txt")
                            if caption_path.exists():
                                continue
                            caption_path.write_text(caption_text, encoding="utf-8")
                            created_captions += 1
            else:
                image_files = dataset_image_files(datasets_root_dir(), ds_name)
                if not image_files:
                    raise RuntimeError(f"Dataset images not found for: {ds_name}")
                media_dir = image_files[0].parent

                if create_missing_captions:
                    for image_path in image_files:
                        caption_path = image_path.with_suffix(".txt")
                        if caption_path.exists():
                            continue
                        caption_path.write_text(caption_text, encoding="utf-8")
                        created_captions += 1

            # First dataset uses "cache" for backward compatibility; additional use "cache_{name}"
            cache_dir = job_dir / "cache" if ds_idx == 0 else job_dir / f"cache_{ds_name}"
            cache_dir.mkdir(parents=True, exist_ok=True)

            if is_ltx_audio_mode:
                toml_lines += [
                    "[[datasets]]",
                    f'audio_directory = "{media_dir.resolve().as_posix()}"',
                    f'cache_directory = "{cache_dir.resolve().as_posix()}"',
                    f"num_repeats = {num_repeats}",
                    'audio_bucket_strategy = "truncate"',
                    "audio_bucket_interval = 15.0",
                    "",
                ]
            elif dataset_entry_kind == "video":
                toml_lines += [
                    "[[datasets]]",
                    f'video_directory = "{media_dir.resolve().as_posix()}"',
                    f'cache_directory = "{cache_dir.resolve().as_posix()}"',
                    f"num_repeats = {num_repeats}",
                    "target_frames = [124]",
                    'frame_extraction = "head"',
                    "",
                ]
            else:
                toml_lines += [
                    "[[datasets]]",
                    f'image_directory = "{media_dir.resolve().as_posix()}"',
                    f'cache_directory = "{cache_dir.resolve().as_posix()}"',
                    f"num_repeats = {num_repeats}",
                    "",
                ]

        dataset_toml_path = job_dir / "dataset.toml"
        dataset_toml_path.write_text("\n".join(toml_lines), encoding="utf-8")

        return job_dir, output_dir, created_captions

    def _set_settings_reset_requested(value: bool) -> None:
        nonlocal settings_reset_requested
        settings_reset_requested = bool(value)

    def log(message: str) -> None:
        print(message, flush=True)

    def open_settings_dialog(required: bool) -> RuntimeConfig | None:
        from .ui.windows import settings_window
        dependencies = {
            "DEFAULT_SAVE_EVERY_N_STEPS": DEFAULT_SAVE_EVERY_N_STEPS,
            "DOWNLOAD_COMPONENT_FRIENDLY_NAMES": DOWNLOAD_COMPONENT_FRIENDLY_NAMES,
            "DOWNLOAD_LOCATIONS": DOWNLOAD_LOCATIONS,
            "DOWNLOAD_LOCATION_MODELS_FOLDER": DOWNLOAD_LOCATION_MODELS_FOLDER,
            "DOWNLOAD_MODELS": DOWNLOAD_MODELS,
            "DOWNLOAD_MODEL_DISPLAY_NAMES": DOWNLOAD_MODEL_DISPLAY_NAMES,
            "DOWNLOAD_MODEL_FAMILIES": DOWNLOAD_MODEL_FAMILIES,
            "JOB_PRESET_FILE_SUFFIX": JOB_PRESET_FILE_SUFFIX,
            "Path": Path,
            "app_settings": app_settings,
            "backend_is_valid": backend_is_valid,
            "backend_repo_rows": backend_repo_rows,
            "bg_panel": bg_panel,
            "center_window": center_window,
            "clone_backend_repo": clone_backend_repo,
            "configured_backend_dirs": configured_backend_dirs,
            "configured_trainers_root": configured_trainers_root,
            "default_trainers_root": default_trainers_root,
            "default_models_dir": default_models_dir,
            "download_cli_script_path": Path(__file__).resolve().parent / "download_cli.py",
            "download_workspace_root": download_workspace_root,
            "fg_muted": fg_muted,
            "filedialog": filedialog,
            "find_component": find_component,
            "get_positive_int_setting": get_positive_int_setting,
            "json": json,
            "log": log,
            "messagebox": messagebox,
            "re": re,
            "resolve_musubi_python": resolve_musubi_python,
            "root": root,
            "runtime_config_from_settings": runtime_config_from_settings,
            "set_dark_title_bar": set_dark_title_bar,
            "set_settings_reset_requested": _set_settings_reset_requested,
            "settings_state": settings_state,
            "shutil": shutil,
            "subprocess": subprocess,
            "threading": threading,
            "tk": tk,
            "ttk": ttk,
            "update_backend_repo": update_backend_repo,
        }
        return settings_window.SettingsWindow(**dependencies).open(required)


    if is_first_launch_unconfigured():
        messagebox.showinfo(
            "First launch setup",
            "No model or Kohya-ss tools were found yet.\n\n"
            "Open Settings and set up tools to use:\n"
            "Musubi Main/Musubi LTX/SD-Scripts\n"
            "Also set or download models you want to use.",
            parent=root,
        )
        runtime_config = open_settings_dialog(required=False)
    elif runtime_config is None:
        runtime_config = open_settings_dialog(required=False)

    maybe_autostart_tensorboard()

    root.columnconfigure(0, weight=1)
    root.rowconfigure(0, weight=0)
    root.rowconfigure(1, weight=0)
    root.rowconfigure(2, weight=1, minsize=360)
    root.rowconfigure(3, weight=0, minsize=158)

    header = ttk.Frame(root, padding=8)
    header.grid(row=0, column=0, sticky="ew")
    header.columnconfigure(0, weight=1)
    ttk.Label(header, text="Datasets:").grid(row=0, column=0, sticky="w")

    controls = ttk.Frame(root, padding=(8, 0, 8, 4))
    controls.grid(row=1, column=0, sticky="ew")
    controls.columnconfigure(4, weight=1)

    def apply_settings_from_dialog(required: bool = False) -> bool:
        nonlocal runtime_config, dataset_order
        updated = open_settings_dialog(required=required)
        if updated is None:
            return False

        runtime_config = updated
        dataset_order = load_dataset_order(settings_state)
        rebuild_folder_list(force=True)
        load_job_queue_from_disk()
        refresh_job_queue_list()
        update_start_button_state()
        maybe_autostart_tensorboard()
        return True

    def create_dataset() -> None:
        def is_valid_dataset_name(name: str) -> bool:
            return DATASET_NAME_PATTERN.fullmatch(name) is not None

        dataset_name = simpledialog.askstring("Create Dataset", "Enter dataset name:", parent=root)
        if dataset_name is None:
            return

        dataset_name = dataset_name.strip()
        if not dataset_name:
            messagebox.showerror("Invalid name", "Dataset name cannot be empty.", parent=root)
            return

        if not is_valid_dataset_name(dataset_name):
            messagebox.showerror(
                "Invalid name",
                "Use only letters, numbers, '_' or '-'.",
                parent=root,
            )
            return

        datasets_root = ensure_datasets_root_dir()
        dataset_dir = datasets_root / dataset_name
        if dataset_dir.exists():
            messagebox.showerror("Name unavailable", f"Dataset '{dataset_name}' already exists.", parent=root)
            return

        images_dir = dataset_dir

        try:
            images_dir.mkdir(parents=True, exist_ok=False)
        except OSError as exc:
            messagebox.showerror("Create failed", f"Could not create dataset structure:\n{exc}", parent=root)
            return

        selected_files = filedialog.askopenfilenames(
            parent=root,
            title="Select media files and optional captions",
            filetypes=[
                ("Media and captions", "*.png *.jpg *.jpeg *.wav *.flac *.mp3 *.m4a *.ogg *.opus *.aac *.wma *.txt"),
                ("Images", "*.png *.jpg *.jpeg"),
                ("Audio", "*.wav *.flac *.mp3 *.m4a *.ogg *.opus *.aac *.wma"),
                ("Text files", "*.txt"),
                ("All files", "*.*"),
            ],
        )

        copied_count = 0
        for raw_path in selected_files:
            source = Path(raw_path)
            if not source.exists() or not source.is_file():
                continue

            suffix = source.suffix.lower()
            if suffix not in VALID_IMAGE_EXTENSIONS and suffix not in VALID_AUDIO_EXTENSIONS and suffix != ".txt":
                continue

            destination = images_dir / source.name
            if destination.exists():
                stem = source.stem
                candidate_index = 1
                while destination.exists():
                    destination = images_dir / f"{stem}_{candidate_index}{source.suffix}"
                    candidate_index += 1

            try:
                shutil.copy2(source, destination)
                copied_count += 1
            except OSError:
                continue

        rebuild_folder_list(force=True)
        if copied_count:
            messagebox.showinfo(
                "Dataset created",
                f"Created dataset '{dataset_name}' and imported {copied_count} file(s).",
                parent=root,
            )
        else:
            messagebox.showinfo(
                "Dataset created",
                f"Created dataset '{dataset_name}' with an empty dataset folder.",
                parent=root,
            )

    def _open_path_in_file_manager(path: Path, description: str, *, title: str = "Open failed") -> None:
        try:
            if sys.platform == "win32":
                os.startfile(str(path))
            elif sys.platform == "darwin":
                subprocess.Popen(["open", str(path)])
            else:
                if shutil.which("dolphin"):
                    log(f"[Open] dolphin {path}")
                    subprocess.Popen(["dolphin", str(path)])
                    return
                if shutil.which("xdg-open"):
                    log(f"[Open] xdg-open {path}")
                    subprocess.Popen(["xdg-open", str(path)])
                    return
                raise OSError("No supported Linux opener found (tried dolphin and xdg-open).")
        except OSError as exc:
            log(f"[Open] failed to open {path}: {exc}")
            messagebox.showerror(title, f"Could not open {description}:\n{exc}", parent=root)

    def open_dataset_in_file_manager(dataset_name: str) -> None:
        dataset_dir = dataset_dir_path(dataset_name)
        log(f"[Open Dataset] dataset_name={dataset_name}, path={dataset_dir}")
        if not dataset_dir.exists() or not dataset_dir.is_dir():
            messagebox.showerror("Open failed", f"Dataset folder not found:\n{dataset_dir}", parent=root)
            return
        _open_path_in_file_manager(dataset_dir, "folder")

    def open_metrics_viewer_dialog() -> None:
        nonlocal tensorboard_launch_in_progress

        if tensorboard_launch_in_progress:
            log("[Metrics Viewer] Launch already in progress. Please wait...")
            return

        tensorboard_launch_in_progress = True
        if metrics_viewer_button is not None:
            try:
                metrics_viewer_button.configure(state="disabled")
            except tk.TclError:
                pass

        log("[Metrics Viewer] Launching TensorBoard")

        try:
            if runtime_config is None:
                messagebox.showerror(
                    "Metrics Viewer",
                    "Runtime configuration is not available. Open Settings and verify Musubi paths.",
                    parent=root,
                )
                return
            if resolve_tensorboard_python() is None:
                messagebox.showerror(
                    "Metrics Viewer",
                    "TensorBoard is not installed in Musubi-Tuner Python.\n\n"
                    "Install it in Musubi Python:\n"
                    "pip install tensorboard",
                    parent=root,
                )
                return

            if is_tensorboard_running():
                log("[Metrics Viewer] TensorBoard is already running. Opening browser...")
            else:
                log("[Metrics Viewer] Starting TensorBoard... please wait a few seconds.")

            if not launch_tensorboard_background():
                log("[Metrics Viewer] Failed to start TensorBoard.")
                messagebox.showerror(
                    "Metrics Viewer",
                    "Could not start TensorBoard. Check the app log for details.",
                    parent=root,
                )
                return

            if is_tensorboard_running():
                log(f"[Metrics Viewer] TensorBoard is ready at {tensorboard_url}")
            else:
                log("[Metrics Viewer] TensorBoard is still starting. Opening browser now; refresh in a few seconds if needed.")

            opened = webbrowser.open(tensorboard_url, new=2)
            if opened:
                log("[Metrics Viewer] Opened TensorBoard in your default browser.")
                return

            try:
                if sys.platform == "win32":
                    os.startfile(tensorboard_url)
                elif sys.platform == "darwin":
                    subprocess.Popen(["open", tensorboard_url])
                else:
                    subprocess.Popen(["xdg-open", tensorboard_url])
                log("[Metrics Viewer] Opened TensorBoard using OS browser launcher.")
                return
            except OSError:
                log("[Metrics Viewer] Browser auto-open failed. Open the URL manually.")
                messagebox.showerror(
                    "Metrics Viewer",
                    f"TensorBoard is running, but the browser could not be opened automatically.\n\nOpen manually:\n{tensorboard_url}",
                    parent=root,
                )
        finally:
            tensorboard_launch_in_progress = False
            if metrics_viewer_button is not None:
                try:
                    metrics_viewer_button.configure(state="normal")
                except tk.TclError:
                    pass

    def add_images_to_dataset(dataset_name: str) -> None:
        dataset_dir = dataset_dir_path(dataset_name)
        images_dir = dataset_dir
        allowed_import_suffixes = VALID_IMAGE_EXTENSIONS | VALID_AUDIO_EXTENSIONS | {".txt"}
        if not images_dir.exists():
            try:
                images_dir.mkdir(parents=True, exist_ok=True)
            except OSError as exc:
                messagebox.showerror("Add images failed", f"Could not create dataset folder:\n{exc}", parent=root)
                return

        selected_files = filedialog.askopenfilenames(
            parent=root,
            title=f"Add media/captions to {dataset_name}",
            filetypes=[
                ("Media and captions", "*.png *.jpg *.jpeg *.wav *.flac *.mp3 *.m4a *.ogg *.opus *.aac *.wma *.txt"),
                ("Images", "*.png *.jpg *.jpeg"),
                ("Audio", "*.wav *.flac *.mp3 *.m4a *.ogg *.opus *.aac *.wma"),
                ("Text files", "*.txt"),
                ("All files", "*.*"),
            ],
        )
        if not selected_files:
            return

        collisions = 0
        for raw_path in selected_files:
            source = Path(raw_path)
            if source.is_file() and source.suffix.lower() in allowed_import_suffixes:
                if (images_dir / source.name).exists():
                    collisions += 1

        overwrite_existing = False
        if collisions:
            choice = messagebox.askyesnocancel(
                "File name conflicts",
                (
                    f"{collisions} selected file(s) already exist in this dataset.\n\n"
                    "Yes = Replace all existing files\n"
                    "No = Skip existing files\n"
                    "Cancel = Abort"
                ),
                parent=root,
            )
            if choice is None:
                return
            overwrite_existing = bool(choice)

        skipped_errors = 0

        for raw_path in selected_files:
            source = Path(raw_path)
            if not source.exists() or not source.is_file() or source.suffix.lower() not in allowed_import_suffixes:
                continue

            destination = images_dir / source.name
            if destination.exists() and not overwrite_existing:
                continue

            try:
                shutil.copy2(source, destination)
            except OSError:
                skipped_errors += 1

        rebuild_folder_list(force=True)
        if skipped_errors:
            messagebox.showwarning(
                "Add files warning",
                f"Finished with {skipped_errors} copy error(s).",
                parent=root,
            )

    def open_edit_dataset_dialog(dataset_name: str) -> None:
        from .ui.windows import dataset_editor_window

        dependencies = {
            "DOWNLOAD_LOCATION_HUGGINGFACE": DOWNLOAD_LOCATION_HUGGINGFACE,
            "DOWNLOAD_LOCATION_MODELS_FOLDER": DOWNLOAD_LOCATION_MODELS_FOLDER,
            "Image": Image,
            "ImageDraw": ImageDraw,
            "ImageTk": ImageTk,
            "Path": Path,
            "app_settings": app_settings,
            "bg_panel": bg_panel,
            "center_window": center_window,
            "dataset_dir_path": dataset_dir_path,
            "dataset_image_files": dataset_image_files,
            "datasets_root_dir": datasets_root_dir,
            "download_workspace_root": download_workspace_root,
            "fg_text": fg_text,
            "log": log,
            "messagebox": messagebox,
            "root": root,
            "set_dark_title_bar": set_dark_title_bar,
            "settings_state": settings_state,
            "tk": tk,
            "ttk": ttk,
        }
        return dataset_editor_window.DatasetEditorWindow(**dependencies).open(dataset_name)

    def dataset_output_safetensors(dataset_name: str) -> list[Path]:
        output_dir = runtime_config.training_dir / dataset_name / "output"
        if not output_dir.exists() or not output_dir.is_dir():
            return []
        return sorted([p for p in output_dir.iterdir() if p.is_file() and p.suffix.lower() == ".safetensors"])

    def attach_hover_tooltip(widget: tk.Widget, text_provider: Callable[[], str] | str) -> None:
        tooltip_window: tk.Toplevel | None = None

        def tooltip_text() -> str:
            if callable(text_provider):
                return text_provider().strip()
            return str(text_provider).strip()

        def show_tooltip(_event: tk.Event | None = None) -> None:
            nonlocal tooltip_window
            text = tooltip_text()
            if not text:
                return
            hide_tooltip()
            tooltip_window = tk.Toplevel(widget)
            tooltip_window.wm_overrideredirect(True)
            tooltip_window.configure(bg="#1f1f1f")
            label = tk.Label(
                tooltip_window,
                text=text,
                justify="left",
                bg="#1f1f1f",
                fg=fg_text,
                relief="solid",
                bd=1,
                padx=8,
                pady=6,
            )
            label.pack()
            x = widget.winfo_rootx() + 8
            y = widget.winfo_rooty() + widget.winfo_height() + 6
            tooltip_window.wm_geometry(f"+{x}+{y}")

        def hide_tooltip(_event: tk.Event | None = None) -> None:
            nonlocal tooltip_window
            if tooltip_window is not None and tooltip_window.winfo_exists():
                tooltip_window.destroy()
            tooltip_window = None

        widget.bind("<Enter>", show_tooltip, add="+")
        widget.bind("<Leave>", hide_tooltip, add="+")
        widget.bind("<ButtonPress>", hide_tooltip, add="+")
        widget.bind("<FocusOut>", hide_tooltip, add="+")

    def _lora_merge_window():
        from .ui.windows import lora_merge_window

        dependencies = {
            "DND_FILES": DND_FILES,
            "Path": Path,
            "app_settings": app_settings,
            "attach_hover_tooltip": attach_hover_tooltip,
            "bg_panel": bg_panel,
            "border_dark": border_dark,
            "center_window": center_window,
            "checkpoint_cache": checkpoint_cache,
            "fg_text": fg_text,
            "fg_muted": fg_muted,
            "filedialog": filedialog,
            "log": log,
            "merge_mode_tooltip_text": merge_mode_tooltip_text,
            "merge_preset_file_token": merge_preset_file_token,
            "merge_preset_tooltip_text": merge_preset_tooltip_text,
            "messagebox": messagebox,
            "next_merged_output_path": next_merged_output_path,
            "os": os,
            "post_hoc_ema_mode_args_for_preset": post_hoc_ema_mode_args_for_preset,
            "rebuild_folder_list": rebuild_folder_list,
            "root": root,
            "runtime_config": runtime_config,
            "set_dark_title_bar": set_dark_title_bar,
            "settings_state": settings_state,
            "shutil": shutil,
            "subprocess": subprocess,
            "tk": tk,
            "tkdnd_available": tkdnd_available,
            "ttk": ttk,
        }
        return lora_merge_window.LoraMergeWindow(**dependencies)

    def ask_lora_merge_options(
        dataset_name: str,
        available_loras: list[Path],
    ) -> tuple[list[str], list[tuple[str, str, list[str], str]], bool] | None:
        return _lora_merge_window().ask_lora_merge_options(dataset_name, available_loras)

    def lora_post_hoc_ema_merge(dataset_name: str) -> None:
        _lora_merge_window().lora_post_hoc_ema_merge(dataset_name)

    def lora_post_hoc_ema_merge_for_output(target_name: str, output_dir: Path, merge_output_dir: Path | None = None) -> None:
        _lora_merge_window().lora_post_hoc_ema_merge_for_output(target_name, output_dir, merge_output_dir)

    def open_lora_merge_tool_dialog() -> None:
        _lora_merge_window().open_lora_merge_tool_dialog()

    def archive_root_dir() -> Path:
        return datasets_root_dir().parent / "Archives"

    def archive_dataset(dataset_name: str) -> None:
        src = dataset_dir_path(dataset_name)
        if not src.exists() or not src.is_dir():
            messagebox.showerror("Archive failed", f"Dataset folder not found:\n{src}", parent=root)
            return
        dest_parent = archive_root_dir() / "Datasets"
        dest = dest_parent / dataset_name
        if not messagebox.askyesno(
            "Archive dataset",
            f"Move dataset '{dataset_name}' to Archives/Datasets?\n\nThe folder will be moved out of the Datasets directory.",
            parent=root,
        ):
            return
        try:
            dest_parent.mkdir(parents=True, exist_ok=True)
            if dest.exists():
                # Merge: copy every file from src into dest, overwriting same-named files.
                # Files only in dest are kept untouched.
                for src_file in src.iterdir():
                    if src_file.is_file():
                        dst_file = dest / src_file.name
                        shutil.copy2(str(src_file), str(dst_file))
                shutil.rmtree(src)
            else:
                shutil.move(str(src), str(dest))
        except OSError as exc:
            messagebox.showerror("Archive failed", f"Could not archive dataset folder:\n{exc}", parent=root)
            return
        rebuild_folder_list(force=True)
        log(f"[Archive] Dataset '{dataset_name}' archived to: {dest}")

    def archive_selected_datasets() -> None:
        names = selected_dataset_names()
        if not names:
            messagebox.showinfo(
                "Archive Datasets",
                "No datasets are selected. Check the datasets you want to archive first.",
                parent=root,
            )
            return
        label = "\n".join(f"  • {n}" for n in names)
        if not messagebox.askyesno(
            "Archive Datasets",
            f"Move {len(names)} dataset(s) to Archives/Datasets?\n\n{label}\n\nThe folders will be moved out of the Datasets directory.",
            parent=root,
        ):
            return
        dest_parent = archive_root_dir() / "Datasets"
        errors: list[str] = []
        for name in names:
            src = dataset_dir_path(name)
            if not src.exists() or not src.is_dir():
                errors.append(f"{name}: folder not found")
                continue
            dest = dest_parent / name
            try:
                dest_parent.mkdir(parents=True, exist_ok=True)
                if dest.exists():
                    for src_file in src.iterdir():
                        if src_file.is_file():
                            shutil.copy2(str(src_file), str(dest / src_file.name))
                    shutil.rmtree(src)
                else:
                    shutil.move(str(src), str(dest))
                log(f"[Archive] Dataset '{name}' archived to: {dest}")
            except OSError as exc:
                errors.append(f"{name}: {exc}")
        rebuild_folder_list(force=True)
        if errors:
            messagebox.showerror(
                "Archive Datasets",
                f"Some datasets could not be archived:\n" + "\n".join(errors),
                parent=root,
            )

    def open_restore_datasets_dialog() -> None:
        archive_datasets_dir = archive_root_dir() / "Datasets"
        if not archive_datasets_dir.exists() or not archive_datasets_dir.is_dir():
            messagebox.showinfo("Restore Datasets", "No archived datasets found.", parent=root)
            return

        archived_names = sorted(
            child.name for child in archive_datasets_dir.iterdir() if child.is_dir()
        )
        if not archived_names:
            messagebox.showinfo("Restore Datasets", "No archived datasets found.", parent=root)
            return

        THUMB_PX = 120
        COLS = 4
        selected_vars: dict[str, tk.BooleanVar] = {}
        thumb_refs: list[ImageTk.PhotoImage] = []

        dialog = tk.Toplevel(root)
        dialog.withdraw()
        dialog.title("Restore Archived Datasets")
        dialog.transient(root)
        dialog.grab_set()
        dialog.configure(bg=bg_panel)
        dialog.resizable(True, True)
        set_dark_title_bar(dialog)
        dialog.columnconfigure(0, weight=1)
        dialog.rowconfigure(0, weight=1)
        dialog.rowconfigure(1, weight=0)

        # ── scrollable grid host ──────────────────────────────────────────
        scroll_host = ttk.Frame(dialog)
        scroll_host.grid(row=0, column=0, sticky="nsew", padx=10, pady=(10, 0))
        scroll_host.columnconfigure(0, weight=1)
        scroll_host.rowconfigure(0, weight=1)

        canvas = tk.Canvas(scroll_host, bg=bg_panel, bd=0, highlightthickness=0)
        canvas.grid(row=0, column=0, sticky="nsew")
        vscroll = ttk.Scrollbar(scroll_host, orient="vertical", command=canvas.yview, style="Dark.Vertical.TScrollbar")
        vscroll.grid(row=0, column=1, sticky="ns")
        canvas.configure(yscrollcommand=vscroll.set)

        inner = ttk.Frame(canvas, padding=4)
        inner_id = canvas.create_window((0, 0), window=inner, anchor="nw")

        def _sync_scroll(_event: tk.Event | None = None) -> None:
            canvas.configure(scrollregion=canvas.bbox("all"))

        def _sync_width(event: tk.Event) -> None:
            canvas.itemconfigure(inner_id, width=event.width)

        inner.bind("<Configure>", _sync_scroll)
        canvas.bind("<Configure>", _sync_width)

        def _on_mousewheel(event: tk.Event) -> str:
            canvas.yview_scroll(int(-1 * (event.delta / 120)), "units")
            return "break"

        dialog.bind("<MouseWheel>", _on_mousewheel)

        # ── build thumbnail grid ──────────────────────────────────────────
        for idx_n, name in enumerate(archived_names):
            col = idx_n % COLS
            row = idx_n // COLS

            archive_folder = archive_datasets_dir / name
            images = sorted(
                p for p in archive_folder.iterdir()
                if p.is_file() and p.suffix.lower() in VALID_IMAGE_EXTENSIONS
            ) if archive_folder.is_dir() else []
            audio_clips = sorted(
                p for p in archive_folder.iterdir()
                if p.is_file() and p.suffix.lower() in VALID_AUDIO_EXTENSIONS
            ) if archive_folder.is_dir() else []
            first_img = images[0] if images else None
            has_audio = len(audio_clips) > 0

            # build thumbnail
            try:
                photo = make_thumbnail(first_img, "pending", THUMB_PX, has_audio=has_audio)
            except Exception:
                placeholder = Image.new("RGB", (THUMB_PX, THUMB_PX), (45, 45, 45))
                photo = ImageTk.PhotoImage(placeholder, master=root)
            thumb_refs.append(photo)

            var = tk.BooleanVar(value=False)
            selected_vars[name] = var

            card = tk.Frame(inner, bg=bg_card, bd=1, relief="solid", cursor="hand2")
            card.grid(row=row, column=col, padx=4, pady=4, sticky="n")

            thumb_label = tk.Label(card, image=photo, bg=bg_card, cursor="hand2")
            thumb_label.pack(padx=4, pady=(4, 2))

            name_label = tk.Label(
                card, text=name, fg=fg_text, bg=bg_card,
                font=("Segoe UI", 8), wraplength=THUMB_PX + 8, justify="center", cursor="hand2",
            )
            name_label.pack(padx=4, pady=(0, 2))

            image_count = len(images)
            audio_count = len(audio_clips)
            if audio_count > 0 and image_count == 0:
                count_text = f"{audio_count} audio clip{'s' if audio_count != 1 else ''}"
            elif image_count > 0 and audio_count == 0:
                count_text = f"{image_count} image{'s' if image_count != 1 else ''}"
            elif image_count > 0 and audio_count > 0:
                count_text = f"{image_count} images, {audio_count} audio clips"
            else:
                count_text = "0 items"
            tk.Label(
                card, text=count_text, fg=fg_muted, bg=bg_card,
                font=("Segoe UI", 7),
            ).pack(padx=4, pady=(0, 4))

            def _toggle(n: str = name, c: tk.Frame = card) -> None:
                v = selected_vars[n]
                v.set(not v.get())
                c.configure(bg="#1e3a5a" if v.get() else bg_card)
                for w in c.winfo_children():
                    try:
                        w.configure(bg="#1e3a5a" if v.get() else bg_card)
                    except tk.TclError:
                        pass

            for widget in (card, thumb_label, name_label):
                widget.bind("<Button-1>", lambda _e, n=name, c=card: _toggle(n, c))

        # ── footer ────────────────────────────────────────────────────────
        footer = ttk.Frame(dialog, padding=(10, 8, 10, 10))
        footer.grid(row=1, column=0, sticky="ew")
        footer.columnconfigure(0, weight=1)

        sel_label_var = tk.StringVar(value="0 selected")

        def _update_sel_label(*_: object) -> None:
            count = sum(1 for v in selected_vars.values() if v.get())
            sel_label_var.set(f"{count} selected")

        for v in selected_vars.values():
            v.trace_add("write", _update_sel_label)

        ttk.Label(footer, textvariable=sel_label_var, foreground=fg_muted).grid(row=0, column=0, sticky="w")

        def _apply() -> None:
            to_restore = [n for n, v in selected_vars.items() if v.get()]
            if not to_restore:
                messagebox.showwarning("No selection", "Select at least one dataset to restore.", parent=dialog)
                return

            errors: list[str] = []
            restored: list[str] = []
            for name in to_restore:
                src = archive_datasets_dir / name
                dst = datasets_root_dir() / name
                if dst.exists():
                    errors.append(f"'{name}' — destination already exists, skipped.")
                    continue
                try:
                    datasets_root_dir().mkdir(parents=True, exist_ok=True)
                    shutil.move(str(src), str(dst))
                    restored.append(name)
                except OSError as exc:
                    errors.append(f"'{name}' — {exc}")

            if errors:
                messagebox.showwarning(
                    "Restore completed with errors",
                    "Some datasets could not be restored:\n\n" + "\n".join(errors),
                    parent=dialog,
                )
            dialog.destroy()
            rebuild_folder_list(force=True)
            if restored:
                log(f"[Restore] Restored {len(restored)} dataset(s): {', '.join(restored)}")

        btn_row = ttk.Frame(footer)
        btn_row.grid(row=1, column=0, columnspan=2, sticky="e", pady=(6, 0))
        ttk.Button(btn_row, text="Cancel", command=dialog.destroy).grid(row=0, column=0, padx=(0, 8))
        ttk.Button(btn_row, text="Restore Selected", command=_apply).grid(row=0, column=1)

        dialog.update_idletasks()
        cols_w = COLS * (THUMB_PX + 24) + 44
        win_w = max(cols_w, 420)
        win_h = min(700, max(380, (len(archived_names) // COLS + 1) * (THUMB_PX + 60) + 120))

        # Keep the dialog fully visible on smaller displays before centering.
        screen_w = dialog.winfo_screenwidth()
        screen_h = dialog.winfo_screenheight()
        win_w = min(win_w, max(420, screen_w - 40))
        win_h = min(win_h, max(320, screen_h - 80))

        # Center using the final geometry dimensions (not requested size), then show.
        pos_x = max(0, (screen_w - win_w) // 2)
        pos_y = max(0, (screen_h - win_h) // 2)
        dialog.geometry(f"{win_w}x{win_h}+{pos_x}+{pos_y}")
        dialog.deiconify()
        root.wait_window(dialog)

    def archive_job(index: int | None = None) -> None:
        idx = selected_queue_index() if index is None else index
        if idx is None or idx < 0 or idx >= len(job_queue):
            return
        job = job_queue[idx]
        job_name = job.get("job_name", "unnamed")
        training_name = job.get("training_name", "").strip() or job_name
        training_dir = Path(job.get("training_dir", "")).expanduser()
        if not training_dir.exists() and training_name:
            training_dir = training_job_dir_path(training_name).expanduser()
        dest_parent = archive_root_dir() / "Jobs"
        dest = dest_parent / training_dir.name
        overwrite = False
        if dest.exists():
            overwrite = messagebox.askyesno(
                "Archive job",
                f"An archived job named '{training_dir.name}' already exists.\n\nOverwrite it?",
                parent=root,
            )
            if not overwrite:
                return
        if not messagebox.askyesno(
            "Archive job",
            f"Move job '{job_name}' to Archive/Jobs?\n\nThe job will be removed from the queue and its folder moved to the archive.",
            parent=root,
        ):
            return
        removed = job_queue.pop(idx)
        save_job_order()
        if training_dir.exists() and training_dir.is_dir():
            try:
                dest_parent.mkdir(parents=True, exist_ok=True)
                if overwrite and dest.exists():
                    shutil.rmtree(dest)
                shutil.move(str(training_dir), str(dest))
            except OSError as exc:
                messagebox.showerror("Archive failed", f"Could not move job folder:\n{exc}", parent=root)
        refresh_job_queue_list()
        update_start_button_state()
        log(f"[Archive] Job '{job_name}' archived to: {dest}")

    def archive_selected_jobs() -> None:
        selected_indices = selected_queue_indices()
        if not selected_indices:
            messagebox.showinfo("Archive Jobs", "Select at least one job first.", parent=root)
            return

        selected_names = [job_queue[idx].get("job_name", "unnamed") for idx in selected_indices]
        preview = "\n".join(f"- {name}" for name in selected_names[:12])
        if len(selected_names) > 12:
            preview += f"\n...and {len(selected_names) - 12} more"
        if not messagebox.askyesno(
            "Archive Jobs",
            f"Archive {len(selected_indices)} selected job(s)?\n\n{preview}",
            parent=root,
        ):
            return

        dest_parent = archive_root_dir() / "Jobs"
        archived_names: list[str] = []
        errors: list[str] = []

        for idx in sorted(selected_indices, reverse=True):
            if idx < 0 or idx >= len(job_queue):
                continue
            job = job_queue[idx]
            job_name = job.get("job_name", "unnamed")
            training_name = job.get("training_name", "").strip() or job_name
            training_dir = Path(job.get("training_dir", "")).expanduser()
            if not training_dir.exists() and training_name:
                training_dir = training_job_dir_path(training_name).expanduser()
            dest = dest_parent / training_dir.name

            overwrite = False
            if dest.exists():
                overwrite = messagebox.askyesno(
                    "Archive Jobs",
                    f"Archived job '{training_dir.name}' already exists. Overwrite it?",
                    parent=root,
                )
                if not overwrite:
                    continue

            removed = job_queue.pop(idx)
            archived_names.append(job_name)

            if training_dir.exists() and training_dir.is_dir():
                try:
                    dest_parent.mkdir(parents=True, exist_ok=True)
                    if overwrite and dest.exists():
                        shutil.rmtree(dest)
                    shutil.move(str(training_dir), str(dest))
                except OSError as exc:
                    errors.append(f"{job_name}: {exc}")

        save_job_order()
        refresh_job_queue_list()
        update_start_button_state()

        if archived_names:
            log(f"[Archive] Archived {len(archived_names)} job(s): {', '.join(archived_names)}")
        if errors:
            messagebox.showerror(
                "Archive Jobs",
                "Some jobs were archived from the queue but their folders could not be moved:\n\n" + "\n".join(errors),
                parent=root,
            )

    def open_restore_jobs_dialog() -> None:
        archive_jobs_dir = archive_root_dir() / "Jobs"
        if not archive_jobs_dir.exists() or not archive_jobs_dir.is_dir():
            messagebox.showinfo("Restore Jobs", "No archived jobs found.", parent=root)
            return

        archived_names = sorted(
            [child.name for child in archive_jobs_dir.iterdir() if child.is_dir()],
            key=str.casefold,
        )
        if not archived_names:
            messagebox.showinfo("Restore Jobs", "No archived jobs found.", parent=root)
            return

        dialog = tk.Toplevel(root)
        dialog.title("Restore Archived Jobs")
        dialog.transient(root)
        dialog.grab_set()
        dialog.configure(bg=bg_panel)
        dialog.resizable(False, False)

        outer = ttk.Frame(dialog, padding=10)
        outer.grid(row=0, column=0, sticky="nsew")
        outer.columnconfigure(0, weight=1)
        outer.rowconfigure(1, weight=1)

        ttk.Label(outer, text="Archived Jobs:").grid(row=0, column=0, sticky="w", pady=(0, 6))

        listbox = tk.Listbox(
            outer,
            selectmode="extended",
            height=min(18, max(8, len(archived_names))),
            bg="#0f1724",
            fg=fg_text,
            selectbackground="#1e4a7a",
            selectforeground="#ffffff",
            activestyle="none",
            relief="flat",
            highlightthickness=1,
            highlightbackground="#2a4a72",
            highlightcolor="#2a4a72",
        )
        listbox.grid(row=1, column=0, sticky="nsew")
        for name in archived_names:
            listbox.insert("end", name)

        buttons = ttk.Frame(outer, padding=(0, 8, 0, 0))
        buttons.grid(row=2, column=0, sticky="ew")

        def _select_all() -> None:
            listbox.selection_set(0, "end")

        def _select_none() -> None:
            listbox.selection_clear(0, "end")

        def _restore_selected() -> None:
            selected_positions = listbox.curselection()
            if not selected_positions:
                messagebox.showwarning("Restore Jobs", "Select at least one archived job.", parent=dialog)
                return

            selected_names = [listbox.get(pos) for pos in selected_positions]
            jobs_root = jobs_storage_dir()
            jobs_root.mkdir(parents=True, exist_ok=True)

            restored: list[str] = []
            errors: list[str] = []

            for name in selected_names:
                src = archive_jobs_dir / name
                dest = jobs_root / name
                if not src.exists() or not src.is_dir():
                    errors.append(f"{name}: archived folder missing")
                    continue

                overwrite = False
                if dest.exists():
                    overwrite = messagebox.askyesno(
                        "Restore Jobs",
                        f"Job '{name}' already exists. Overwrite it?",
                        parent=dialog,
                    )
                    if not overwrite:
                        continue

                try:
                    if overwrite and dest.exists():
                        shutil.rmtree(dest)
                    shutil.move(str(src), str(dest))
                    restored.append(name)
                except OSError as exc:
                    errors.append(f"{name}: {exc}")

            if restored:
                load_job_queue_from_disk()
                refresh_job_queue_list()
                update_start_button_state()
                log(f"[Restore] Restored {len(restored)} job(s): {', '.join(restored)}")

            if errors:
                messagebox.showerror(
                    "Restore Jobs",
                    "Some jobs could not be restored:\n\n" + "\n".join(errors),
                    parent=dialog,
                )

            if restored:
                dialog.destroy()

        ttk.Button(buttons, text="Select All", command=_select_all).grid(row=0, column=0, padx=(0, 8))
        ttk.Button(buttons, text="Select None", command=_select_none).grid(row=0, column=1, padx=(0, 8))
        ttk.Button(buttons, text="Restore Selected", style="QueueAction.TButton", command=_restore_selected).grid(row=0, column=2, padx=(0, 8))
        ttk.Button(buttons, text="Cancel", command=dialog.destroy).grid(row=0, column=3)

        center_window(dialog)

    def delete_selected_jobs_with_confirmation() -> None:
        selected_indices = selected_queue_indices()
        if not selected_indices:
            messagebox.showinfo("Delete Jobs", "Select at least one job first.", parent=root)
            return

        selected_names = [job_queue[idx].get("job_name", "unnamed") for idx in selected_indices]
        preview = "\n".join(f"- {name}" for name in selected_names[:12])
        if len(selected_names) > 12:
            preview += f"\n...and {len(selected_names) - 12} more"
        if not messagebox.askyesno(
            "Delete Jobs",
            (
                f"Delete {len(selected_indices)} selected job(s)?\n\n"
                "This removes them from the queue and deletes each job folder if it exists.\n\n"
                f"{preview}"
            ),
            parent=root,
        ):
            return

        deleted_names: list[str] = []
        errors: list[str] = []

        for idx in sorted(selected_indices, reverse=True):
            if idx < 0 or idx >= len(job_queue):
                continue
            job = job_queue[idx]
            job_name = job.get("job_name", "unnamed")
            training_name = job.get("training_name", "").strip() or job_name
            training_dir = Path(job.get("training_dir", "")).expanduser()
            if not training_dir.exists() and training_name:
                training_dir = training_job_dir_path(training_name).expanduser()

            removed = job_queue.pop(idx)
            remove_job_from_disk(removed)

            if training_dir.exists() and training_dir.is_dir():
                try:
                    shutil.rmtree(training_dir)
                except OSError as exc:
                    errors.append(f"{job_name}: {exc}")

            deleted_names.append(job_name)

        save_job_order()
        refresh_job_queue_list()
        update_start_button_state()

        if deleted_names:
            log(f"[Queue] Deleted {len(deleted_names)} job(s): {', '.join(deleted_names)}")
        if errors:
            messagebox.showerror(
                "Delete Jobs",
                "Some job folders could not be deleted:\n\n" + "\n".join(errors),
                parent=root,
            )

    def show_thumbnail_context_menu(event: tk.Event, dataset_name: str) -> str:
        return _show_popup_menu(
            event,
            [
                ("command", {"label": "Edit Dataset", "command": lambda: open_edit_dataset_dialog(dataset_name)}),
                ("command", {"label": "Open Dataset", "command": lambda: open_dataset_in_file_manager(dataset_name)}),
                ("command", {"label": "Add Media", "command": lambda: add_images_to_dataset(dataset_name)}),
                ("separator", {}),
                ("command", {"label": "Archive Dataset", "command": lambda: archive_dataset(dataset_name)}),
            ],
        )

    def _show_popup_menu(event: tk.Event, items: list[tuple[str, dict[str, object]]]) -> str:
        menu = tk.Menu(root, tearoff=0)
        for item_type, payload in items:
            if item_type == "separator":
                menu.add_separator()
            else:
                menu.add_command(**payload)

        def _dismiss_menu(_event: tk.Event | None = None) -> None:
            try:
                menu.unpost()
            except tk.TclError:
                pass
            try:
                root.unbind("<Button-1>", binding_id)
            except tk.TclError:
                pass
            try:
                root.unbind("<Escape>", escape_binding_id)
            except tk.TclError:
                pass
            try:
                menu.destroy()
            except tk.TclError:
                pass

        def _dismiss_if_outside(click_event: tk.Event) -> None:
            try:
                widget = root.winfo_containing(click_event.x_root, click_event.y_root)
            except tk.TclError:
                widget = None
            current = widget
            while current is not None:
                if current == menu:
                    return
                current = getattr(current, "master", None)
            _dismiss_menu()

        binding_id = root.bind("<Button-1>", _dismiss_if_outside, add="+")
        escape_binding_id = root.bind("<Escape>", _dismiss_menu, add="+")
        try:
            menu.tk_popup(event.x_root, event.y_root)
        finally:
            menu.grab_release()
        return "break"

    paned = ttk.PanedWindow(root, orient="vertical")
    paned.grid(row=2, column=0, sticky="nsew", padx=8)
    paned.bind("<Configure>", schedule_main_window_position_save)
    paned.bind("<ButtonRelease-1>", schedule_main_window_position_save)

    top_pane = ttk.Frame(paned)
    top_pane.columnconfigure(0, weight=1)
    top_pane.rowconfigure(0, weight=1)
    top_pane.rowconfigure(1, weight=0)
    paned.add(top_pane, weight=3)

    dataset_table_border = tk.Frame(top_pane, bg="#2a4a72", bd=0, highlightthickness=0)
    dataset_table_border.grid(row=0, column=0, sticky="nsew")
    dataset_table_border.columnconfigure(0, weight=1)
    dataset_table_border.rowconfigure(0, weight=1)

    list_container = ttk.Frame(dataset_table_border, padding=2)
    list_container.grid(row=0, column=0, sticky="nsew", padx=1, pady=1)
    list_container.columnconfigure(0, weight=1)
    list_container.columnconfigure(1, weight=0, minsize=12)
    list_container.rowconfigure(0, weight=1)

    canvas = tk.Canvas(list_container, highlightthickness=0, bg=bg_panel)
    scrollbar = ttk.Scrollbar(list_container, orient="vertical", command=canvas.yview, style="Dataset.Vertical.TScrollbar")
    inner = ttk.Frame(canvas, style="TFrame")

    def update_scrollbar_visibility() -> None:
        bbox = canvas.bbox("all")
        content_height = 0 if bbox is None else max(0, bbox[3] - bbox[1])
        viewport_height = max(0, canvas.winfo_height())
        should_show = content_height > (viewport_height + 1)
        if should_show:
            scrollbar.grid(row=0, column=1, sticky="ns")
        else:
            scrollbar.grid_remove()

    def on_inner_configure(_event: tk.Event) -> None:
        canvas.configure(scrollregion=canvas.bbox("all"))
        update_scrollbar_visibility()

    inner.bind("<Configure>", on_inner_configure)
    canvas.create_window((0, 0), window=inner, anchor="nw")
    canvas.configure(yscrollcommand=scrollbar.set)

    canvas.grid(row=0, column=0, sticky="nsew")
    scrollbar.grid(row=0, column=1, sticky="ns")

    dataset_actions_bar = ttk.Frame(top_pane, padding=(0, 8, 0, 10))
    dataset_actions_bar.grid(row=1, column=0, sticky="ew")
    dataset_actions_bar.columnconfigure(0, weight=1)

    bottom_pane = ttk.Frame(paned)
    bottom_pane.columnconfigure(0, weight=1)
    bottom_pane.rowconfigure(0, weight=1)
    paned.add(bottom_pane, weight=2)

    queue_container = ttk.Frame(bottom_pane, padding=(8, 0, 8, 8))
    queue_container.grid(row=0, column=0, sticky="nsew", pady=(0, 0))
    queue_container.columnconfigure(0, weight=1)
    queue_container.rowconfigure(1, weight=1)

    queue_header = ttk.Frame(queue_container)
    queue_header.grid(row=0, column=0, sticky="ew", pady=(0, 2))
    queue_header.columnconfigure(0, weight=1)
    ttk.Label(queue_header, text="Queue:", style="TLabel").grid(row=0, column=0, sticky="w")

    queue_actions_bar = ttk.Frame(queue_header, padding=(0, 2, 0, 4))
    queue_actions_bar.grid(row=1, column=0, columnspan=2, sticky="ew")
    queue_actions_bar.columnconfigure(6, weight=1)

    queue_table_border = tk.Frame(queue_container, bg="#2a4a72", bd=0, highlightthickness=0)
    queue_table_border.grid(row=1, column=0, columnspan=2, sticky="nsew")
    queue_table_border.columnconfigure(0, weight=1)
    queue_table_border.rowconfigure(0, weight=1)

    queue_list = ttk.Treeview(
        queue_table_border,
        columns=("run", "thumb", "name", "source", "status", "actions"),
        show="tree headings",
        selectmode="extended",
        height=6,
        takefocus=False,
        style="Queue.Treeview",
    )
    queue_list.heading("#0", text="", anchor="center")
    queue_list.heading("run", text="", anchor="center")
    queue_list.heading("thumb", text="", anchor="center")
    queue_list.heading("name", text="   LoRA Name", anchor="w")
    queue_list.heading("source", text="   Source Dataset", anchor="w")
    queue_list.heading("status", text="Status", anchor="center")
    queue_list.heading("actions", text="", anchor="center")
    queue_list.column("#0", width=28, minwidth=26, stretch=False, anchor="center")
    queue_list.column("run", width=40, minwidth=38, stretch=False, anchor="center")
    queue_list.column("thumb", width=76, minwidth=68, stretch=False, anchor="center")
    queue_list.column("name", width=156, minwidth=120, stretch=True, anchor="w")
    queue_list.column("source", width=118, minwidth=90, stretch=True, anchor="w")
    queue_list.column("status", width=96, minwidth=82, stretch=False, anchor="center")
    queue_list.column("actions", width=36, minwidth=32, stretch=False, anchor="center")
    queue_list.grid(row=0, column=0, sticky="nsew", padx=1, pady=1)
    queue_list.tag_configure("row_even", background="#1c2534")
    queue_list.tag_configure("row_odd", background="#17202e")
    queue_list.tag_configure("row_running", background="#163326", foreground="#a7f3cc")
    queue_list.tag_configure("row_even_disabled", background="#191e28", foreground="#5a6474")
    queue_list.tag_configure("row_odd_disabled", background="#141923", foreground="#5a6474")
    queue_list.tag_configure("status_done", foreground="#4ade80")
    queue_list.tag_configure("status_failed", foreground="#f87171")
    queue_list.tag_configure("status_running", foreground="#a7f3cc")
    queue_list.tag_configure("status_resume", foreground="#fbbf24")
    queue_list.tag_configure("status_paused", foreground="#fb923c")

    queue_scroll = ttk.Scrollbar(
        queue_table_border,
        orient="vertical",
        command=queue_list.yview,
        style="Dark.Vertical.TScrollbar",
    )
    queue_scroll.grid(row=0, column=1, sticky="ns", pady=1, padx=(0, 1))
    queue_list.configure(yscrollcommand=queue_scroll.set)

    log_container = ttk.Frame(root, height=150)
    log_container.grid(row=3, column=0, sticky="nsew", padx=8, pady=(0, 8))
    log_container.grid_propagate(False)
    log_container.columnconfigure(0, weight=1)
    log_container.rowconfigure(0, weight=1)

    log_box = tk.Text(log_container, height=10, wrap="none")
    log_box.grid(row=0, column=0, sticky="nsew")
    log_scroll_y = ttk.Scrollbar(
        log_container,
        orient="vertical",
        command=log_box.yview,
        style="Dark.Vertical.TScrollbar",
    )
    log_scroll_y.grid(row=0, column=1, sticky="ns")
    log_scroll_x = ttk.Scrollbar(
        log_container,
        orient="horizontal",
        command=log_box.xview,
        style="Dark.Horizontal.TScrollbar",
    )
    log_scroll_x.grid(row=1, column=0, sticky="ew")
    log_box.configure(yscrollcommand=log_scroll_y.set, xscrollcommand=log_scroll_x.set)
    log_box.configure(bg="#0e1319", fg=fg_text, insertbackground=fg_text, relief="flat", borderwidth=0)
    log_box.configure(state="disabled")
    log_progress_active = False
    log_progress_mark = "log_progress_line_start"

    def _clear_log_box() -> None:
        log_box.configure(state="normal")
        log_box.delete("1.0", "end")
        log_box.configure(state="disabled")

    def _show_log_context_menu(event: "tk.Event[tk.Text]") -> None:
        _show_popup_menu(
            event,
            [("command", {"label": "Clear console", "command": _clear_log_box})],
        )

    log_box.bind("<Button-3>", _show_log_context_menu)

    def is_log_scrolled_to_bottom() -> bool:
        _first, last = log_box.yview()
        return last >= 0.999

    def log(message: str) -> None:
        def append_line() -> None:
            nonlocal log_progress_active
            if not root.winfo_exists():
                return

            at_bottom = is_log_scrolled_to_bottom()
            log_box.configure(state="normal")
            if message.startswith("\r"):
                progress_text = message[1:]
                if not log_progress_active:
                    log_box.mark_set(log_progress_mark, "end")
                    log_box.mark_gravity(log_progress_mark, tk.LEFT)
                    log_box.insert("end", progress_text + "\n")
                    log_progress_active = True
                else:
                    log_box.delete(log_progress_mark, f"{log_progress_mark} lineend+1c")
                    log_box.insert(log_progress_mark, progress_text + "\n")
            else:
                log_progress_active = False
                log_box.insert("end", message + "\n")

            log_box.configure(state="disabled")

            if at_bottom:
                log_box.see("end")
            root.update_idletasks()

        if threading.current_thread() is threading.main_thread():
            append_line()
        else:
            root.after(0, append_line)

    def bool_to_flag(value: bool) -> str:
        return "1" if value else "0"

    def flag_to_bool(value: str, default: bool = False) -> bool:
        return is_truthy(value, default=default)

    def jobs_storage_dir() -> Path:
        return runtime_config.training_dir

    def jobs_order_file_path() -> Path:
        return jobs_storage_dir() / JOBS_ORDER_FILE_NAME

    def presets_storage_dir() -> Path:
        return download_workspace_root() / "Presets"

    def _slugify_preset_token(value: str) -> str:
        token = re.sub(r"[^A-Za-z0-9._-]+", "-", value.strip())
        token = token.strip("-._")
        return token or "preset"

    def job_preset_file_path(family_name: str, preset_name: str) -> Path:
        family_token = _slugify_preset_token(family_name)
        preset_token = _slugify_preset_token(preset_name)
        return presets_storage_dir() / f"{family_token}__{preset_token}{JOB_PRESET_FILE_SUFFIX}"

    def job_settings_file_path(training_name: str) -> Path:
        return training_job_dir_path(training_name) / JOB_SETTINGS_FILE_NAME

    def ensure_jobs_storage() -> None:
        jobs_storage_dir().mkdir(parents=True, exist_ok=True)

    def parse_lokr_factor(raw_value: object) -> int:
        try:
            value = int(str(raw_value).strip())
        except Exception:
            return -1
        return value if (value == -1 or value > 0) else -1

    def _job_dataset_names(job: dict[str, str]) -> list[str]:
        raw_datasets = str(job.get("datasets_json", "") or "").strip()
        names: list[str] = []
        if raw_datasets:
            try:
                parsed = json.loads(raw_datasets)
            except Exception:
                parsed = []
            if isinstance(parsed, list):
                for entry in parsed:
                    if not isinstance(entry, dict):
                        continue
                    name = str(entry.get("name", "") or "").strip()
                    if name:
                        names.append(name)

        if not names:
            single = str(job.get("dataset_name", "") or "").strip()
            if single:
                names.append(single)

        deduped: list[str] = []
        seen: set[str] = set()
        for name in names:
            key = name.lower()
            if key in seen:
                continue
            seen.add(key)
            deduped.append(name)
        return deduped

    def clear_sd_scripts_npz_for_job(job: dict[str, str], reason: str) -> None:
        model_name = str(job.get("model", "") or "").strip().lower()
        if model_name not in _SD_SCRIPTS_MODELS:
            return

        removed = 0
        errors: list[str] = []
        for dataset_name in _job_dataset_names(job):
            dataset_dir = dataset_dir_path(dataset_name)
            if not dataset_dir.exists() or not dataset_dir.is_dir():
                continue
            try:
                for npz_path in dataset_dir.rglob("*.npz"):
                    if not npz_path.is_file():
                        continue
                    try:
                        npz_path.unlink(missing_ok=True)
                        removed += 1
                    except OSError as exc:
                        errors.append(f"{npz_path}: {exc}")
            except OSError as exc:
                errors.append(f"{dataset_dir}: {exc}")

        job_name = str(job.get("job_name", "unnamed") or "unnamed")
        if removed > 0:
            log(f"[Cleanup] Removed {removed} sd-scripts .npz cache file(s) for job '{job_name}' ({reason}).")
        if errors:
            log(f"[Cleanup] Some .npz files could not be removed for job '{job_name}' ({reason}):")
            for line in errors[:20]:
                log(f"  - {line}")

    def save_job_order() -> None:
        ensure_jobs_storage()
        order = [job.get("training_name", "").strip() for job in job_queue if job.get("training_name", "").strip()]
        jobs_order_file_path().write_text(json.dumps(order, indent=2), encoding="utf-8")

    def load_job_presets_from_disk() -> dict[str, dict[str, object]]:
        cleaned: dict[str, dict[str, object]] = {}

        def _ingest_record(record: dict[str, object], source_path: Path) -> None:
            model_name = str(record.get("model", "")).strip()
            family_name = str(record.get("family", "")).strip()
            preset_name = str(record.get("name", "")).strip()
            values = record.get("values", {})
            if not isinstance(values, dict):
                values = {}
            if not preset_name or (not model_name and not family_name):
                return
            key_scope = family_name or model_name
            key = f"{key_scope}::{preset_name}"
            cleaned[key] = {
                "model": model_name,
                "family": family_name,
                "name": preset_name,
                "values": {str(k): str(v) for k, v in values.items() if isinstance(k, str)},
                "file": str(source_path),
            }

        presets_dir = presets_storage_dir()
        if presets_dir.exists() and presets_dir.is_dir():
            for path in sorted(presets_dir.glob(f"*{JOB_PRESET_FILE_SUFFIX}"), key=lambda p: p.name.casefold()):
                try:
                    raw = json.loads(path.read_text(encoding="utf-8"))
                except Exception:
                    continue
                if isinstance(raw, dict):
                    _ingest_record(raw, path)

        return cleaned

    def save_job_preset_to_disk(model_name: str, family_name: str, preset_name: str, values: dict[str, str]) -> Path:
        presets_storage_dir().mkdir(parents=True, exist_ok=True)
        target = job_preset_file_path(family_name, preset_name)
        payload = {
            "model": model_name,
            "family": family_name,
            "name": preset_name,
            "values": values,
        }
        target.write_text(json.dumps(payload, indent=2), encoding="utf-8")
        return target

    def save_job_to_disk(job: dict[str, str]) -> None:
        ensure_jobs_storage()
        training_name = job.get("training_name", "").strip() or job.get("job_name", "").strip()
        if not training_name:
            return
        job["id"] = training_name
        job["training_name"] = training_name
        job["training_dir"] = str(training_job_dir_path(training_name))
        job["output_dir"] = str((training_job_dir_path(training_name) / "output").expanduser())
        settings_path = job_settings_file_path(training_name)
        settings_path.parent.mkdir(parents=True, exist_ok=True)
        settings_path.write_text(json.dumps(job, indent=2), encoding="utf-8")

        # If progress metadata already exists, keep completed_step and update target_steps
        # so editing train_steps (for example 1500 -> 3000) is reflected immediately.
        try:
            output_dir = Path(job.get("output_dir", "")).expanduser()
            progress_path = output_dir.parent / JOB_PROGRESS_FILE_NAME
            if progress_path.exists() and progress_path.is_file():
                payload_raw = json.loads(progress_path.read_text(encoding="utf-8"))
                if isinstance(payload_raw, dict):
                    payload = dict(payload_raw)
                    raw_completed = payload.get("completed_step", 0)
                    try:
                        completed_step = int(raw_completed)
                    except (TypeError, ValueError):
                        completed_step = 0
                    payload["output_name"] = str(payload.get("output_name", training_name) or training_name)
                    payload["completed_step"] = max(0, completed_step)
                    payload["target_steps"] = get_positive_int_setting(job, "train_steps", DEFAULT_TRAIN_STEPS)
                    payload["updated_at"] = time.strftime("%Y-%m-%dT%H:%M:%S")
                    progress_path.write_text(json.dumps(payload, indent=2), encoding="utf-8")
        except Exception:
            pass

    def ensure_job_training_args_toml(job: dict[str, str], *, silent: bool = True) -> bool:
        model_name = (job.get("model", "klein-base-9b") or "klein-base-9b").strip()
        job_run_fn = _run_job_for_model(model_name)
        if job_run_fn is None:
            return False

        job_runtime_config = runtime_config_for_model(settings_state, model_name) or runtime_config
        if job_runtime_config is None:
            return False

        training_name = job.get("training_name", "").strip() or job.get("job_name", "").strip()
        if not training_name:
            return False

        output_dir = Path(job.get("output_dir", str(training_job_dir_path(training_name) / "output"))).expanduser()
        output_dir.mkdir(parents=True, exist_ok=True)

        logger_fn: Callable[[str], None] = (lambda _message: None) if silent else log
        error_message = ""

        def capture_job_error(message: str) -> None:
            nonlocal error_message
            error_message = message

        ltx_first_frame_conditioning_p_value = 0.1
        try:
            ltx_first_frame_conditioning_p_value = float(
                str(job.get("ltx_first_frame_conditioning_p", "0.1") or "0.1")
            )
        except ValueError:
            ltx_first_frame_conditioning_p_value = 0.1

        run_job_kwargs_all = {
            "dataset_name": training_name,
            "output_name": training_name,
            "output_dir": output_dir,
            "default_caption_keyword": settings_state.get(app_settings.DEFAULT_CAPTION_KEYWORD_KEY, ""),
            "resolution": get_positive_int_setting(job, "resolution", DEFAULT_RESOLUTION, minimum=64),
            "network_dim": get_positive_int_setting(job, "network_dim", DEFAULT_NETWORK_DIM),
            "network_alpha": get_positive_int_setting(job, "network_alpha", DEFAULT_NETWORK_ALPHA),
            "network_type": str(job.get("network_type", "lora") or "lora"),
            "lokr_factor": parse_lokr_factor(job.get("lokr_factor", "-1")),
            "optimizer_type": job.get("optimizer_type", "prodigy"),
            "optimizer_args": str(job.get("optimizer_args", "") or ""),
            "learning_rate": job.get("learning_rate", DEFAULT_LEARNING_RATE),
            "train_steps": get_positive_int_setting(job, "train_steps", DEFAULT_TRAIN_STEPS),
            "save_every_n_steps": get_positive_int_setting(job, "save_every_n_steps", DEFAULT_SAVE_EVERY_N_STEPS, minimum=1),
            "enable_compile_optimizations": flag_to_bool(job.get("enable_compile", "0")),
            "enable_cuda_allow_tf32": flag_to_bool(job.get("enable_tf32", "1")),
            "enable_cuda_cudnn_benchmark": flag_to_bool(job.get("enable_cudnn", "1")),
            "enable_fp8_dit": flag_to_bool(job.get("enable_fp8", "0")),
            "enable_gradient_checkpointing_cpu_offload": flag_to_bool(job.get("enable_gc", "0")),
            "enable_training_logging": is_truthy(settings_state.get(app_settings.TRAIN_ENABLE_LOGGING_KEY), default=True),
            "training_log_backend": get_train_log_backend_setting(settings_state),
            "training_log_tracker_name": settings_state.get(app_settings.TRAIN_LOG_TRACKER_NAME_KEY, "").strip(),
            "stream_training_output": is_truthy(settings_state.get(app_settings.TRAIN_STREAM_TO_LOGGER_KEY), default=False),
            "auto_cleanup_states": is_truthy(settings_state.get(app_settings.TRAIN_AUTO_CLEANUP_STATES_KEY), default=True),
            "logger": logger_fn,
            "do_prep_dataset": False,
            "do_cache_latents": False,
            "do_cache_text": False,
            "do_train": False,
            "generate_training_args_only": True,
            "cancel_requested": None,
            "on_error": capture_job_error,
            # Optional params used by some model trainers.
            "lr_scheduler": str(job.get("lr_scheduler", "constant") or "constant"),
            "lr_warmup_steps": get_non_negative_int_setting(job, "lr_warmup_steps", 0),
            "gradient_accumulation_steps": get_positive_int_setting(job, "gradient_accumulation_steps", 1, minimum=1),
            "blocks_to_swap": get_non_negative_int_setting(job, "blocks_to_swap", 0),
            "timestep_sampling": str(job.get("timestep_sampling", "sigma") or "sigma"),
            "weighting_scheme": str(job.get("weighting_scheme", "none") or "none"),
            "discrete_flow_shift": str(job.get("discrete_flow_shift", "") or ""),
            "ltx_mode": str(job.get("ltx_mode", "video") or "video"),
            "ltx_lora_target_preset": str(job.get("ltx_lora_target_preset", "t2v") or "t2v"),
            "ltx_first_frame_conditioning_p": ltx_first_frame_conditioning_p_value,
            "ltx_gemma_load_in_4bit": flag_to_bool(job.get("ltx_gemma_load_in_4bit", "1")),
            "unet_lr": str(job.get("sd_unet_lr", "") or ""),
            "text_encoder_lr": str(job.get("sd_text_encoder_lr", "") or ""),
            "enable_gradient_checkpointing": flag_to_bool(job.get("enable_grad_ckpt", "1")),
        }
        if job_run_fn is _run_job_moss:
            run_job_kwargs_all.update(_moss_run_job_kwargs(job))
        if job_run_fn is _run_job_minimax:
            run_job_kwargs_all.update({
                "minimax_guidance_loss": flag_to_bool(job.get("minimax_guidance_loss", "0")),
                "minimax_text_encoder_blocks_to_swap": int(job.get("minimax_text_encoder_blocks_to_swap", "0") or "0"),
                "minimax_block_swap_ring_size": int(job.get("minimax_block_swap_ring_size", "2") or "2"),
                "minimax_convrot_int8": flag_to_bool(job.get("minimax_convrot_int8", "0")),
                "minimax_prune_adaln": flag_to_bool(job.get("minimax_prune_adaln", "0")),
            })
            try:
                model_paths = json.loads(settings_state.get(app_settings.MODEL_PATHS_KEY, "{}") or "{}")
                minimax_paths = model_paths.get("minimax-h3", {})
                for component in ("video_vae", "audio_vae"):
                    raw_path = str(minimax_paths.get(component, "") or "").strip()
                    if raw_path:
                        run_job_kwargs_all[f"{component}_path"] = Path(raw_path).expanduser()
            except (json.JSONDecodeError, AttributeError, TypeError) as exc:
                if not silent:
                    log(f"MiniMax H3 model paths are invalid: {exc}")
                return False

        _raw_data_loader_workers = str(job.get("max_data_loader_n_workers", "") or "").strip()
        if _raw_data_loader_workers:
            try:
                parsed_data_loader_workers = int(_raw_data_loader_workers)
            except ValueError:
                parsed_data_loader_workers = 0
            if parsed_data_loader_workers > 0:
                run_job_kwargs_all["max_data_loader_n_workers"] = parsed_data_loader_workers

        signature = inspect.signature(job_run_fn)
        accepted_param_names = {
            name
            for name, param in signature.parameters.items()
            if param.kind in (inspect.Parameter.POSITIONAL_OR_KEYWORD, inspect.Parameter.KEYWORD_ONLY)
        }
        run_job_kwargs = {
            key: value
            for key, value in run_job_kwargs_all.items()
            if key in accepted_param_names
        }

        exit_code = job_run_fn(job_runtime_config, **run_job_kwargs)
        config_path = output_dir.parent / "training_args.toml"
        if exit_code == JOB_EXIT_SUCCESS and config_path.exists() and config_path.is_file():
            return True

        if (not silent) and error_message:
            log(f"[Queue] training_args generation note for {training_name}: {error_message}")
        return False

    def remove_job_from_disk(job: dict[str, str]) -> None:
        try:
            training_name = job.get("training_name", "").strip() or job.get("job_name", "").strip()
            if not training_name:
                return
            path = job_settings_file_path(training_name)
            if path.exists():
                path.unlink()
        except OSError:
            pass

    def existing_job_names() -> set[str]:
        return {job.get("job_name", "").strip().lower() for job in job_queue if job.get("job_name", "").strip()}

    def discovered_training_names() -> set[str]:
        discovered: set[str] = set()
        root = jobs_storage_dir()
        if not root.exists() or not root.is_dir():
            return discovered
        for child in root.iterdir():
            if not child.is_dir():
                continue
            if child.name.lower() in {"logs", "__pycache__"}:
                continue
            if (
                (child / "dataset.toml").exists()
                or (child / "output").is_dir()
                or (child / "cache").is_dir()
                or (child / "logs").is_dir()
            ):
                discovered.add(child.name.strip().lower())
        return discovered

    def unique_job_name(base_name: str) -> str:
        base = base_name.strip() or "job"
        existing = existing_job_names() | discovered_training_names()
        if base.lower() not in existing:
            return base
        suffix = 2
        while True:
            candidate = f"{base}_{suffix}"
            if candidate.lower() not in existing:
                return candidate
            suffix += 1

    def job_output_names(job: dict[str, str]) -> set[str]:
        names = {
            job.get("job_name", "").strip(),
            job.get("training_name", "").strip(),
        }
        return {name for name in names if name}

    def job_resume_progress(job: dict[str, str]) -> tuple[int, bool]:
        def _recorded_completed_step() -> int:
            training_dir_raw = job.get("training_dir", "").strip()
            if training_dir_raw:
                metadata_path = Path(training_dir_raw).expanduser() / JOB_PROGRESS_FILE_NAME
            else:
                metadata_path = Path(job.get("output_dir", "")).expanduser().parent / JOB_PROGRESS_FILE_NAME

            if not metadata_path.exists() or not metadata_path.is_file():
                return 0

            try:
                payload = json.loads(metadata_path.read_text(encoding="utf-8"))
            except Exception:
                return 0

            if not isinstance(payload, dict):
                return 0

            raw_value = payload.get("completed_step", 0)
            try:
                completed_step = int(raw_value)
            except (TypeError, ValueError):
                return 0

            return completed_step if completed_step > 0 else 0

        output_dir = Path(job.get("output_dir", "")).expanduser()
        if not output_dir.exists() or not output_dir.is_dir():
            recorded_step = _recorded_completed_step()
            return recorded_step, recorded_step > 0

        output_names = job_output_names(job)
        if not output_names:
            recorded_step = _recorded_completed_step()
            return recorded_step, recorded_step > 0

        latest_step = _recorded_completed_step()
        has_resume_state = latest_step > 0
        ckpt_patterns = [
            re.compile(rf"^{re.escape(name)}(?:_Klein)?(?:-resume)?-step(\d+)\.safetensors$", re.IGNORECASE)
            for name in output_names
        ]
        state_patterns = [
            re.compile(rf"^{re.escape(name)}(?:_Klein)?(?:-resume)?-step(\d+)-state$", re.IGNORECASE)
            for name in output_names
        ]
        loose_state_names = {
            f"{name}-state".lower() for name in output_names
        } | {
            f"{name}_Klein-state".lower() for name in output_names
        } | {
            f"{name}-resume-state".lower() for name in output_names
        } | {
            f"{name}_Klein-resume-state".lower() for name in output_names
        }

        for path in output_dir.iterdir():
            path_name = path.name
            path_name_lower = path_name.lower()

            if path.is_file() and path.suffix.lower() == ".safetensors":
                for pattern in ckpt_patterns:
                    match = pattern.match(path_name)
                    if match is None:
                        continue
                    step = int(match.group(1))
                    if step > latest_step:
                        latest_step = step
                    has_resume_state = True
                    break

            if not path.is_dir():
                continue

            for pattern in state_patterns:
                match = pattern.match(path_name)
                if match is None:
                    continue
                step = int(match.group(1))
                if step > latest_step:
                    latest_step = step
                has_resume_state = True
                break

            if path_name_lower in loose_state_names and (path / "scheduler.bin").exists():
                has_resume_state = True

        return latest_step, has_resume_state

    def _element_root_base_from_name(path: Path) -> str | None:
        name = path.name
        match = re.match(r"^(?P<base>.+?)(?:-resume)?-step\d{8}(?:-state)?(?:\.safetensors)?$", name, re.IGNORECASE)
        if match is not None:
            return match.group("base")

        if path.is_file() and path.suffix.lower() == ".safetensors":
            match = re.match(r"^(?P<base>.+?)(?:-resume)?\.safetensors$", name, re.IGNORECASE)
            if match is not None:
                return match.group("base")

        if path.is_dir():
            match = re.match(r"^(?P<base>.+?)(?:-resume)?-state$", name, re.IGNORECASE)
            if match is not None:
                return match.group("base")

        return None

    def detect_job_element_base_mismatch(job: dict[str, str]) -> tuple[bool, str | None]:
        output_dir = Path(job.get("output_dir", "")).expanduser()
        if not output_dir.exists() or not output_dir.is_dir():
            return False, None

        expected_base = (job.get("training_name", "").strip() or job.get("job_name", "").strip())
        if not expected_base:
            return False, None

        base_counts: dict[str, int] = {}
        expected_count = 0
        for item in output_dir.iterdir():
            base = _element_root_base_from_name(item)
            if base is None:
                continue
            base_counts[base] = base_counts.get(base, 0) + 1
            if base.lower() == expected_base.lower():
                expected_count += 1

        if not base_counts:
            return False, None

        # If expected training base artifacts exist, treat extra files (for example merged outputs)
        # as non-breaking and keep this job healthy.
        if expected_count > 0:
            return False, None

        non_target_bases = [(base, count) for base, count in base_counts.items() if base.lower() != expected_base.lower()]
        if not non_target_bases:
            return False, None

        source_base = max(non_target_bases, key=lambda pair: pair[1])[0]
        return True, source_base

    def rename_job_elements_to_training_name(job: dict[str, str], source_base: str) -> tuple[int, int]:
        output_dir = Path(job.get("output_dir", "")).expanduser()
        if not output_dir.exists() or not output_dir.is_dir():
            return 0, 0

        target_base = (job.get("training_name", "").strip() or job.get("job_name", "").strip())
        if not target_base:
            return 0, 0

        renamed = 0
        conflicts = 0

        for item in sorted(output_dir.iterdir(), key=lambda p: p.name.lower()):
            old_name = item.name
            new_name = old_name

            replacements = [
                (f"{source_base}-resume-step", f"{target_base}-resume-step"),
                (f"{source_base}-step", f"{target_base}-step"),
                (f"{source_base}-resume-state", f"{target_base}-resume-state"),
                (f"{source_base}-state", f"{target_base}-state"),
                (f"{source_base}-resume.safetensors", f"{target_base}-resume.safetensors"),
                (f"{source_base}.safetensors", f"{target_base}.safetensors"),
            ]

            for old_prefix, new_prefix in replacements:
                if old_name.startswith(old_prefix):
                    new_name = new_prefix + old_name[len(old_prefix):]
                    break

            if new_name == old_name:
                continue

            target_path = output_dir / new_name
            if target_path.exists():
                conflicts += 1
                continue

            try:
                item.rename(target_path)
                renamed += 1
            except OSError:
                conflicts += 1

        return renamed, conflicts

    def _dataset_name_from_media_directory(media_dir: Path) -> str:
        datasets_root = datasets_root_dir().resolve()
        try:
            resolved = media_dir.resolve()
        except Exception:
            resolved = media_dir

        try:
            relative = resolved.relative_to(datasets_root)
            if relative.parts:
                return str(relative.parts[0]).strip()
        except Exception:
            pass

        if resolved.name.lower() in {"images", "audio"} and resolved.parent.name:
            return resolved.parent.name.strip()
        if resolved.name:
            return resolved.name.strip()
        return ""

    def recovered_datasets_from_training_dir(job_dir: Path) -> list[dict[str, object]]:
        dataset_toml = job_dir / "dataset.toml"
        if not dataset_toml.exists() or not dataset_toml.is_file():
            return []

        try:
            import tomllib  # Python 3.11+
            parsed = tomllib.loads(dataset_toml.read_text(encoding="utf-8"))
        except Exception:
            return []

        if not isinstance(parsed, dict):
            return []

        raw_datasets = parsed.get("datasets", [])
        if not isinstance(raw_datasets, list):
            return []

        recovered: list[dict[str, object]] = []
        for entry in raw_datasets:
            if not isinstance(entry, dict):
                continue

            raw_media_dir = entry.get("image_directory", "") or entry.get("audio_directory", "")
            media_dir_text = str(raw_media_dir or "").strip()
            if not media_dir_text:
                continue

            media_dir = Path(media_dir_text).expanduser()
            if not media_dir.is_absolute():
                media_dir = (dataset_toml.parent / media_dir).resolve()

            dataset_name = _dataset_name_from_media_directory(media_dir)
            if not dataset_name:
                continue

            try:
                num_repeats = int(entry.get("num_repeats", 1))
            except Exception:
                num_repeats = 1
            if num_repeats <= 0:
                num_repeats = 1

            recovered.append({"name": dataset_name, "num_repeats": num_repeats})

        return recovered

    def recovered_resolution_from_dataset_toml(job_dir: Path, model_name_hint: str = "") -> str:
        dataset_toml = job_dir / "dataset.toml"
        if not dataset_toml.exists() or not dataset_toml.is_file():
            return ""

        try:
            import tomllib  # Python 3.11+
            parsed = tomllib.loads(dataset_toml.read_text(encoding="utf-8"))
        except Exception:
            return ""

        if not isinstance(parsed, dict):
            return ""

        general = parsed.get("general", {})
        if not isinstance(general, dict):
            return ""

        raw_resolution = general.get("resolution")
        if not isinstance(raw_resolution, list) or len(raw_resolution) < 2:
            return ""

        try:
            width = int(raw_resolution[0])
            height = int(raw_resolution[1])
        except Exception:
            return ""

        if width <= 0 or height <= 0:
            return ""

        if width == height:
            return str(width)

        model_key = (model_name_hint or "").strip().lower()
        if model_key == "ltx-2.3":
            if width <= 64 or height <= 64:
                return "64"
            if (width, height) == (1280, 720):
                return "1280"
            if (width, height) == (1920, 1080):
                return "1920"

        return str(max(width, height))

    def infer_dataset_name_from_training_dir(job_dir: Path) -> str:
        recovered_datasets = recovered_datasets_from_training_dir(job_dir)
        if recovered_datasets:
            first = recovered_datasets[0]
            candidate = str(first.get("name", "") or "").strip()
            if candidate:
                return candidate

        dataset_toml = job_dir / "dataset.toml"
        if dataset_toml.exists() and dataset_toml.is_file():
            try:
                content = dataset_toml.read_text(encoding="utf-8", errors="replace")
            except OSError:
                content = ""
            match = re.search(r'^\s*image_directory\s*=\s*"([^"]+)"', content, flags=re.MULTILINE)
            if match is not None:
                try:
                    image_dir = Path(match.group(1).strip()).expanduser()
                    if not image_dir.is_absolute():
                        image_dir = (dataset_toml.parent / image_dir).resolve()
                    if image_dir.name.lower() == "images" and image_dir.parent.name:
                        return image_dir.parent.name
                    if image_dir.name:
                        return image_dir.name
                except Exception:
                    pass
        return ""

    def recovered_job_values_from_training_args(job_dir: Path) -> dict[str, str]:
        training_args_path = job_dir / "training_args.toml"
        if not training_args_path.exists() or not training_args_path.is_file():
            return {}

        try:
            import tomllib  # Python 3.11+
            training_args_text = training_args_path.read_text(encoding="utf-8")
            parsed = tomllib.loads(training_args_text)
        except Exception:
            return {}

        if not isinstance(parsed, dict):
            return {}

        recovered: dict[str, str] = {}

        model_version = str(parsed.get("model_version", "") or "").strip()
        timestep_sampling = str(parsed.get("timestep_sampling", "") or "").strip().lower()
        network_module = str(parsed.get("network_module", "") or "").strip().lower()
        dit_path = str(parsed.get("dit", "") or "").strip().lower()

        raw_learning_rate = ""
        learning_rate_match = re.search(
            r"^\s*learning_rate\s*=\s*([^#\r\n]+)",
            training_args_text,
            flags=re.IGNORECASE | re.MULTILINE,
        )
        if learning_rate_match is not None:
            raw_learning_rate = learning_rate_match.group(1).strip()
            if len(raw_learning_rate) >= 2 and raw_learning_rate[0] == raw_learning_rate[-1] and raw_learning_rate[0] in {'"', "'"}:
                raw_learning_rate = raw_learning_rate[1:-1].strip()

        inferred_model = ""
        if model_version:
            inferred_model = model_version
        elif "pretrained_model_name_or_path" in parsed and "text_encoder" in parsed:
            inferred_model = "moss-image"
        elif network_module.endswith("lora_krea2") or "lora_krea2" in network_module:
            inferred_model = "krea2"
        elif (
            timestep_sampling == "krea2_shift"
            or "weighting_scheme" in parsed
            or "discrete_flow_shift" in parsed
        ):
            inferred_model = "krea2"
        elif timestep_sampling == "flux2_shift" or network_module.endswith("lora_flux_2"):
            if "klein-base-9b" in dit_path:
                inferred_model = "klein-base-9b"
            elif "klein-9b" in dit_path:
                inferred_model = "klein-9b"
            elif "klein-base-4b" in dit_path:
                inferred_model = "klein-base-4b"
            elif "klein-4b" in dit_path:
                inferred_model = "klein-4b"
            elif "flux2-dev" in dit_path:
                inferred_model = "flux2-dev"

        if inferred_model:
            recovered["model"] = inferred_model

        if network_module:
            recovered["network_type"] = "lokr" if "lokr" in network_module else "lora"

        output_name = str(parsed.get("output_name", "") or "").strip()
        if output_name:
            recovered["job_name"] = output_name

        for src_key, dst_key in (
            ("network_dim", "network_dim"),
            ("network_alpha", "network_alpha"),
            ("max_train_steps", "train_steps"),
            ("save_every_n_steps", "save_every_n_steps"),
            ("optimizer_type", "optimizer_type"),
        ):
            if src_key in parsed:
                recovered[dst_key] = str(parsed.get(src_key, "")).strip()

        if raw_learning_rate:
            recovered["learning_rate"] = raw_learning_rate
        elif "learning_rate" in parsed:
            recovered["learning_rate"] = str(parsed.get("learning_rate", "")).strip()

        if recovered.get("optimizer_type", "").strip().lower() == "prodigyopt.prodigy":
            recovered["optimizer_type"] = "prodigy"

        for src_key, dst_key in (
            ("compile", "enable_compile"),
            ("cuda_allow_tf32", "enable_tf32"),
            ("cuda_cudnn_benchmark", "enable_cudnn"),
            ("gradient_checkpointing_cpu_offload", "enable_gc"),
        ):
            if src_key not in parsed:
                continue
            try:
                recovered[dst_key] = "1" if bool(parsed.get(src_key)) else "0"
            except Exception:
                continue

        if ("fp8_base" in parsed) or ("fp8_scaled" in parsed):
            try:
                fp8_enabled = bool(parsed.get("fp8_base")) or bool(parsed.get("fp8_scaled"))
                recovered["enable_fp8"] = "1" if fp8_enabled else "0"
            except Exception:
                pass

        return {k: v for k, v in recovered.items() if v != ""}

    def build_recovered_job_from_training_dir(job_dir: Path) -> dict[str, str]:
        training_name = job_dir.name.strip()
        recovered_datasets = recovered_datasets_from_training_dir(job_dir)
        dataset_name = infer_dataset_name_from_training_dir(job_dir).strip() or training_name
        datasets_json = ""
        if recovered_datasets:
            try:
                datasets_json = json.dumps(recovered_datasets)
            except Exception:
                datasets_json = ""
        output_dir = (job_dir / "output").expanduser()
        recovered = {
            "id": training_name,
            "dataset_name": dataset_name,
            "datasets_json": datasets_json,
            "training_name": training_name,
            "training_dir": str(job_dir),
            "job_name": training_name,
            "model": "Klein",
            "network_type": "lora",
            "lokr_factor": "-1",
            "output_dir": str(output_dir),
            "resolution": str(DEFAULT_RESOLUTION),
            "network_dim": str(DEFAULT_NETWORK_DIM),
            "network_alpha": str(DEFAULT_NETWORK_ALPHA),
            "optimizer_type": "prodigy",
            "learning_rate": DEFAULT_LEARNING_RATE,
            "train_steps": str(DEFAULT_TRAIN_STEPS),
            "save_every_n_steps": str(
                get_positive_int_setting(
                    settings_state,
                    app_settings.TRAIN_SAVE_EVERY_N_STEPS_KEY,
                    DEFAULT_SAVE_EVERY_N_STEPS,
                    minimum=1,
                )
            ),
            "enable_compile": settings_state.get(app_settings.ENABLE_COMPILE_OPTIMIZATIONS_KEY, "0"),
            "enable_tf32": settings_state.get(app_settings.ENABLE_CUDA_ALLOW_TF32_KEY, "1"),
            "enable_cudnn": settings_state.get(app_settings.ENABLE_CUDA_CUDNN_BENCHMARK_KEY, "1"),
            "enable_fp8": settings_state.get(app_settings.ENABLE_FP8_DIT_KEY, "0"),
            "enable_gc": settings_state.get(app_settings.ENABLE_GRADIENT_CHECKPOINTING_CPU_OFFLOAD_KEY, "0"),
            "enable_logging": bool_to_flag(is_truthy(settings_state.get(app_settings.TRAIN_ENABLE_LOGGING_KEY), default=True)),
            "tracker_name": training_name,
            "stream_output": bool_to_flag(is_truthy(settings_state.get(app_settings.TRAIN_STREAM_TO_LOGGER_KEY), default=False)),
            "auto_cleanup": bool_to_flag(is_truthy(settings_state.get(app_settings.TRAIN_AUTO_CLEANUP_STATES_KEY), default=True)),
            "hold": "0",
            "status": "queued",
        }
        recovered.update(recovered_job_values_from_training_args(job_dir))
        recovered_resolution = recovered_resolution_from_dataset_toml(job_dir, recovered.get("model", ""))
        if recovered_resolution:
            recovered["resolution"] = recovered_resolution
        return recovered

    def detect_job_status(job: dict[str, str]) -> str:
        hold = flag_to_bool(job.get("hold", "0"))
        output_dir = Path(job.get("output_dir", "")).expanduser()
        output_names = job_output_names(job)
        has_name_mismatch, _source_base = detect_job_element_base_mismatch(job)
        if has_name_mismatch:
            return "broken"

        status = job.get("status", "queued").strip().lower()
        if status == "running" and run_in_progress:
            return "running"

        target_steps = get_positive_int_setting(job, "train_steps", DEFAULT_TRAIN_STEPS)
        progress_step, has_resume_data = job_resume_progress(job)
        has_finished_output = any((output_dir / f"{name}.safetensors").exists() for name in output_names)

        # A final output file alone is not enough when the user increases target steps later.
        # If we can see resume progress and it is below the new target, keep this resumable.
        if has_resume_data and progress_step >= target_steps:
            return "done"
        if has_finished_output and not has_resume_data:
            return "done"

        if hold:
            return "paused"

        if status == "running":
            return "running" if run_in_progress else "queued"
        if status == "cancelled":
            return "resume" if has_resume_data else "queued"
        if has_resume_data:
            return "resume"
        if status in {"queued", "failed", "resume"}:
            return status
        return "queued"

    def persist_queue_state() -> None:
        for job in job_queue:
            save_job_to_disk(job)
        save_job_order()

    def load_job_queue_from_disk() -> None:
        ensure_jobs_storage()
        job_queue.clear()

        loaded_jobs: dict[str, dict[str, str]] = {}
        for child in sorted(jobs_storage_dir().iterdir(), key=lambda p: p.name.lower()):
            if not child.is_dir():
                continue
            training_name = child.name.strip()
            if training_name.lower() in {"logs", "__pycache__"}:
                continue

            settings_path = child / JOB_SETTINGS_FILE_NAME
            if settings_path.exists() and settings_path.is_file():
                try:
                    raw = json.loads(settings_path.read_text(encoding="utf-8"))
                except Exception:
                    raw = None
                if not isinstance(raw, dict):
                    raw = None
            else:
                raw = None

            if raw is None:
                if not (
                    (child / "dataset.toml").exists()
                    or (child / "output").is_dir()
                    or (child / "cache").is_dir()
                    or (child / "logs").is_dir()
                ):
                    continue
                normalized = build_recovered_job_from_training_dir(child)
            else:
                normalized = {str(k): str(v) for k, v in raw.items()}

            recovered_from_args = recovered_job_values_from_training_args(child)
            recovered_model = recovered_from_args.get("model", "").strip()
            if recovered_model:
                normalized["model"] = recovered_model
            for key, value in recovered_from_args.items():
                normalized[key] = value

            recovered_resolution = recovered_resolution_from_dataset_toml(child, normalized.get("model", ""))
            if recovered_resolution:
                normalized["resolution"] = recovered_resolution

            job_id = training_name
            normalized["id"] = training_name
            normalized["training_name"] = training_name
            normalized["training_dir"] = str(child)
            normalized["output_dir"] = str((child / "output").expanduser())
            normalized["job_name"] = training_name
            if not normalized.get("dataset_name", "").strip():
                normalized["dataset_name"] = infer_dataset_name_from_training_dir(child).strip() or training_name
            normalized["status"] = detect_job_status(normalized)
            loaded_jobs[job_id] = normalized

        order: list[str] = []
        order_path = jobs_order_file_path()
        if order_path.exists():
            try:
                raw_order = json.loads(order_path.read_text(encoding="utf-8"))
                if isinstance(raw_order, list):
                    order = [str(item) for item in raw_order]
            except Exception:
                order = []

        for job_id in order:
            job = loaded_jobs.pop(job_id, None)
            if job is not None:
                job_queue.append(job)

        for job_id in sorted(loaded_jobs.keys()):
            job_queue.append(loaded_jobs[job_id])

        persist_queue_state()

    def selected_dataset_names() -> list[str]:
        return [name for name, var in vars_by_name.items() if var.get()]

    def update_dataset_select_toggle_state() -> None:
        if dataset_select_toggle_var is None:
            return
        total_count = len(vars_by_name)
        selected_count = sum(1 for var in vars_by_name.values() if var.get())
        all_selected = total_count > 0 and selected_count == total_count
        dataset_select_toggle_var.set("Select None" if all_selected else "Select All")
        if dataset_select_toggle_button is not None:
            dataset_select_toggle_button.state(["!disabled"] if total_count > 0 else ["disabled"])

    def toggle_dataset_select_all_none() -> None:
        if not vars_by_name:
            update_dataset_select_toggle_state()
            return

        all_selected = all(var.get() for var in vars_by_name.values())
        next_value = not all_selected
        for name, var in vars_by_name.items():
            var.set(next_value)
            apply_card_style(name)
        update_dataset_select_toggle_state()
        update_start_button_state()

    def selected_queue_indices() -> list[int]:
        indices: list[int] = []
        for item_id in queue_list.selection():
            try:
                idx = int(item_id)
            except (TypeError, ValueError):
                continue
            if 0 <= idx < len(job_queue):
                indices.append(idx)
        return sorted(set(indices))

    def selected_queue_index() -> int | None:
        indices = selected_queue_indices()
        if not indices:
            return None
        return indices[0]

    def set_queue_selection_indices(indices: list[int], anchor_index: int | None = None) -> None:
        nonlocal queue_selection_anchor
        valid = sorted({idx for idx in indices if 0 <= idx < len(job_queue)})
        queue_list.selection_set([str(idx) for idx in valid])

        if valid:
            focus_idx = valid[-1]
            focus_item = str(focus_idx)
            queue_list.focus(focus_item)
            queue_list.see(focus_item)

        if anchor_index is not None and 0 <= anchor_index < len(job_queue):
            queue_selection_anchor = anchor_index
        elif valid:
            queue_selection_anchor = valid[0]
        else:
            queue_selection_anchor = None

    def set_queue_selection(index: int) -> None:
        if index < 0 or index >= len(job_queue):
            return
        set_queue_selection_indices([index], anchor_index=index)

    def update_queue_multi_action_state() -> None:
        if queue_select_toggle_var is None:
            return
        selected_count = len(selected_queue_indices())
        total_count = len(job_queue)
        all_selected = total_count > 0 and selected_count == total_count
        queue_select_toggle_var.set("Select None" if all_selected else "Select All")

        if queue_select_toggle_button is not None:
            queue_select_toggle_button.state(["!disabled"] if total_count > 0 else ["disabled"])
        if queue_hold_toggle_var is not None:
            queue_hold_toggle_var.set("Enable Selected")
            selected = selected_queue_indices()
            toggleable_indices = [
                idx
                for idx in selected
                if 0 <= idx < len(job_queue) and detect_job_status(job_queue[idx]) not in {"done", "running"}
            ]
            if toggleable_indices:
                all_enabled = all(not flag_to_bool(job_queue[idx].get("hold", "0")) for idx in toggleable_indices)
                queue_hold_toggle_var.set("Disable Selected" if all_enabled else "Enable Selected")
        if queue_hold_toggle_button is not None:
            selected = selected_queue_indices()
            toggleable_count = sum(
                1
                for idx in selected
                if 0 <= idx < len(job_queue) and detect_job_status(job_queue[idx]) not in {"done", "running"}
            )
            queue_hold_toggle_button.state(["!disabled"] if toggleable_count > 0 else ["disabled"])
        if queue_archive_button is not None:
            queue_archive_button.state(["!disabled"] if selected_count > 0 else ["disabled"])
        if queue_delete_button is not None:
            queue_delete_button.state(["!disabled"] if selected_count > 0 else ["disabled"])
        if queue_restore_button is not None:
            queue_restore_button.state(["!disabled"])

    def toggle_hold_selected_jobs() -> None:
        selected = selected_queue_indices()
        if not selected:
            return

        toggleable_indices = [
            idx
            for idx in selected
            if 0 <= idx < len(job_queue) and detect_job_status(job_queue[idx]) not in {"done", "running"}
        ]
        if not toggleable_indices:
            return

        all_enabled = all(not flag_to_bool(job_queue[idx].get("hold", "0")) for idx in toggleable_indices)
        target_hold = all_enabled

        changed = False
        for idx in toggleable_indices:
            current = flag_to_bool(job_queue[idx].get("hold", "0"))
            if current == target_hold:
                continue
            job_queue[idx]["hold"] = bool_to_flag(target_hold)
            if target_hold and job_queue[idx].get("status", "") in {"queued", "failed", "running", "resume"}:
                job_queue[idx]["status"] = "paused"
                clear_sd_scripts_npz_for_job(job_queue[idx], "paused")
            elif (not target_hold) and job_queue[idx].get("status", "") in {"paused", "failed", "cancelled"}:
                job_queue[idx]["status"] = "queued"
            save_job_to_disk(job_queue[idx])
            changed = True

        if not changed:
            update_queue_multi_action_state()
            return

        refresh_job_queue_list()
        set_queue_selection_indices(selected, anchor_index=selected[0])
        update_start_button_state()

    def toggle_queue_select_all_none() -> None:
        if not job_queue:
            set_queue_selection_indices([])
            update_queue_multi_action_state()
            root.after_idle(sync_all_row_overlays)
            return

        selected = selected_queue_indices()
        if len(selected) == len(job_queue):
            set_queue_selection_indices([])
        else:
            set_queue_selection_indices(list(range(len(job_queue))), anchor_index=0)
        update_queue_multi_action_state()
        root.after_idle(sync_all_row_overlays)

    def refresh_job_queue_list() -> None:
        selected_before = selected_queue_indices()
        anchor_before = queue_selection_anchor
        queue_list.delete(*queue_list.get_children())
        queue_thumb_by_item.clear()
        for index, job in enumerate(job_queue):
            status = detect_job_status(job)
            if job.get("status", "") != status:
                job["status"] = status
                save_job_to_disk(job)
            hold = flag_to_bool(job.get("hold", "0"))
            if hold:
                row_tags: list[str] = ["row_even_disabled" if index % 2 == 0 else "row_odd_disabled", "status_paused"]
            else:
                if status == "running":
                    row_tags = ["row_running", "status_running"]
                else:
                    row_tags = ["row_even" if index % 2 == 0 else "row_odd"]
                if status == "done":
                    row_tags.append("status_done")
                elif status == "failed":
                    row_tags.append("status_failed")
                elif status == "broken":
                    row_tags.append("status_failed")
                elif status == "resume":
                    row_tags.append("status_resume")
                elif status == "paused":
                    row_tags.append("status_paused")
            if status == "running":
                queue_thumb_state = "in_progress"
            elif status == "done":
                queue_thumb_state = "done"
            else:
                queue_thumb_state = "pending"
            dataset_name = job.get("dataset_name", "").strip()
            queue_thumb = make_thumbnail(
                first_image_path(dataset_name),
                queue_thumb_state,
                40,
                has_audio=(dataset_audio_count(dataset_name) > 0),
            )
            item_id = str(index)
            queue_thumb_by_item[item_id] = queue_thumb
            queue_list.insert(
                "",
                "end",
                iid=item_id,
                text="",
                values=(
                    "",
                    "",
                    "   " + job.get("job_name", "unnamed"),
                    "   " + job.get("dataset_name", "?"),
                    (
                        "IN PROGRESS"
                        if status == "running"
                        else ("RESUME" if status == "resume" else ("BROKEN" if status == "broken" else status.upper()))
                    ),
                    "",
                ),
                tags=tuple(row_tags),
            )
        build_queue_row_drag_handles()
        build_queue_row_checkbox_labels()
        build_queue_row_thumb_labels()
        build_queue_row_action_buttons()
        build_queue_row_dividers()
        build_queue_col_dividers()
        set_queue_selection_indices(selected_before, anchor_index=anchor_before)
        update_queue_multi_action_state()

    def move_selected_queue_item(direction: int) -> None:
        idx = selected_queue_index()
        if idx is None:
            return
        new_idx = idx + direction
        if new_idx < 0 or new_idx >= len(job_queue):
            return
        job_queue.insert(new_idx, job_queue.pop(idx))
        refresh_job_queue_list()
        set_queue_selection(new_idx)
        save_job_order()
        update_start_button_state()

    def toggle_hold_job(index: int) -> None:
        idx = index
        if idx < 0 or idx >= len(job_queue):
            return
        status_now = detect_job_status(job_queue[idx])
        if status_now == "done":
            return
        if status_now == "running":
            log("[Queue] Running job cannot be unchecked. Use Stop to cancel and pause it.")
            return
        current = flag_to_bool(job_queue[idx].get("hold", "0"))
        next_hold = not current
        job_queue[idx]["hold"] = bool_to_flag(next_hold)
        if next_hold and job_queue[idx].get("status", "") in {"queued", "failed", "running", "resume"}:
            job_queue[idx]["status"] = "paused"
            clear_sd_scripts_npz_for_job(job_queue[idx], "paused")
        elif (not next_hold) and job_queue[idx].get("status", "") in {"paused", "failed", "cancelled"}:
            job_queue[idx]["status"] = "queued"
        save_job_to_disk(job_queue[idx])
        refresh_job_queue_list()
        set_queue_selection(idx)
        update_start_button_state()

    def toggle_hold_selected_job() -> None:
        idx = selected_queue_index()
        if idx is None:
            return
        toggle_hold_job(idx)

    def remove_selected_job() -> None:
        idx = selected_queue_index()
        if idx is None:
            return
        delete_job_with_confirmation(idx)

    def clear_queue() -> None:
        if not job_queue:
            return
        if not messagebox.askyesno("Clear queue", "Remove all queued jobs?", parent=root):
            return
        for job in job_queue:
            remove_job_from_disk(job)
        job_queue.clear()
        save_job_order()
        refresh_job_queue_list()
        update_start_button_state()

    def show_queue_context_menu(event: tk.Event) -> str:
        clicked_item = queue_list.identify_row(event.y)
        if not clicked_item:
            return "break"
        try:
            clicked = int(clicked_item)
        except ValueError:
            return "break"
        if clicked < 0 or clicked >= len(job_queue):
            return "break"
        set_queue_selection(clicked)

        def fix_clicked_job_names() -> None:
            fix_job_element_names(clicked)

        def clear_clicked_job_cache() -> None:
            clear_job_cache_with_confirmation(clicked)

        def reset_clicked_job() -> None:
            reset_job_with_confirmation(clicked)

        clicked_status = detect_job_status(job_queue[clicked])
        menu_items: list[tuple[str, dict[str, object]]] = [
            ("command", {"label": "Open Output Folder", "command": lambda: open_job_output_folder(clicked)}),
            ("command", {"label": "LoRA Post-Hoc EMA Merge", "command": lambda: merge_job_output_loras(clicked)}),
            ("command", {"label": "Duplicate Job", "command": lambda: duplicate_job(clicked)}),
            ("command", {"label": "Edit Job", "command": lambda: open_create_job_dialog(existing_job=job_queue[clicked])}),
            ("command", {"label": "Force Recache (Clear Cached Latents)", "command": clear_clicked_job_cache}),
            ("command", {"label": "Reset Job (Fresh Start)", "command": reset_clicked_job}),
        ]
        if clicked_status == "broken":
            menu_items.append(("command", {"label": "Fix LoRA Names", "command": fix_clicked_job_names}))
        menu_items.extend(
            [
                ("separator", {}),
                ("command", {"label": "Archive Job", "command": lambda: archive_job(clicked)}),
                ("command", {"label": "Delete Job", "command": lambda: delete_job_with_confirmation(clicked)}),
            ]
        )
        return _show_popup_menu(event, menu_items)

    def open_job_output_folder(index: int | None = None) -> None:
        idx = selected_queue_index() if index is None else index
        log(f"[Open Output Folder] index={index}, resolved={idx}")
        if idx is None or idx < 0 or idx >= len(job_queue):
            log("[Open Output Folder] no valid job selected")
            return
        output_dir = Path(job_queue[idx].get("output_dir", "")).expanduser()
        log(f"[Open Output Folder] output_dir={output_dir}")
        output_dir.mkdir(parents=True, exist_ok=True)
        _open_path_in_file_manager(output_dir, "output folder", title="Open output failed")

    def merge_job_output_loras(index: int | None = None) -> None:
        idx = selected_queue_index() if index is None else index
        if idx is None or idx < 0 or idx >= len(job_queue):
            return
        job = job_queue[idx]
        job_name = job.get("job_name", "job")
        output_dir = Path(job.get("output_dir", "")).expanduser()
        merged_output_dir = output_dir / "merged"
        merged_output_dir.mkdir(parents=True, exist_ok=True)
        lora_post_hoc_ema_merge_for_output(job_name, output_dir, merged_output_dir)

    def _merge_jobs_with_post_hoc_ema(selected_indices: list[int], dialog_title: str) -> None:
        selected_indices = sorted({idx for idx in selected_indices if 0 <= idx < len(job_queue)})
        if not selected_indices:
            messagebox.showinfo("EMA Merge", "Select at least one job first.", parent=root)
            return

        merge_profile_choice = _lora_merge_window().ask_post_hoc_ema_profiles(dialog_title)
        if not merge_profile_choice:
            return
        merge_profiles, send_to_comfy = merge_profile_choice

        if runtime_config is None:
            messagebox.showerror("EMA Merge unavailable", "Runtime configuration is not available.", parent=root)
            return
        musubi_python = runtime_config.musubi_python
        if musubi_python is None or not musubi_python.is_file():
            messagebox.showerror(
                "EMA Merge unavailable",
                (
                    "Musubi-Tuner Python was not found in its venv.\n"
                    "Expected: .venv/Scripts/python.exe inside your Musubi-Tuner folder."
                ),
                parent=root,
            )
            return

        compat_script = Path(__file__).resolve().parent / "post_hoc_ema_compat.py"
        if not compat_script.exists():
            messagebox.showerror(
                "EMA Merge unavailable",
                "Could not find post_hoc_ema_compat.py in Musubi-Trainer src folder.",
                parent=root,
            )
            return

        musubi_src_path = runtime_config.musubi_dir / "src"
        if not musubi_src_path.exists():
            messagebox.showerror(
                "EMA Merge unavailable",
                "Could not find Musubi-Tuner src folder.",
                parent=root,
            )
            return

        comfy_target_dir: Path | None = None
        if send_to_comfy:
            raw_extra = settings_state.get(app_settings.EXTRA_SEARCH_PATHS_KEY, "").strip()
            try:
                parsed_extra = json.loads(raw_extra) if raw_extra else []
            except Exception:
                parsed_extra = []
            if isinstance(parsed_extra, list) and parsed_extra:
                comfy_root = str(parsed_extra[0]).strip()
                if comfy_root:
                    comfy_target_dir = Path(comfy_root).expanduser() / "loras" / "training"

        if send_to_comfy and comfy_target_dir is None:
            messagebox.showerror(
                "EMA Merge unavailable",
                "Send to Comfy is enabled, but ComfyUI models path is not configured.",
                parent=root,
            )
            return

        step_pattern = re.compile(r"(?:[-_.]step\d+)\.safetensors$", re.IGNORECASE)
        selected_jobs_payload: list[dict[str, object]] = []
        skipped_jobs: list[str] = []
        for idx in selected_indices:
            if idx < 0 or idx >= len(job_queue):
                continue
            job = job_queue[idx]
            job_name = str(job.get("job_name", "unnamed")).strip() or "unnamed"
            output_dir = Path(job.get("output_dir", "")).expanduser()
            if not output_dir.exists() or not output_dir.is_dir():
                skipped_jobs.append(f"{job_name} (missing output folder)")
                continue

            available_steps = sorted(
                [
                    path
                    for path in output_dir.iterdir()
                    if path.is_file()
                    and path.suffix.lower() == ".safetensors"
                    and (not path.name.casefold().endswith(".comfy.safetensors"))
                    and step_pattern.search(path.name) is not None
                ],
                key=lambda path: path.name.casefold(),
            )
            if len(available_steps) < 2:
                skipped_jobs.append(f"{job_name} (needs at least 2 numbered step LoRAs)")
                continue

            if send_to_comfy and comfy_target_dir is not None:
                merge_output_dir = comfy_target_dir
            else:
                merge_output_dir = output_dir / "merged"
                merge_output_dir.mkdir(parents=True, exist_ok=True)

            selected_jobs_payload.append(
                {
                    "job_name": job_name,
                    "output_dir": output_dir,
                    "merge_output_dir": merge_output_dir,
                    "selected_files": [str(path) for path in available_steps],
                }
            )

        if not selected_jobs_payload:
            details = "\n".join(skipped_jobs[:10]) if skipped_jobs else "No eligible jobs selected."
            messagebox.showerror("EMA Merge unavailable", details, parent=root)
            return

        if send_to_comfy and comfy_target_dir is not None:
            try:
                comfy_target_dir.mkdir(parents=True, exist_ok=True)
            except OSError as exc:
                messagebox.showerror(
                    "EMA Merge unavailable",
                    f"Could not create Comfy target folder:\n{comfy_target_dir}\n\n{exc}",
                    parent=root,
                )
                return

        total_steps = len(selected_jobs_payload) * len(merge_profiles)
        loading_overlay = tk.Toplevel(root)
        loading_overlay.overrideredirect(True)
        loading_overlay.configure(bg=bg_panel, bd=2, relief="solid")
        loading_overlay.transient(root)
        loading_overlay.lift(root)

        _overlay_bind_ids: list[tuple[str, str]] = []

        def _keep_overlay_front(_event: object | None = None) -> None:
            try:
                if loading_overlay.winfo_exists():
                    loading_overlay.transient(root)
                    loading_overlay.lift(root)
            except tk.TclError:
                pass

        for _event_name in ("<FocusIn>", "<Configure>"):
            _bind_id = root.bind(_event_name, _keep_overlay_front, add="+")
            if _bind_id:
                _overlay_bind_ids.append((_event_name, _bind_id))

        root.update_idletasks()
        ox = root.winfo_x() + max(0, (root.winfo_width() - 340) // 2)
        oy = root.winfo_y() + max(0, (root.winfo_height() - 130) // 2)
        loading_overlay.geometry(f"340x130+{ox}+{oy}")

        overlay_label = ttk.Label(
            loading_overlay,
            text=f"EMA Merge... 0/{total_steps}",
            font=("Segoe UI", 11, "bold"),
            background=bg_panel,
            foreground="#ffffff",
        )
        overlay_label.pack(pady=(24, 6))

        overlay_sub = ttk.Label(
            loading_overlay,
            text="",
            background=bg_panel,
            foreground=fg_muted,
        )
        overlay_sub.pack(pady=(0, 8))

        pb_frame = tk.Frame(loading_overlay, height=8, width=260, bg=bg_panel)
        pb_frame.pack_propagate(False)
        pb_frame.pack(pady=(0, 14))

        pb_bg = tk.Canvas(
            pb_frame,
            width=260,
            height=8,
            bg="#1e1e1e",
            bd=0,
            highlightthickness=0,
        )
        pb_bg.pack(fill="both", expand=True)
        pb_fill = pb_bg.create_rectangle(0, 0, 0, 8, fill="#0090d8", width=0)

        def _set_progress(value: int, subtitle: str = "") -> None:
            clamped = max(0, min(value, total_steps))
            ratio = 0.0 if total_steps <= 0 else (clamped / total_steps)
            width = int(260 * ratio)
            pb_bg.coords(pb_fill, 0, 0, width, 8)
            overlay_label.configure(text=f"EMA Merge... {clamped}/{total_steps}")
            if subtitle:
                overlay_sub.configure(text=subtitle)
            _keep_overlay_front()
            loading_overlay.update_idletasks()

        _set_progress(0)
        loading_overlay.update()

        run_env = os.environ.copy()
        existing_pythonpath = run_env.get("PYTHONPATH", "")
        musubi_src = str(musubi_src_path)
        run_env["PYTHONPATH"] = musubi_src if not existing_pythonpath else f"{musubi_src}{os.pathsep}{existing_pythonpath}"

        merge_lock = threading.Lock()
        merge_state: dict[str, object] = {
            "completed_steps": 0,
            "subtitle": "",
            "created_paths": [],
            "failed_jobs": [],
            "log_lines": [],
            "done": False,
            "error": None,
        }

        def _worker() -> None:
            try:
                for job_payload in selected_jobs_payload:
                    job_name = str(job_payload["job_name"])
                    merge_output_dir = Path(str(job_payload["merge_output_dir"]))
                    selected_files = [str(path) for path in list(job_payload["selected_files"]) if str(path).strip()]

                    for merge_mode_label, merge_mode_suffix, merge_mode_args, preset_name in merge_profiles:
                        with merge_lock:
                            merge_state["subtitle"] = f"{job_name}: {merge_mode_label} / {preset_name}"

                        output_path = next_merged_output_path(
                            job_name,
                            merge_output_dir,
                            merge_mode_suffix,
                            preset_name,
                            selected_files,
                        )

                        command = [
                            str(musubi_python),
                            str(compat_script),
                            "--musubi_src",
                            musubi_src,
                            *selected_files,
                            "--output_file",
                            str(output_path),
                            *merge_mode_args,
                        ]

                        result = subprocess.run(
                            command,
                            cwd=str(runtime_config.musubi_dir),
                            env=run_env,
                            capture_output=True,
                            text=True,
                        )

                        stdout_text = result.stdout.strip()
                        stderr_text = result.stderr.strip()

                        with merge_lock:
                            log_lines = list(merge_state["log_lines"])
                            log_lines.append(
                                f"[Queue EMA] Merging {len(selected_files)} step LoRA(s) for '{job_name}' using {merge_mode_label} / {preset_name}..."
                            )
                            if stdout_text:
                                log_lines.append(stdout_text)

                            if result.returncode != 0:
                                failed_jobs = list(merge_state["failed_jobs"])
                                failed_jobs.append(
                                    f"{job_name} ({merge_mode_label} / {preset_name}): {stderr_text or 'post_hoc_ema failed'}"
                                )
                                merge_state["failed_jobs"] = failed_jobs
                                log_lines.append(
                                    f"[Queue EMA] Failed ({result.returncode}) for '{job_name}' using {merge_mode_label} / {preset_name}."
                                )
                                if stderr_text:
                                    log_lines.append(stderr_text)
                            else:
                                created_paths = list(merge_state["created_paths"])
                                created_paths.append(output_path)
                                merge_state["created_paths"] = created_paths
                                log_lines.append(f"[Queue EMA] Created ({merge_mode_suffix} / {preset_name}): {output_path}")
                                if stderr_text:
                                    log_lines.append(stderr_text)

                            merge_state["log_lines"] = log_lines
                            merge_state["completed_steps"] = int(merge_state["completed_steps"]) + 1
            except Exception as exc:
                with merge_lock:
                    merge_state["error"] = str(exc)
            finally:
                with merge_lock:
                    merge_state["done"] = True

        threading.Thread(target=_worker, daemon=True).start()

        def _poll_merge_progress() -> None:
            with merge_lock:
                completed = int(merge_state["completed_steps"])
                subtitle = str(merge_state["subtitle"])
                done = bool(merge_state["done"])
                error_text = merge_state["error"]
                log_lines = list(merge_state["log_lines"])
                merge_state["log_lines"] = []
                created_paths = list(merge_state["created_paths"])
                failed_jobs = list(merge_state["failed_jobs"])

            for line in log_lines:
                if line:
                    log(str(line))

            _set_progress(completed, subtitle)

            if not done:
                root.after(100, _poll_merge_progress)
                return

            try:
                loading_overlay.destroy()
            except tk.TclError:
                pass
            for _event_name, _bind_id in _overlay_bind_ids:
                try:
                    root.unbind(_event_name, _bind_id)
                except tk.TclError:
                    pass

            rebuild_folder_list(force=True)

            if skipped_jobs:
                log("[Queue EMA] Skipped jobs:\n" + "\n".join(skipped_jobs))

            if error_text:
                messagebox.showerror("EMA Merge failed", str(error_text), parent=root)
                return

            if failed_jobs:
                messagebox.showerror(
                    "EMA Merge completed with errors",
                    "Some merges failed:\n" + "\n".join(str(item) for item in failed_jobs[:10]),
                    parent=root,
                )
                return

            if created_paths:
                created_text = "\n".join(
                    path.stem if path.suffix.lower() == ".safetensors" else path.name
                    for path in created_paths
                )
                if send_to_comfy and comfy_target_dir is not None:
                    messagebox.showinfo(
                        "EMA Merge complete",
                        f"Created in Comfy loras/training:\n{created_text}",
                        parent=root,
                    )
                else:
                    messagebox.showinfo("EMA Merge complete", f"Created:\n{created_text}", parent=root)
            else:
                messagebox.showinfo("EMA Merge", "No merges were produced.", parent=root)

        root.after(0, _poll_merge_progress)

    def merge_selected_jobs_with_post_hoc_ema() -> None:
        _merge_jobs_with_post_hoc_ema(selected_queue_indices(), "EMA Merge Selected Jobs")

    def fix_job_element_names(index: int | None = None) -> None:
        idx = selected_queue_index() if index is None else index
        if idx is None or idx < 0 or idx >= len(job_queue):
            return
        job = job_queue[idx]
        has_mismatch, source_base = detect_job_element_base_mismatch(job)
        if not has_mismatch or source_base is None:
            messagebox.showinfo("Fix LoRA Names", "No naming mismatch detected for this job.", parent=root)
            return

        target_base = (job.get("training_name", "").strip() or job.get("job_name", "").strip())
        if not target_base:
            return

        if not messagebox.askyesno(
            "Fix LoRA Names",
            (
                "Detected output element names that do not match this job folder.\n\n"
                f"From: {source_base}\n"
                f"To:   {target_base}\n\n"
                "Rename elements now?"
            ),
            parent=root,
        ):
            return

        renamed = 0
        conflicts = 0
        for _attempt in range(5):
            has_mismatch, next_source_base = detect_job_element_base_mismatch(job)
            if not has_mismatch or next_source_base is None:
                break
            renamed_count, conflict_count = rename_job_elements_to_training_name(job, next_source_base)
            renamed += renamed_count
            conflicts += conflict_count
            if renamed_count == 0:
                break
        refresh_job_queue_list()
        sync_queue_row_action_buttons()
        update_start_button_state()

        if renamed > 0 and conflicts == 0:
            messagebox.showinfo(
                "Fix LoRA Names",
                f"Renamed {renamed} element(s) to match '{target_base}'.",
                parent=root,
            )
            return
        if renamed > 0:
            messagebox.showwarning(
                "Fix LoRA Names",
                f"Renamed {renamed} element(s), with {conflicts} conflict(s).",
                parent=root,
            )
            return
        messagebox.showwarning(
            "Fix LoRA Names",
            "No elements were renamed. Existing files may already use target names.",
            parent=root,
        )

    def duplicate_job(index: int | None = None) -> None:
        idx = selected_queue_index() if index is None else index
        if idx is None or idx < 0 or idx >= len(job_queue):
            return
        source = dict(job_queue[idx])
        source_name = source.get("job_name", "job")
        source_dataset = source.get("dataset_name", "").strip()
        new_name = unique_job_name(f"{source_name}_copy")
        training_dir_path = training_job_dir_path(new_name)
        output_dir_path = training_dir_path / "output"
        try:
            output_dir_path.mkdir(parents=True, exist_ok=True)
        except OSError as exc:
            messagebox.showerror("Duplicate failed", str(exc), parent=root)
            return

        duplicate = {
            **source,
            "id": new_name,
            "job_name": new_name,
            "training_name": new_name,
            "training_dir": str(training_dir_path),
            "output_dir": str(output_dir_path),
            "status": "queued",
            "hold": "0",
        }
        insert_at = idx + 1
        job_queue.insert(insert_at, duplicate)
        save_job_to_disk(duplicate)
        save_job_order()
        refresh_job_queue_list()
        set_queue_selection(insert_at)
        update_start_button_state()
        log(
            f"[Queue] Duplicated job: {source_name} -> {new_name} (source dataset: {source_dataset})"
        )

    def _job_cache_dirs(job: dict) -> list[Path]:
        training_name = job.get("training_name", "").strip() or job.get("job_name", "").strip()
        if not training_name:
            return []
        training_dir = Path(job.get("training_dir", "")).expanduser()
        if not training_dir.exists() or not training_dir.is_dir():
            training_dir = training_job_dir_path(training_name).expanduser()
        if not training_dir.exists() or not training_dir.is_dir():
            return []
        cache_dirs: list[Path] = []
        for child in training_dir.iterdir():
            if not child.is_dir():
                continue
            child_name = child.name.lower()
            if child_name == "cache" or child_name.startswith("cache_"):
                cache_dirs.append(child)
        return sorted(cache_dirs)

    def clear_job_cache_with_confirmation(index: int | None = None) -> None:
        idx = selected_queue_index() if index is None else index
        if idx is None or idx < 0 or idx >= len(job_queue):
            return
        job = job_queue[idx]
        job_name = job.get("job_name", "unnamed")
        cache_dirs = _job_cache_dirs(job)
        if not cache_dirs:
            messagebox.showinfo("Force recache", f"No cache folders found for '{job_name}'.", parent=root)
            return

        if not messagebox.askyesno(
            "Force recache",
            (
                f"Delete cached latents/text encodes for '{job_name}'?\n\n"
                "This forces the next run to rebuild the cache from source clips."
            ),
            parent=root,
        ):
            return

        deleted_files = 0
        deleted_dirs = 0
        for cache_dir in cache_dirs:
            for child in list(cache_dir.iterdir()):
                try:
                    if child.is_dir():
                        shutil.rmtree(child)
                        deleted_dirs += 1
                    else:
                        child.unlink(missing_ok=True)
                        deleted_files += 1
                except OSError as exc:
                    messagebox.showerror(
                        "Force recache failed",
                        f"Could not remove:\n{child}\n\n{exc}",
                        parent=root,
                    )
                    return

        log(
            f"[Queue] Forced recache for {job_name}: {deleted_files} file(s), {deleted_dirs} folder(s) removed."
        )
        messagebox.showinfo(
            "Force recache",
            (
                f"Forced recache for '{job_name}'.\n"
                f"Removed {deleted_files} file(s) and {deleted_dirs} folder(s)."
            ),
            parent=root,
        )

    def reset_job_with_confirmation(index: int | None = None) -> None:
        idx = selected_queue_index() if index is None else index
        if idx is None or idx < 0 or idx >= len(job_queue):
            return

        job = job_queue[idx]
        job_name = job.get("job_name", "unnamed")
        training_name = job.get("training_name", "").strip() or job_name
        training_dir = Path(job.get("training_dir", "")).expanduser()
        if not training_dir.exists() and training_name:
            training_dir = training_job_dir_path(training_name).expanduser()

        output_dir = Path(job.get("output_dir", "")).expanduser()
        cache_dirs = _job_cache_dirs(job)
        logs_dir = training_dir / "logs"
        progress_path = training_dir / JOB_PROGRESS_FILE_NAME
        training_args_path = training_dir / "training_args.toml"

        if not messagebox.askyesno(
            "Reset job",
            (
                f"Reset job '{job_name}' for a fresh run?\n\n"
                "This keeps the job entry/settings, but clears:\n"
                "- output checkpoints and states\n"
                "- cache latents/text outputs\n"
                "- logs and progress markers\n"
                "- generated training_args.toml"
            ),
            parent=root,
        ):
            return

        removed_files = 0
        removed_dirs = 0

        def clear_directory_contents(target_dir: Path) -> None:
            nonlocal removed_files, removed_dirs
            if not target_dir.exists() or not target_dir.is_dir():
                return
            resolved = target_dir.resolve()
            if resolved == Path(resolved.anchor):
                raise OSError(f"Refusing to clear root directory: {resolved}")
            for child in list(target_dir.iterdir()):
                if child.is_dir():
                    shutil.rmtree(child)
                    removed_dirs += 1
                else:
                    child.unlink(missing_ok=True)
                    removed_files += 1

        try:
            clear_directory_contents(output_dir)
            for cache_dir in cache_dirs:
                clear_directory_contents(cache_dir)
            if logs_dir.exists() and logs_dir.is_dir():
                shutil.rmtree(logs_dir)
                removed_dirs += 1
            if progress_path.exists() and progress_path.is_file():
                progress_path.unlink(missing_ok=True)
                removed_files += 1
            if training_args_path.exists() and training_args_path.is_file():
                training_args_path.unlink(missing_ok=True)
                removed_files += 1
        except OSError as exc:
            messagebox.showerror("Reset job failed", f"Could not reset '{job_name}':\n{exc}", parent=root)
            return

        # Keep hold as-is; detect_job_status will map held jobs to paused.
        job_queue[idx]["status"] = "queued"
        save_job_to_disk(job_queue[idx])
        refresh_job_queue_list()
        set_queue_selection(idx)
        update_start_button_state()

        log(
            f"[Queue] Reset job for fresh run: {job_name} "
            f"({removed_files} file(s), {removed_dirs} folder(s) removed)."
        )
        messagebox.showinfo(
            "Reset job",
            (
                f"Job '{job_name}' has been reset for a fresh run.\n"
                f"Removed {removed_files} file(s) and {removed_dirs} folder(s)."
            ),
            parent=root,
        )

    def delete_job_with_confirmation(index: int | None = None) -> None:
        idx = selected_queue_index() if index is None else index
        if idx is None or idx < 0 or idx >= len(job_queue):
            return
        job = job_queue[idx]
        job_name = job.get("job_name", "unnamed")
        training_name = job.get("training_name", "").strip() or job_name
        training_dir = Path(job.get("training_dir", "")).expanduser()
        if not training_dir.exists() and training_name:
            training_dir = training_job_dir_path(training_name).expanduser()

        if not messagebox.askyesno(
            "Delete job",
            (
                f"Delete job '{job_name}'?\n\n"
                "This will remove it from the queue and delete its job folder "
                "(output/cache/logs/config) if it exists."
            ),
            parent=root,
        ):
            return

        removed = job_queue.pop(idx)
        remove_job_from_disk(removed)
        save_job_order()

        if training_dir.exists() and training_dir.is_dir():
            try:
                shutil.rmtree(training_dir)
            except OSError as exc:
                messagebox.showerror("Delete job folder failed", f"Could not delete job folder:\n{exc}", parent=root)

        refresh_job_queue_list()
        update_start_button_state()
        log(f"[Queue] Deleted job: {job_name}")

    def stop_running_job() -> None:
        if not run_in_progress or run_cancel_event is None or run_cancel_event.is_set():
            return
        if not messagebox.askyesno(
            "Stop Job",
            "Stop the currently running job and continue to the next available queued job?",
            parent=root,
        ):
            return

        running_index: int | None = None
        for idx, job in enumerate(job_queue):
            if detect_job_status(job) == "running":
                running_index = idx
                break
        if running_index is not None:
            job_queue[running_index]["hold"] = "1"
            save_job_to_disk(job_queue[running_index])

        run_cancel_event.set()
        refresh_job_queue_list()
        log("Stop requested for running job. It will be paused after cancellation.")
        update_start_button_state()

    def _unpost_any_open_popup() -> None:
        for child in root.winfo_children():
            if isinstance(child, tk.Menu):
                try:
                    child.unpost()
                    child.destroy()
                except tk.TclError:
                    pass

    def on_queue_press(event: tk.Event) -> str:
        nonlocal queue_drag_index, queue_drag_moved, queue_drag_allowed, queue_selection_anchor
        nonlocal queue_range_selecting, queue_range_anchor

        _unpost_any_open_popup()

        def _is_drag_handle_hotspot(item_id: str, x: int, y: int) -> bool:
            bbox = queue_list.bbox(item_id, "#0")
            if not bbox:
                return False
            bx, by, bw, bh = bbox
            if bw <= 0 or bh <= 0:
                return False
            icon_w = min(20, bw)
            icon_h = min(22, bh)
            icon_x = bx + max(0, (bw - icon_w) // 2)
            icon_y = by + max(0, (bh - icon_h) // 2)
            return (icon_x <= x <= (icon_x + icon_w)) and (icon_y <= y <= (icon_y + icon_h))

        if len(job_queue) == 0:
            queue_drag_index = None
            queue_drag_moved = False
            queue_drag_allowed = False
            queue_range_selecting = False
            queue_range_anchor = None
            return "break"
        clicked_item = queue_list.identify_row(event.y)
        state_bits = int(event.state or 0)
        shift_pressed = bool(state_bits & 0x0001)
        ctrl_pressed = bool(state_bits & 0x0004)
        if not clicked_item:
            queue_list.selection_set([])
            queue_selection_anchor = None
            update_queue_multi_action_state()
            root.after_idle(sync_all_row_overlays)
            queue_drag_index = None
            queue_drag_moved = False
            queue_drag_allowed = False
            queue_range_selecting = False
            queue_range_anchor = None
            return "break"
        try:
            clicked = int(clicked_item)
        except ValueError:
            queue_drag_index = None
            queue_drag_moved = False
            queue_drag_allowed = False
            queue_range_selecting = False
            queue_range_anchor = None
            return "break"
        if clicked < 0 or clicked >= len(job_queue):
            queue_drag_index = None
            queue_drag_moved = False
            queue_drag_allowed = False
            queue_range_selecting = False
            queue_range_anchor = None
            return "break"

        clicked_col = queue_list.identify_column(event.x)
        if clicked_col == "#1":
            toggle_hold_job(clicked)
            queue_drag_index = None
            queue_drag_moved = False
            queue_drag_allowed = False
            queue_range_selecting = False
            queue_range_anchor = None
            return "break"

        if shift_pressed:
            anchor = queue_selection_anchor
            if anchor is None:
                existing = selected_queue_indices()
                anchor = existing[0] if existing else clicked
            start = min(anchor, clicked)
            end = max(anchor, clicked)
            set_queue_selection_indices(list(range(start, end + 1)), anchor_index=anchor)
        elif ctrl_pressed:
            current = set(selected_queue_indices())
            if clicked in current:
                current.remove(clicked)
            else:
                current.add(clicked)
            set_queue_selection_indices(sorted(current), anchor_index=clicked)
        else:
            set_queue_selection(clicked)

        update_queue_multi_action_state()

        can_reorder_drag = (not shift_pressed) and (not ctrl_pressed) and clicked_col == "#0" and _is_drag_handle_hotspot(clicked_item, int(event.x), int(event.y))
        queue_drag_allowed = can_reorder_drag
        queue_drag_index = clicked if queue_drag_allowed else None
        queue_drag_moved = False

        queue_range_selecting = (not shift_pressed) and (not ctrl_pressed) and (clicked_col == "#3")
        queue_range_anchor = clicked if queue_range_selecting else None
        return "break"

    def on_queue_motion(event: tk.Event) -> None:
        nonlocal queue_drag_index, queue_drag_moved, queue_drag_allowed
        nonlocal queue_range_selecting, queue_range_anchor
        if queue_range_selecting:
            if queue_range_anchor is None:
                return
            target_item = queue_list.identify_row(event.y)
            if not target_item:
                return
            try:
                target = int(target_item)
            except ValueError:
                return
            if target < 0 or target >= len(job_queue):
                return
            start = min(queue_range_anchor, target)
            end = max(queue_range_anchor, target)
            set_queue_selection_indices(list(range(start, end + 1)), anchor_index=queue_range_anchor)
            update_queue_multi_action_state()
            return

        if not queue_drag_allowed:
            return
        if queue_drag_index is None:
            return
        if len(job_queue) <= 1:
            return
        target_item = queue_list.identify_row(event.y)
        if not target_item:
            return
        try:
            target = int(target_item)
        except ValueError:
            return
        if target < 0 or target >= len(job_queue) or target == queue_drag_index:
            return
        job_queue.insert(target, job_queue.pop(queue_drag_index))
        queue_drag_index = target
        queue_drag_moved = True
        refresh_job_queue_list()
        set_queue_selection(target)

    def on_queue_release(_event: tk.Event) -> None:
        nonlocal queue_drag_index, queue_drag_moved, queue_drag_allowed
        nonlocal queue_range_selecting, queue_range_anchor
        if queue_drag_moved:
            save_job_order()
            update_start_button_state()
        queue_drag_index = None
        queue_drag_moved = False
        queue_drag_allowed = False
        queue_range_selecting = False
        queue_range_anchor = None

    def open_create_job_dialog(existing_job: dict[str, str] | None = None) -> None:
        from .ui.windows import create_job_window
        dependencies = {
            "DEFAULT_CAPTION_KEYWORD_KEY": app_settings.DEFAULT_CAPTION_KEYWORD_KEY,
            "DEFAULT_LEARNING_RATE": DEFAULT_LEARNING_RATE,
            "DEFAULT_NETWORK_ALPHA": DEFAULT_NETWORK_ALPHA,
            "DEFAULT_NETWORK_DIM": DEFAULT_NETWORK_DIM,
            "DEFAULT_PRODIGY_OPTIMIZER_ARGS": DEFAULT_PRODIGY_OPTIMIZER_ARGS,
            "DEFAULT_RESOLUTION": DEFAULT_RESOLUTION,
            "DEFAULT_SAVE_EVERY_N_STEPS": DEFAULT_SAVE_EVERY_N_STEPS,
            "DEFAULT_TRAIN_STEPS": DEFAULT_TRAIN_STEPS,
            "DOWNLOAD_MODEL_DISPLAY_NAMES": DOWNLOAD_MODEL_DISPLAY_NAMES,
            "DOWNLOAD_MODEL_FAMILIES": DOWNLOAD_MODEL_FAMILIES,
            "ENABLE_COMPILE_OPTIMIZATIONS_KEY": app_settings.ENABLE_COMPILE_OPTIMIZATIONS_KEY,
            "ENABLE_CUDA_ALLOW_TF32_KEY": app_settings.ENABLE_CUDA_ALLOW_TF32_KEY,
            "ENABLE_CUDA_CUDNN_BENCHMARK_KEY": app_settings.ENABLE_CUDA_CUDNN_BENCHMARK_KEY,
            "ENABLE_FP8_DIT_KEY": app_settings.ENABLE_FP8_DIT_KEY,
            "ENABLE_GRADIENT_CHECKPOINTING_CPU_OFFLOAD_KEY": app_settings.ENABLE_GRADIENT_CHECKPOINTING_CPU_OFFLOAD_KEY,
            "KLEIN_DIT_KEY": app_settings.KLEIN_DIT_KEY,
            "JOB_NAME_EQUIVALENCE_BY_MODEL": DOWNLOAD_JOB_NAME_EQUIVALENCE_BY_MODEL,
            "MODEL_PATHS_KEY": app_settings.MODEL_PATHS_KEY,
            "OPTIMIZER_TYPE_CHOICES": OPTIMIZER_TYPE_CHOICES,
            "PREFERRED_PRESETS_BY_FAMILY_KEY": app_settings.PREFERRED_PRESETS_BY_FAMILY_KEY,
            "RESOLUTION_CHOICES": RESOLUTION_CHOICES,
            "TRAIN_AUTO_CLEANUP_STATES_KEY": app_settings.TRAIN_AUTO_CLEANUP_STATES_KEY,
            "TRAIN_DIM_ALPHA_CHOICES": TRAIN_DIM_ALPHA_CHOICES,
            "TRAIN_ENABLE_LOGGING_KEY": app_settings.TRAIN_ENABLE_LOGGING_KEY,
            "TRAIN_LOG_TRACKER_NAME_KEY": app_settings.TRAIN_LOG_TRACKER_NAME_KEY,
            "TRAIN_SAVE_EVERY_N_STEPS_KEY": app_settings.TRAIN_SAVE_EVERY_N_STEPS_KEY,
            "TRAIN_STREAM_TO_LOGGER_KEY": app_settings.TRAIN_STREAM_TO_LOGGER_KEY,
            "apply_card_style": apply_card_style,
            "attach_hover_tooltip": attach_hover_tooltip,
            "backend_is_valid": backend_is_valid,
            "backend_kind_for_model": backend_kind_for_model,
            "bg_panel": bg_panel,
            "bool_to_flag": bool_to_flag,
            "card_frame_by_name": card_frame_by_name,
            "center_window": center_window,
            "configured_backend_dirs": configured_backend_dirs,
            "dataset_image_files": dataset_image_files,
            "datasets_root_dir": datasets_root_dir,
            "detect_job_element_base_mismatch": detect_job_element_base_mismatch,
            "detect_job_status": detect_job_status,
            "ensure_training_job_structure": ensure_training_job_structure,
            "filedialog": filedialog,
            "flag_to_bool": flag_to_bool,
            "get_positive_int_setting": get_positive_int_setting,
            "is_truthy": is_truthy,
            "is_valid_folder_name": is_valid_folder_name,
            "job_preset_file_path": job_preset_file_path,
            "job_queue": job_queue,
            "load_job_presets_from_disk": load_job_presets_from_disk,
            "load_job_queue_from_disk": load_job_queue_from_disk,
            "log": log,
            "refresh_job_queue_list": refresh_job_queue_list,
            "rename_job_elements_to_training_name": rename_job_elements_to_training_name,
            "root": root,
            "save_job_order": save_job_order,
            "save_job_preset_to_disk": save_job_preset_to_disk,
            "save_job_to_disk": save_job_to_disk,
            "ensure_job_training_args_toml": ensure_job_training_args_toml,
            "scan_training_folders": scan_training_folders,
            "selected_dataset_names": selected_dataset_names,
            "set_dark_title_bar": set_dark_title_bar,
            "settings_state": settings_state,
            "training_job_dir_path": training_job_dir_path,
            "unique_job_name": unique_job_name,
            "update_start_button_state": update_start_button_state,
            "vars_by_name": vars_by_name,
            "messagebox": messagebox,
            "simpledialog": simpledialog,
            "tk": tk,
            "ttk": ttk,
            "json": json,
            "Path": Path,
            "shutil": shutil,
        }
        return create_job_window.CreateJobWindow(**dependencies).open(existing_job)

    def first_image_path(dataset_name: str) -> Path | None:
        cached = first_image_cache.get(dataset_name)
        if dataset_name in first_image_cache:
            return cached

        image_candidates = dataset_image_files(datasets_root_dir(), dataset_name)
        chosen = image_candidates[0] if image_candidates else None
        first_image_cache[dataset_name] = chosen
        return chosen

    def dataset_audio_count(dataset_name: str) -> int:
        cached = audio_count_cache.get(dataset_name)
        if cached is not None:
            return cached
        count = len(dataset_audio_files(datasets_root_dir(), dataset_name))
        audio_count_cache[dataset_name] = count
        return count

    def dataset_video_count(dataset_name: str) -> int:
        cached = video_count_cache.get(dataset_name)
        if cached is not None:
            return cached
        count = len(dataset_video_files(datasets_root_dir(), dataset_name))
        video_count_cache[dataset_name] = count
        return count

    def make_thumbnail(
        image_path: Path | None,
        run_state: str,
        thumb_px: int,
        has_audio: bool = False,
    ) -> ImageTk.PhotoImage:
        thumb_size = (thumb_px, thumb_px)
        cache_path = "__none__"
        cache_mtime_ns = 0
        if image_path is not None:
            cache_path = str(image_path)
            try:
                cache_mtime_ns = image_path.stat().st_mtime_ns
            except OSError:
                cache_mtime_ns = 0

        cache_audio_tag = "1" if has_audio else "0"
        cache_key = (cache_path, f"{run_state}:{cache_audio_tag}", thumb_px, cache_mtime_ns)
        cached_thumb = thumbnail_cache.get(cache_key)
        if cached_thumb is not None:
            return cached_thumb

        if image_path is None:
            image = Image.new("RGB", thumb_size, color="#3a3a3a")
            if has_audio:
                # Show a simple waveform placeholder for audio-only datasets.
                draw = ImageDraw.Draw(image)
                mid_y = thumb_px // 2
                margin = max(4, thumb_px // 14)
                bar_width = max(1, thumb_px // 34)
                spacing = max(2, thumb_px // 18)
                heights = [0.20, 0.38, 0.55, 0.32, 0.74, 0.46, 0.62, 0.28]
                x = margin
                idx = 0
                while x < thumb_px - margin:
                    amp = int((thumb_px * heights[idx % len(heights)]) * 0.5)
                    draw.rectangle(
                        (x, mid_y - amp, x + bar_width, mid_y + amp),
                        fill=(118, 204, 255),
                    )
                    x += spacing
                    idx += 1
                if thumb_px >= 72:
                    draw.text((margin, thumb_px - margin - 14), "AUDIO", fill=(198, 233, 255))
        else:
            try:
                image = Image.open(image_path).convert("RGB")
                src_w, src_h = image.size
                dst_w, dst_h = thumb_size

                # Fill the entire thumbnail area and center-crop any overflow.
                scale = max(dst_w / src_w, dst_h / src_h)
                resized_w = max(1, int(round(src_w * scale)))
                resized_h = max(1, int(round(src_h * scale)))
                image = image.resize((resized_w, resized_h), Image.Resampling.LANCZOS)

                crop_x = max(0, (resized_w - dst_w) // 2)
                crop_y = max(0, (resized_h - dst_h) // 2)
                image = image.crop((crop_x, crop_y, crop_x + dst_w, crop_y + dst_h))
            except Exception:
                image = Image.new("RGB", thumb_size, color="#3a3a3a")

        if run_state == "done":
            ghost_overlay = Image.new("RGB", thumb_size, color="#141414")
            image = Image.blend(image, ghost_overlay, alpha=0.45)

        # Add a true 50% white border around every thumbnail.
        image_rgba = image.convert("RGBA")
        border_overlay = Image.new("RGBA", thumb_size, (0, 0, 0, 0))
        border_draw = ImageDraw.Draw(border_overlay)
        border_draw.rectangle(
            (0, 0, thumb_size[0] - 1, thumb_size[1] - 1),
            outline=(255, 255, 255, 128),
            width=1,
        )
        image = Image.alpha_composite(image_rgba, border_overlay).convert("RGB")

        # Composite badge icons directly onto the image so alpha works correctly.
        badge_size = max(18, thumb_px // 8)
        badge_margin = 6
        icons_dir = Path(__file__).resolve().parent / "icons"

        def _load_badge_pil(icon_name: str) -> Image.Image | None:
            p = icons_dir / f"{icon_name}.png"
            if not p.exists():
                return None
            try:
                img = Image.open(p).convert("RGBA")
                if img.size != (badge_size, badge_size):
                    img = img.resize((badge_size, badge_size), Image.Resampling.LANCZOS)
                return img
            except Exception:
                return None

        image = image.convert("RGBA")
        if run_state == "done":
            badge = _load_badge_pil("ok")
            if badge is not None:
                image.paste(badge, (thumb_px - badge_margin - badge_size, badge_margin), badge)

        photo = ImageTk.PhotoImage(image, master=root)
        thumbnail_cache[cache_key] = photo
        return photo

    def toggle_dataset(name: str) -> None:
        if run_state_by_name.get(name) == "done":
            return
        vars_by_name[name].set(not vars_by_name[name].get())
        apply_card_style(name)
        update_dataset_select_toggle_state()

    def apply_card_style(name: str) -> None:
        card = card_frame_by_name.get(name)
        if card is None:
            return
        if drag_dataset_name == name:
            card.configure(style="DragSourceCard.TFrame")
            return
        if drag_hover_dataset_name == name:
            card.configure(style="DropTargetCard.TFrame")
            return
        run_state = run_state_by_name.get(name, "pending")
        if run_state == "done":
            card.configure(style="DoneCard.TFrame")
            return
        selected = vars_by_name.get(name).get() if name in vars_by_name else False
        card.configure(style=("SelectedCard.TFrame" if selected else "Card.TFrame"))

    def on_card_press(name: str) -> None:
        nonlocal drag_dataset_name, drag_hover_dataset_name, drag_moved, drag_start_x, drag_start_y
        drag_dataset_name = name
        drag_hover_dataset_name = None
        drag_moved = False
        drag_start_x = root.winfo_pointerx()
        drag_start_y = root.winfo_pointery()

    def on_card_motion() -> None:
        # Dataset drag reorder is intentionally disabled; queue supports drag ordering.
        return

    def dataset_name_from_widget(widget: tk.Misc | None) -> str | None:
        current: tk.Misc | None = widget
        while current is not None:
            for dataset_name, card_widget in card_frame_by_name.items():
                if current == card_widget:
                    return dataset_name
            parent_name = current.winfo_parent()
            if not parent_name:
                break
            try:
                current = current.nametowidget(parent_name)
            except Exception:
                break
        return None

    def on_card_release(target_name: str) -> str:
        nonlocal drag_dataset_name, drag_hover_dataset_name, drag_moved, drag_start_x, drag_start_y
        nonlocal last_card_click_name, last_card_click_time
        if drag_dataset_name is None:
            return "break"

        source_name = drag_dataset_name
        hovered_name = drag_hover_dataset_name
        moved = drag_moved
        drag_dataset_name = None
        drag_hover_dataset_name = None
        drag_moved = False
        drag_start_x = None
        drag_start_y = None
        hide_drag_preview()
        apply_card_style(source_name)
        if hovered_name is not None:
            apply_card_style(hovered_name)

        if moved:
            return "break"

        # Manual double-click detection: sub-widgets differ per click, so Tk's
        # per-widget <Double-Button-1> tracking can miss it. Track name+time instead.
        now = time.monotonic()
        is_double_click = (
            last_card_click_name == source_name
            and (now - last_card_click_time) <= 0.4
        )
        last_card_click_name = None if is_double_click else source_name
        last_card_click_time = 0.0 if is_double_click else now

        if is_double_click:
            open_edit_dataset_dialog(source_name)
            return "break"

        toggle_dataset(source_name)
        apply_card_style(source_name)
        update_start_button_state()
        return "break"

    def show_drag_preview(name: str) -> None:
        nonlocal drag_preview, drag_preview_photo
        hide_drag_preview()

        thumb = card_thumb_by_name.get(name)
        if thumb is None:
            return

        drag_preview = tk.Toplevel(root)
        drag_preview.overrideredirect(True)
        try:
            drag_preview.attributes("-topmost", True)
            drag_preview.attributes("-alpha", 0.85)
        except Exception:
            pass
        drag_preview.configure(bg="#1d1d1d")

        drag_preview_photo = thumb
        preview_frame = tk.Frame(drag_preview, bg="#2a2a2a", bd=1, relief="solid")
        preview_frame.pack(padx=0, pady=0)
        preview_image = tk.Label(preview_frame, image=drag_preview_photo, bg="#2a2a2a", bd=0)
        preview_image.pack(padx=4, pady=(4, 2))
        preview_text = tk.Label(preview_frame, text=name, fg="#e6e6e6", bg="#2a2a2a")
        preview_text.pack(padx=4, pady=(0, 4))
        move_drag_preview()

    def move_drag_preview() -> None:
        if drag_preview is None:
            return
        x = root.winfo_pointerx() + 14
        y = root.winfo_pointery() + 14
        drag_preview.geometry(f"+{x}+{y}")

    def hide_drag_preview() -> None:
        nonlocal drag_preview, drag_preview_photo
        if drag_preview is not None:
            try:
                drag_preview.destroy()
            except Exception:
                pass
        drag_preview = None
        drag_preview_photo = None

    def rebuild_folder_list(force: bool = False) -> None:
        nonlocal dataset_order
        selected_before = {name for name, var in vars_by_name.items() if var.get()}

        if force:
            first_image_cache.clear()
            audio_count_cache.clear()
            video_count_cache.clear()
            thumbnail_cache.clear()
            checkpoint_cache.clear()

        for widget in card_widgets:
            widget.destroy()
        card_widgets.clear()
        vars_by_name.clear()
        run_state_by_name.clear()
        card_frame_by_name.clear()
        card_thumb_by_name.clear()

        ensure_datasets_root_dir()
        names = sorted(scan_training_folders(datasets_root_dir()), key=str.casefold)
        dataset_order = list(names)
        stale_names = [name for name in list(first_image_cache.keys()) if name not in names]
        for stale_name in stale_names:
            first_image_cache.pop(stale_name, None)
            audio_count_cache.pop(stale_name, None)
            video_count_cache.pop(stale_name, None)
            checkpoint_cache.pop(stale_name, None)

        if not names:
            empty_label = ttk.Label(inner, text="No datasets found.")
            empty_label.grid(row=0, column=0, sticky="w")
            card_widgets.append(empty_label)
            update_dataset_select_toggle_state()
            update_start_button_state()
            return

        gap = 8
        card_width = 172
        thumb_px = 152
        card_height = 212
        columns = 4

        for col in range(max(1, len(names))):
            inner.columnconfigure(col, minsize=0, weight=0)
        for col in range(columns):
            inner.columnconfigure(col, minsize=card_width + gap, weight=0)

        for idx, name in enumerate(names):
            train_state = "pending"
            run_state_by_name[name] = train_state

            var = tk.BooleanVar(value=(name in selected_before))
            vars_by_name[name] = var

            card_style = "DoneCard.TFrame" if train_state == "done" else ("SelectedCard.TFrame" if var.get() else "Card.TFrame")
            card = ttk.Frame(inner, padding=6, style=card_style, width=card_width, height=card_height)
            grid_row = idx // columns
            grid_col = idx % columns
            card.grid(row=grid_row, column=grid_col, sticky="nw", padx=4, pady=4)
            card.grid_propagate(False)
            card.columnconfigure(0, weight=1)
            card_frame_by_name[name] = card

            image_path = first_image_path(name)
            audio_count = dataset_audio_count(name)
            video_count = dataset_video_count(name)
            thumb = make_thumbnail(image_path, train_state, thumb_px, has_audio=(audio_count > 0))
            card_thumb_by_name[name] = thumb

            title_style = "DoneCardTitle.TLabel" if train_state == "done" else "CardTitle.TLabel"
            meta_style = "DoneCardMeta.TLabel" if train_state == "done" else "CardMeta.TLabel"

            image_label = ttk.Label(card, image=thumb, style=title_style, anchor="center")
            image_label.grid(row=0, column=0, sticky="n")

            title_label = ttk.Label(card, text=name, style=title_style, anchor="center")
            title_label.grid(row=1, column=0, sticky="ew", pady=(6, 0))
            image_count = len(dataset_image_files(datasets_root_dir(), name))
            if video_count > 0 and audio_count > 0:
                status_text = f"{video_count} VID / {audio_count} AUD"
            elif video_count > 0:
                status_text = f"{video_count} VID"
            elif image_count > 0 and audio_count > 0:
                status_text = f"{image_count} IMG / {audio_count} CLIP"
            elif audio_count > 0:
                status_text = f"{audio_count} CLIP"
            else:
                status_text = f"{image_count} IMG"
            status_label = ttk.Label(card, text=status_text, style=meta_style, anchor="center")
            status_label.grid(row=2, column=0, sticky="ew", pady=(2, 8))

            click_targets: list[tk.Widget] = [card, image_label, title_label, status_label]

            for clickable in click_targets:
                clickable.bind("<ButtonPress-1>", lambda _e, n=name: on_card_press(n))
                clickable.bind("<B1-Motion>", lambda _e: on_card_motion())
                clickable.bind("<ButtonRelease-1>", lambda _e, n=name: on_card_release(n))
                clickable.bind("<Button-3>", lambda e, n=name: show_thumbnail_context_menu(e, n))

            card_widgets.append(card)

        update_start_button_state()
        update_dataset_select_toggle_state()

    def request_relayout(canvas_width: int | None = None) -> None:
        nonlocal resize_after_id, last_canvas_width
        width = canvas_width if canvas_width is not None else canvas.winfo_width()
        if width <= 1:
            return
        if width == last_canvas_width:
            return
        last_canvas_width = width

        if resize_after_id is not None:
            root.after_cancel(resize_after_id)
        resize_after_id = root.after(120, rebuild_folder_list)

    def is_widget_in_dataset_panel(widget: tk.Misc | None) -> bool:
        current: tk.Misc | None = widget
        while current is not None:
            if current == list_container:
                return True
            parent_name = current.winfo_parent()
            if not parent_name:
                break
            try:
                current = current.nametowidget(parent_name)
            except Exception:
                break
        return False

    def is_dataset_panel_scrollable() -> bool:
        first, last = canvas.yview()
        return first > 0.0 or last < 0.999

    def _get_hovered_widget() -> tk.Misc | None:
        try:
            return root.winfo_containing(root.winfo_pointerx(), root.winfo_pointery())
        except KeyError:
            return None

    def on_mousewheel(event: tk.Event) -> str | None:
        hovered = _get_hovered_widget()
        if not is_widget_in_dataset_panel(hovered):
            return None
        if not is_dataset_panel_scrollable():
            return "break"
        delta = int(-event.delta / 120)
        if delta == 0:
            delta = -1 if event.delta > 0 else 1
        canvas.yview_scroll(delta, "units")
        return "break"

    def on_mousewheel_linux_up(_event: tk.Event) -> str | None:
        hovered = _get_hovered_widget()
        if not is_widget_in_dataset_panel(hovered):
            return None
        if not is_dataset_panel_scrollable():
            return "break"
        canvas.yview_scroll(-1, "units")
        return "break"

    def on_mousewheel_linux_down(_event: tk.Event) -> str | None:
        hovered = _get_hovered_widget()
        if not is_widget_in_dataset_panel(hovered):
            return None
        if not is_dataset_panel_scrollable():
            return "break"
        canvas.yview_scroll(1, "units")
        return "break"

    root.bind_all("<MouseWheel>", on_mousewheel)
    root.bind_all("<Button-4>", on_mousewheel_linux_up)
    root.bind_all("<Button-5>", on_mousewheel_linux_down)

    def update_queue_border_state() -> None:
        if queue_play_mode:
            border_color = "#2ea95a"
            border_pad = 2
        else:
            border_color = "#2a4a72"
            border_pad = 1

        queue_table_border.configure(bg=border_color)
        queue_list.grid_configure(padx=border_pad, pady=border_pad)
        queue_scroll.grid_configure(pady=border_pad, padx=(0, border_pad))

    def update_start_button_state() -> None:
        if queue_play_mode:
            if run_in_progress and run_cancel_event is not None and run_cancel_event.is_set():
                run_button.configure(text="Stopping", style="StartInProgress.TButton")
            else:
                run_button.configure(text="Pause", style="StartEnabled.TButton")
            run_button.state(["!disabled"])
            update_queue_border_state()
            return

        run_button.configure(text="Start", style="StartPlay.TButton")
        run_button.state(["!disabled"])
        update_queue_border_state()

    def run_queue() -> None:
        nonlocal run_in_progress, run_cancel_event, queue_play_mode, queue_worker_thread

        if queue_play_mode:
            if run_in_progress and run_cancel_event is not None and not run_cancel_event.is_set():
                should_cancel = messagebox.askyesno(
                    "Stop Current Job",
                    "Queue is running. Stop the current job now and switch queue to paused mode?",
                    parent=root,
                )
                if should_cancel:
                    run_cancel_event.set()
                    log("Cancellation requested. Queue will pause after current stop completes.")
            queue_play_mode = False
            update_start_button_state()
            return

        queue_play_mode = True
        update_start_button_state()

        if queue_worker_thread is not None and queue_worker_thread.is_alive():
            return

        model_error_popup_shown = False

        def notify_job_failure_popup(job_name: str, details: str = "") -> None:
            message = f"Job '{job_name}' failed.\n\nSee queue log for full details."

            def show_failure_popup() -> None:
                if not root.winfo_exists():
                    return
                try:
                    root.bell()
                except Exception:
                    pass
                messagebox.showerror("Job Failed", message, parent=root)

            root.after(0, show_failure_popup)

        def log_status(message: str) -> None:
            # Mirror key lifecycle status lines to both the UI log and parent console.
            log(message)
            try:
                print(message, flush=True)
            except Exception:
                pass

        def friendly_model_config_error(details: str) -> tuple[str, str] | None:
            text = (details or "").strip()
            lowered = text.lower()

            if "memoryerror" in lowered or "out of memory" in lowered:
                return (
                    "Text Encoder Load Failed",
                    "Failed to load Klein Text Encoder due to insufficient memory or a corrupted checkpoint shard.\n\n"
                    "This can also happen if this Musubi build is given a .safetensors.index.json path instead of a shard file.\n\n"
                    "Verify Klein > Text Encoder is correct, and if needed reduce memory pressure before running again.\n"
                    "Tip: close other GPU/RAM-heavy apps and retry.",
                )

            if (
                "klein text encoder" in lowered
                or "model.embed_tokens.weight" in lowered
                or "flux_2_cache_text_encoder_outputs.py" in lowered
            ):
                return (
                    "Invalid Text Encoder",
                    "Selected Klein Text Encoder is invalid or incompatible.\n\n"
                    "Open Settings and set Klein > Text Encoder to the correct file, typically:\n"
                    "Models/klein/text_encoder/model.safetensors.index.json"
                )

            if "klein vae" in lowered or "flux_2_cache_latents.py" in lowered:
                return (
                    "Invalid VAE",
                    "Selected Klein VAE is invalid or incompatible.\n\n"
                    "Open Settings and verify Klein > VAE points to the correct Klein VAE checkpoint."
                )

            if "training launch failed due to invalid or incompatible klein model files" in lowered or "klein model" in lowered:
                return (
                    "Invalid Model Configuration",
                    "Selected Klein model files are invalid or incompatible.\n\n"
                    "Open Settings and verify Klein > Model, VAE, and Text Encoder paths."
                )

            return None

        def refresh_ui_now_from_worker() -> None:
            done = threading.Event()

            def do_refresh() -> None:
                try:
                    if not root.winfo_exists():
                        return
                    rebuild_folder_list(force=True)
                    update_start_button_state()
                finally:
                    done.set()

            try:
                root.after(0, do_refresh)
            except Exception:
                return
            done.wait(timeout=10)

        def background_train() -> None:
            nonlocal model_error_popup_shown, run_in_progress, run_cancel_event, queue_play_mode
            try:
                log("")
                log("Queue play mode enabled.")
                failed_jobs: list[str] = []
                while queue_play_mode and root.winfo_exists():
                    runnable_indices = [
                        idx
                        for idx, job in enumerate(job_queue)
                        if (not flag_to_bool(job.get("hold", "0")))
                        and job.get("status", "queued") in {"queued", "resume"}
                    ]

                    if not runnable_indices:
                        non_held_jobs = [
                            job for job in job_queue
                            if not flag_to_bool(job.get("hold", "0"))
                        ]
                        all_non_held_done = bool(non_held_jobs) and all(
                            detect_job_status(job) == "done" for job in non_held_jobs
                        )

                        run_in_progress = False
                        run_cancel_event = None
                        if all_non_held_done:
                            queue_play_mode = False
                            log_status("Queue complete. All runnable jobs are done.")
                        root.after(0, update_start_button_state)
                        if all_non_held_done:
                            break
                        time.sleep(0.3)
                        continue

                    queue_index = runnable_indices[0]
                    queued_job = job_queue[queue_index]
                    queued_model_name = queued_job.get("model", "klein-base-9b") or "klein-base-9b"
                    queued_runtime_config = runtime_config_for_model(settings_state, queued_model_name) or runtime_config

                    missing = _missing_model_components_for_launch(settings_state, queued_model_name)
                    if queued_runtime_config is None or missing:
                        if queued_runtime_config is None and not missing:
                            missing = [label for _component, label in _required_model_components_for_launch(queued_model_name)]

                        queue_play_mode = False

                        def show_missing_model_error() -> None:
                            if not root.winfo_exists():
                                return
                            messagebox.showerror(
                                "Model paths not configured",
                                "The following model paths are not set:\n\n"
                                + "\n".join(f"  \u2022 {m}" for m in missing)
                                + "\n\nOpen Settings and configure the paths before starting training.",
                                parent=root,
                            )
                            update_start_button_state()

                        root.after(0, show_missing_model_error)
                        break

                    run_cancel_event = threading.Event()
                    run_in_progress = True
                    root.after(0, update_start_button_state)

                    job = job_queue[queue_index]
                    job_name = job.get("job_name", f"job_{queue_index + 1}")
                    dataset_name = job.get("dataset_name", "")
                    job_error_details = ""

                    # Set running status immediately in the worker thread so this job cannot be reselected
                    # by the next queue scan before UI callbacks are processed.
                    job_queue[queue_index]["status"] = "running"
                    save_job_to_disk(job_queue[queue_index])
                    root.after(0, refresh_job_queue_list)

                    model_name = job.get("model", "klein-base-9b") or "klein-base-9b"
                    job_run_fn = _run_job_for_model(model_name)
                    if job_run_fn is None:
                        job_error_details = f"Unsupported model '{model_name}' for job {job_name}."
                        log(f"[Queue] {job_error_details}")
                        exit_code = JOB_EXIT_FAILED
                    else:
                        job_runtime_config = runtime_config_for_model(settings_state, model_name) or runtime_config
                        training_name = job.get("training_name", "").strip() or job_name
                        dataset_source_name = job.get("dataset_name", "").strip()
                        resolution_value = get_positive_int_setting(job, "resolution", DEFAULT_RESOLUTION, minimum=64)
                        batch_size_value = max(1, int(job.get("batch_size", "1") or "1"))
                        raw_job_datasets = job.get("datasets_json", "")
                        if raw_job_datasets:
                            try:
                                runner_datasets: list[dict] = json.loads(raw_job_datasets)
                            except Exception:
                                runner_datasets = [{"name": dataset_source_name, "num_repeats": 1}]
                        else:
                            runner_datasets = [{"name": dataset_source_name, "num_repeats": 1}]
                        try:
                            _training_dir, output_dir, captions_added = ensure_training_job_structure(
                                training_name=training_name,
                                datasets=runner_datasets,
                                resolution=resolution_value,
                                batch_size=batch_size_value,
                                default_caption_keyword=settings_state.get(app_settings.DEFAULT_CAPTION_KEYWORD_KEY, ""),
                                model_name=model_name,
                                create_missing_captions=True,
                            )
                            if captions_added > 0:
                                ds_label = ", ".join(d["name"] for d in runner_datasets)
                                log(f"[Queue] Added {captions_added} missing caption file(s) for dataset(s): {ds_label}.")
                        except Exception as exc:
                            job_error_details = f"Job setup failed for {job_name}: {exc}"
                            log(f"[Queue] {job_error_details}")
                            exit_code = 1
                            output_dir = Path(job.get("output_dir", str(training_job_dir_path(training_name) / "output"))).expanduser()
                        else:
                            job["training_name"] = training_name
                            job["training_dir"] = str(training_job_dir_path(training_name))
                            job["output_dir"] = str(output_dir)
                            save_job_to_disk(job)

                            def capture_job_error(message: str) -> None:
                                nonlocal job_error_details
                                job_error_details = message

                            run_job_kwargs = {
                                "dataset_name": training_name,
                                # Keep checkpoint/state naming stable across edits so resume detection
                                # always matches existing artifacts in output_dir.
                                "output_name": training_name,
                                "output_dir": output_dir,
                                "default_caption_keyword": settings_state.get(app_settings.DEFAULT_CAPTION_KEYWORD_KEY, ""),
                                "resolution": resolution_value,
                                "network_dim": get_positive_int_setting(job, "network_dim", DEFAULT_NETWORK_DIM),
                                "network_alpha": get_positive_int_setting(job, "network_alpha", DEFAULT_NETWORK_ALPHA),
                                "network_type": str(job.get("network_type", "lora") or "lora"),
                                "lokr_factor": parse_lokr_factor(job.get("lokr_factor", "-1")),
                                "optimizer_type": job.get("optimizer_type", "prodigy"),
                                "optimizer_args": str(job.get("optimizer_args", "") or ""),
                                "learning_rate": job.get("learning_rate", DEFAULT_LEARNING_RATE),
                                "train_steps": get_positive_int_setting(job, "train_steps", DEFAULT_TRAIN_STEPS),
                                "save_every_n_steps": get_positive_int_setting(job, "save_every_n_steps", DEFAULT_SAVE_EVERY_N_STEPS, minimum=1),
                                "enable_compile_optimizations": flag_to_bool(job.get("enable_compile", "0")),
                                "enable_cuda_allow_tf32": flag_to_bool(job.get("enable_tf32", "1")),
                                "enable_cuda_cudnn_benchmark": flag_to_bool(job.get("enable_cudnn", "1")),
                                "enable_fp8_dit": flag_to_bool(job.get("enable_fp8", "0")),
                                "enable_gradient_checkpointing_cpu_offload": flag_to_bool(job.get("enable_gc", "0")),
                                "enable_training_logging": is_truthy(settings_state.get(app_settings.TRAIN_ENABLE_LOGGING_KEY), default=True),
                                "training_log_backend": get_train_log_backend_setting(settings_state),
                                "training_log_tracker_name": settings_state.get(app_settings.TRAIN_LOG_TRACKER_NAME_KEY, "").strip(),
                                "stream_training_output": is_truthy(settings_state.get(app_settings.TRAIN_STREAM_TO_LOGGER_KEY), default=False),
                                "auto_cleanup_states": is_truthy(settings_state.get(app_settings.TRAIN_AUTO_CLEANUP_STATES_KEY), default=True),
                                "logger": log,
                                "do_prep_dataset": True,
                                "do_cache_latents": True,
                                "do_cache_text": True,
                                "do_train": True,
                                "cancel_requested": (lambda: run_cancel_event is not None and run_cancel_event.is_set()),
                                "on_error": capture_job_error,
                            }
                            _raw_data_loader_workers = str(job.get("max_data_loader_n_workers", "") or "").strip()
                            if _raw_data_loader_workers:
                                try:
                                    parsed_data_loader_workers = int(_raw_data_loader_workers)
                                except ValueError:
                                    parsed_data_loader_workers = 0
                                if parsed_data_loader_workers > 0:
                                    run_job_kwargs["max_data_loader_n_workers"] = parsed_data_loader_workers
                            if job_run_fn is _run_job_ltx:
                                run_job_kwargs["ltx_mode"] = str(job.get("ltx_mode", "video"))
                                run_job_kwargs["ltx_gemma_load_in_4bit"] = flag_to_bool(job.get("ltx_gemma_load_in_4bit", "1"))
                                run_job_kwargs["lr_scheduler"] = str(job.get("lr_scheduler", "constant"))
                                run_job_kwargs["lr_warmup_steps"] = get_non_negative_int_setting(job, "lr_warmup_steps", 0)
                                run_job_kwargs["gradient_accumulation_steps"] = get_positive_int_setting(job, "gradient_accumulation_steps", 1, minimum=1)
                                run_job_kwargs["blocks_to_swap"] = get_non_negative_int_setting(job, "blocks_to_swap", 0)
                                run_job_kwargs["timestep_sampling"] = str(job.get("timestep_sampling", "sigma") or "sigma")
                                run_job_kwargs["ltx_lora_target_preset"] = str(job.get("ltx_lora_target_preset", "t2v") or "t2v")
                                try:
                                    run_job_kwargs["ltx_first_frame_conditioning_p"] = float(
                                        str(job.get("ltx_first_frame_conditioning_p", "0.1") or "0.1")
                                    )
                                except ValueError:
                                    run_job_kwargs["ltx_first_frame_conditioning_p"] = 0.1
                            elif job_run_fn is _run_job_krea2:
                                run_job_kwargs["enable_gradient_checkpointing"] = flag_to_bool(job.get("enable_grad_ckpt", "1"))
                                run_job_kwargs["masked_loss"] = flag_to_bool(job.get("masked_loss", "0"))
                                run_job_kwargs["krea2_normalize_mask_loss"] = flag_to_bool(job.get("krea2_normalize_mask_loss", "0"))
                                try:
                                    model_paths_payload = json.loads(settings_state.get(app_settings.MODEL_PATHS_KEY, "{}") or "{}")
                                except Exception:
                                    model_paths_payload = {}
                                krea2_model_paths = model_paths_payload.get("krea2", {}) if isinstance(model_paths_payload, dict) else {}
                                run_job_kwargs["blocks_to_swap"] = get_non_negative_int_setting(job, "blocks_to_swap", 0)
                                run_job_kwargs["timestep_sampling"] = str(job.get("timestep_sampling", "krea2_shift") or "krea2_shift")
                                run_job_kwargs["weighting_scheme"] = str(job.get("weighting_scheme", "none") or "none")
                                run_job_kwargs["discrete_flow_shift"] = str(job.get("discrete_flow_shift", "") or "")
                                sample_prompts_raw = str(job.get("krea2_sample_prompts", "") or "").strip()
                                if sample_prompts_raw:
                                    run_job_kwargs["sample_prompts_path"] = Path(sample_prompts_raw).expanduser()
                                sample_every_raw = str(job.get("krea2_sample_every_n_epochs", "") or "").strip()
                                if sample_every_raw:
                                    try:
                                        parsed_sample_every = int(sample_every_raw)
                                    except ValueError:
                                        parsed_sample_every = 0
                                    if parsed_sample_every > 0:
                                        run_job_kwargs["sample_every_n_epochs"] = parsed_sample_every
                                run_job_kwargs["sample_at_first"] = flag_to_bool(job.get("krea2_sample_at_first", "0"))
                                try:
                                    run_job_kwargs["guidance_scale"] = float(str(job.get("krea2_guidance_scale", "1.0") or "1.0"))
                                except ValueError:
                                    run_job_kwargs["guidance_scale"] = 1.0
                                turbo_mode = str(job.get("krea2_turbo_mode", "raw") or "raw").strip().lower()
                                if turbo_mode == "turbo_dit":
                                    turbo_dit_raw = str(krea2_model_paths.get("dit_turbo", "") or "").strip()
                                    if turbo_dit_raw:
                                        run_job_kwargs["turbo_dit_path"] = Path(turbo_dit_raw).expanduser()
                                    run_job_kwargs["turbo_dit_cache"] = flag_to_bool(job.get("krea2_turbo_dit_cache", "0"))
                                elif turbo_mode == "turbo_lora":
                                    turbo_lora_raw = str(job.get("krea2_turbo_lora_path", "") or "").strip()
                                    if turbo_lora_raw:
                                        run_job_kwargs["turbo_lora_path"] = Path(turbo_lora_raw).expanduser()
                                    try:
                                        run_job_kwargs["turbo_lora_multiplier"] = float(
                                            str(job.get("krea2_turbo_lora_multiplier", "1.0") or "1.0")
                                        )
                                    except ValueError:
                                        run_job_kwargs["turbo_lora_multiplier"] = 1.0
                            elif job_run_fn is _run_job_minimax:
                                run_job_kwargs.update({
                                    "minimax_guidance_loss": flag_to_bool(job.get("minimax_guidance_loss", "0")),
                                    "minimax_text_encoder_blocks_to_swap": int(job.get("minimax_text_encoder_blocks_to_swap", "0") or "0"),
                                    "minimax_block_swap_ring_size": int(job.get("minimax_block_swap_ring_size", "2") or "2"),
                                    "minimax_convrot_int8": flag_to_bool(job.get("minimax_convrot_int8", "0")),
                                    "minimax_prune_adaln": flag_to_bool(job.get("minimax_prune_adaln", "0")),
                                })
                                run_job_kwargs["lr_scheduler"] = str(job.get("lr_scheduler", "constant") or "constant")
                                run_job_kwargs["lr_warmup_steps"] = get_non_negative_int_setting(job, "lr_warmup_steps", 0)
                                run_job_kwargs["gradient_accumulation_steps"] = get_positive_int_setting(job, "gradient_accumulation_steps", 1, minimum=1)
                                try:
                                    model_paths_payload = json.loads(settings_state.get(app_settings.MODEL_PATHS_KEY, "{}") or "{}")
                                except Exception:
                                    model_paths_payload = {}
                                minimax_model_paths = model_paths_payload.get("minimax-h3", {}) if isinstance(model_paths_payload, dict) else {}
                                video_vae_raw = str(minimax_model_paths.get("video_vae", "") or "").strip()
                                audio_vae_raw = str(minimax_model_paths.get("audio_vae", "") or "").strip()
                                if video_vae_raw:
                                    run_job_kwargs["video_vae_path"] = Path(video_vae_raw).expanduser()
                                if audio_vae_raw:
                                    run_job_kwargs["audio_vae_path"] = Path(audio_vae_raw).expanduser()
                                run_job_kwargs["blocks_to_swap"] = get_non_negative_int_setting(job, "blocks_to_swap", 0)
                            elif job_run_fn is _run_job_sdxl:
                                run_job_kwargs["lr_scheduler"] = str(job.get("lr_scheduler", "constant") or "constant")
                                run_job_kwargs["lr_warmup_steps"] = get_non_negative_int_setting(job, "lr_warmup_steps", 0)
                                run_job_kwargs["gradient_accumulation_steps"] = get_positive_int_setting(job, "gradient_accumulation_steps", 1, minimum=1)
                                run_job_kwargs["unet_lr"] = str(job.get("sd_unet_lr", "") or "")
                                run_job_kwargs["text_encoder_lr"] = str(job.get("sd_text_encoder_lr", "") or "")
                                run_job_kwargs["enable_gradient_checkpointing"] = flag_to_bool(job.get("enable_grad_ckpt", "1"))
                            elif job_run_fn is _run_job_moss:
                                run_job_kwargs["lr_scheduler"] = str(job.get("lr_scheduler", "constant") or "constant")
                                run_job_kwargs["lr_warmup_steps"] = get_non_negative_int_setting(job, "lr_warmup_steps", 0)
                                run_job_kwargs["gradient_accumulation_steps"] = get_positive_int_setting(job, "gradient_accumulation_steps", 1, minimum=1)
                                run_job_kwargs["unet_lr"] = str(job.get("sd_unet_lr", "") or "")
                                run_job_kwargs["enable_gradient_checkpointing"] = flag_to_bool(job.get("enable_grad_ckpt", "1"))
                                run_job_kwargs["blocks_to_swap"] = get_non_negative_int_setting(job, "blocks_to_swap", 0)
                                run_job_kwargs.update(_moss_run_job_kwargs(job))

                            from .captioners import training_captioner_guard

                            log("[Queue] Unloading caption models before training.")
                            with training_captioner_guard():
                                exit_code = job_run_fn(job_runtime_config, **run_job_kwargs)

                            if (
                                exit_code != 0
                                and not (run_cancel_event is not None and run_cancel_event.is_set())
                                and not model_error_popup_shown
                            ):
                                popup_payload = friendly_model_config_error(job_error_details)
                                if popup_payload is not None:
                                    popup_title, popup_message = popup_payload
                                    model_error_popup_shown = True

                                    def show_model_error_popup() -> None:
                                        if root.winfo_exists():
                                            messagebox.showerror(popup_title, popup_message, parent=root)

                                    root.after(0, show_model_error_popup)

                    if exit_code == JOB_EXIT_SUCCESS:
                        next_status = "done"
                        clear_sd_scripts_npz_for_job(job_queue[queue_index], "completed")
                    elif exit_code == JOB_EXIT_CANCELLED:
                        next_status = "cancelled"
                        clear_sd_scripts_npz_for_job(job_queue[queue_index], "stopped")
                    else:
                        next_status = "failed"
                    job_queue[queue_index]["status"] = next_status
                    if next_status == "failed":
                        # Auto-hold failed jobs so they do not loop until user explicitly re-enables them.
                        job_queue[queue_index]["hold"] = "1"
                    save_job_to_disk(job_queue[queue_index])
                    root.after(0, refresh_job_queue_list)
                    root.after(0, update_start_button_state)

                    if exit_code == JOB_EXIT_SUCCESS:
                        log_status(f"[Train] Completed: {job_name}")
                    elif exit_code == JOB_EXIT_CANCELLED or (
                        run_cancel_event is not None and run_cancel_event.is_set()
                    ):
                        log_status(f"[Train] Stopped: {job_name}")
                    else:
                        failure_status = f"[Train] Failed: {job_name}"
                        failure_details = (job_error_details or "").strip()
                        if failure_details:
                            failure_headline = failure_details.splitlines()[0].strip()
                            if failure_headline:
                                failure_status = f"{failure_status} - {failure_headline}"
                        log_status(failure_status)
                        log_status(f"[Queue] Auto-paused failed job: {job_name}")

                    if (
                        exit_code not in {JOB_EXIT_SUCCESS, JOB_EXIT_CANCELLED}
                        and not (run_cancel_event is not None and run_cancel_event.is_set())
                    ):
                        details_text = (job_error_details or "").strip()
                        if details_text:
                            log(f"[Queue] Failure details for {job_name}:")
                            log(details_text)
                            # Mirror full details to the main console as well.
                            log_status(f"[Queue] Failure details for {job_name}:\n{details_text}")
                        else:
                            log_status(
                                f"[Queue] Failure details for {job_name}: (no extended details captured)"
                            )
                        notify_job_failure_popup(job_name, job_error_details)
                        log(
                            "[Queue] Tip: If this started after changing dataset repeats/resolution/model settings, "
                            "reset this job for a fresh run (right-click job -> Reset Job (Fresh Start))."
                        )
                        failed_jobs.append(job_name)

                    if not (run_cancel_event is not None and run_cancel_event.is_set()):
                        refresh_ui_now_from_worker()
                    run_in_progress = False
                    run_cancel_event = None
                    root.after(0, update_start_button_state)

                if failed_jobs:
                    log_status(f"Queue processed with failures: {', '.join(failed_jobs)}")
                if not queue_play_mode:
                    log_status("Queue paused.")
            except Exception as exc:
                log_status(f"Queue failed unexpectedly: {exc}")
                log(traceback.format_exc())

                def show_unexpected_queue_failure_popup() -> None:
                    if not root.winfo_exists():
                        return
                    try:
                        root.bell()
                    except Exception:
                        pass
                    messagebox.showerror(
                        "Queue Failed",
                        f"Queue failed unexpectedly:\n\n{exc}\n\nSee queue log for full traceback.",
                        parent=root,
                    )

                root.after(0, show_unexpected_queue_failure_popup)
            finally:
                def finish_ui() -> None:
                    nonlocal run_in_progress, run_cancel_event, queue_worker_thread
                    if not root.winfo_exists():
                        return
                    rebuild_folder_list(force=True)
                    run_in_progress = False
                    run_cancel_event = None
                    queue_worker_thread = None
                    refresh_job_queue_list()
                    update_start_button_state()

                root.after(0, finish_ui)

        queue_worker_thread = threading.Thread(target=background_train, daemon=True)
        queue_worker_thread.start()

    scan_button = ttk.Button(controls, text="↻", style="QueueAction.TButton", width=3, command=lambda: rebuild_folder_list(force=True))
    dataset_select_toggle_var = tk.StringVar(value="Select All")
    dataset_select_toggle_button = ttk.Button(
        controls,
        textvariable=dataset_select_toggle_var,
        style="QueueAction.TButton",
        command=toggle_dataset_select_all_none,
    )
    restore_datasets_button = ttk.Button(controls, text="Restore Datasets", command=open_restore_datasets_dialog)
    archive_datasets_button = ttk.Button(controls, text="Archive Datasets", command=archive_selected_datasets)
    create_dataset_button = ttk.Button(controls, text="Create Dataset", command=create_dataset)
    metrics_viewer_button = ttk.Button(controls, text="TensorBoard", command=open_metrics_viewer_dialog)
    _settings_icon_path = Path(__file__).resolve().parent / "icons" / "settings.png"
    _settings_icon_img: ImageTk.PhotoImage | None = None
    try:
        with Image.open(_settings_icon_path) as _img:
            _raw = _img.convert("RGBA").resize((18, 18), Image.LANCZOS)
        _settings_icon_img = ImageTk.PhotoImage(_raw, master=root)
    except Exception:
        pass
    settings_button = ttk.Button(controls, command=apply_settings_from_dialog)
    if _settings_icon_img is not None:
        try:
            settings_button.configure(image=_settings_icon_img, padding=(4, 2))
            settings_button._icon_ref = _settings_icon_img  # type: ignore[attr-defined]
        except Exception:
            settings_button.configure(text="Settings")
    else:
        settings_button.configure(text="Settings")
    create_job_large_button = ttk.Button(dataset_actions_bar, text="Create Job", command=open_create_job_dialog)
    run_button = ttk.Button(queue_actions_bar, text="▶ Play", command=run_queue, style="StartPlay.TButton")
    queue_reload_button = ttk.Button(
        queue_actions_bar,
        text="↻",
        style="QueueAction.TButton",
        width=3,
        command=lambda: (
            load_job_queue_from_disk(),
            refresh_job_queue_list(),
            sync_queue_row_action_buttons(),
            update_start_button_state(),
        ),
    )
    queue_select_toggle_var = tk.StringVar(value="Select All")
    queue_select_toggle_button = ttk.Button(
        queue_actions_bar,
        textvariable=queue_select_toggle_var,
        style="QueueAction.TButton",
        command=toggle_queue_select_all_none,
    )
    queue_hold_toggle_var = tk.StringVar(value="Enable Selected")
    queue_hold_toggle_button = ttk.Button(
        queue_actions_bar,
        textvariable=queue_hold_toggle_var,
        style="QueueAction.TButton",
        command=toggle_hold_selected_jobs,
    )
    queue_archive_button = ttk.Button(
        queue_actions_bar,
        text="Archive Jobs",
        style="QueueAction.TButton",
        command=archive_selected_jobs,
    )
    queue_restore_button = ttk.Button(
        queue_actions_bar,
        text="Restore Jobs",
        style="QueueAction.TButton",
        command=open_restore_jobs_dialog,
    )
    queue_delete_button = ttk.Button(
        queue_actions_bar,
        text="Delete Jobs",
        style="QueueAction.TButton",
        command=delete_selected_jobs_with_confirmation,
    )
    queue_ema_merge_button = ttk.Button(
        queue_actions_bar,
        text="EMA Merge Selected",
        style="QueueAction.TButton",
        command=merge_selected_jobs_with_post_hoc_ema,
    )

    restore_datasets_button.configure(style="QueueAction.TButton")
    archive_datasets_button.configure(style="QueueAction.TButton")
    create_dataset_button.configure(style="QueueAction.TButton")
    metrics_viewer_button.configure(style="QueueAction.TButton")

    scan_button.grid(row=0, column=0, padx=(0, 8), sticky="w")
    dataset_select_toggle_button.grid(row=0, column=1, padx=(0, 8), sticky="w")
    archive_datasets_button.grid(row=0, column=2, padx=(0, 8), sticky="w")
    restore_datasets_button.grid(row=0, column=3, padx=(0, 8), sticky="w")
    create_dataset_button.grid(row=0, column=5, padx=(0, 8), sticky="e")
    metrics_viewer_button.grid(row=0, column=6, padx=(0, 8), sticky="e")
    settings_button.grid(row=0, column=7, sticky="e")

    create_job_large_button.configure(style="CreateJobLarge.TButton")
    create_job_large_button.grid(row=0, column=0, sticky="ew")
    queue_reload_button.grid(row=0, column=0, padx=(0, 8), sticky="w")
    queue_select_toggle_button.grid(row=0, column=1, padx=(0, 8), sticky="w")
    queue_hold_toggle_button.grid(row=0, column=2, padx=(0, 8), sticky="w")
    queue_archive_button.grid(row=0, column=3, padx=(0, 8), sticky="w")
    queue_restore_button.grid(row=0, column=4, padx=(0, 8), sticky="w")
    queue_delete_button.grid(row=0, column=5, padx=(0, 8), sticky="w")
    queue_ema_merge_button.grid(row=0, column=6, padx=(0, 8), sticky="w")
    run_button.grid(row=0, column=7, sticky="e")

    queue_list.bind("<Button-3>", show_queue_context_menu)
    queue_list.bind("<ButtonPress-1>", on_queue_press)
    queue_list.bind("<B1-Motion>", on_queue_motion)
    queue_list.bind("<ButtonRelease-1>", on_queue_release)

    def row_background_for_item(item_id: str) -> str:
        if item_id in queue_list.selection():
            return "#1e4a7a"
        tags = set(queue_list.item(item_id, "tags"))
        if "row_running" in tags:
            return "#163326"
        if "row_even_disabled" in tags:
            return "#191e28"
        if "row_odd_disabled" in tags:
            return "#141923"
        if "row_even" in tags:
            return "#1c2534"
        return "#17202e"

    def clear_queue_row_drag_handles() -> None:
        for handle_label in queue_row_drag_handles.values():
            handle_label.destroy()
        queue_row_drag_handles.clear()

    def place_queue_row_drag_handles() -> None:
        for item_id, handle_label in queue_row_drag_handles.items():
            cell_bbox = queue_list.bbox(item_id, "#0")
            if not cell_bbox:
                handle_label.place_forget()
                continue
            x, y, width, height = cell_bbox
            if width <= 0 or height <= 0:
                handle_label.place_forget()
                continue
            row_bg = row_background_for_item(item_id)
            handle_label.configure(bg=row_bg)
            handle_label.place(x=x, y=y, width=width, height=height)

    def build_queue_row_drag_handles() -> None:
        clear_queue_row_drag_handles()
        for item_id in queue_list.get_children():
            handle_label = tk.Label(
                queue_list,
                text="☰",
                font=("Segoe UI", 10, "bold"),
                fg="#8aa6c8",
                bg="#1c2534",
                bd=0,
                padx=0,
                pady=0,
                relief="flat",
                highlightthickness=0,
                cursor="fleur",
                anchor="center",
            )
            bind_thumb_overlay_events(handle_label)
            queue_row_drag_handles[item_id] = handle_label
        place_queue_row_drag_handles()

    def forward_overlay_mouse_event(event: tk.Event, sequence: str) -> str:
        widget = event.widget
        x = widget.winfo_x() + event.x
        y = widget.winfo_y() + event.y
        queue_list.event_generate(sequence, x=x, y=y, state=event.state)
        return "break"

    def bind_thumb_overlay_events(widget: tk.Widget) -> None:
        widget.bind("<ButtonPress-1>", lambda e: forward_overlay_mouse_event(e, "<ButtonPress-1>"))
        widget.bind("<B1-Motion>", lambda e: forward_overlay_mouse_event(e, "<B1-Motion>"))
        widget.bind("<ButtonRelease-1>", lambda e: forward_overlay_mouse_event(e, "<ButtonRelease-1>"))
        widget.bind("<Double-1>", lambda e: forward_overlay_mouse_event(e, "<Double-1>"))

    def clear_queue_row_checkbox_labels() -> None:
        for label in queue_row_checkbox_labels.values():
            label.destroy()
        queue_row_checkbox_labels.clear()

    def place_queue_row_checkbox_labels() -> None:
        for item_id, cb_label in queue_row_checkbox_labels.items():
            cell_bbox = queue_list.bbox(item_id, "run")
            if not cell_bbox:
                cb_label.place_forget()
                continue
            x, y, width, height = cell_bbox
            if width <= 0 or height <= 0:
                cb_label.place_forget()
                continue
            row_bg = row_background_for_item(item_id)
            cb_label.configure(bg=row_bg)
            cb_label.place(x=x, y=y, width=width, height=height)

    def build_queue_row_checkbox_labels() -> None:
        clear_queue_row_checkbox_labels()
        for item_id in queue_list.get_children():
            try:
                index = int(item_id)
            except (TypeError, ValueError):
                continue
            if index < 0 or index >= len(job_queue):
                continue
            job = job_queue[index]
            status = detect_job_status(job)
            hold = flag_to_bool(job.get("hold", "0"))
            row_bg = row_background_for_item(item_id)
            if status == "done":
                cb_text = "☒"
                cb_fg = "#5a6474"
                cb_cursor = "arrow"
            else:
                cb_text = "☐" if hold else "☑"
                cb_fg = "#4a6a8a" if hold else "#5eead4"
                cb_cursor = "hand2"
            cb_label = tk.Label(
                queue_list,
                text=cb_text,
                font=("Segoe UI", 17),
                fg=cb_fg,
                bg=row_bg,
                bd=0,
                padx=0,
                pady=0,
                relief="flat",
                highlightthickness=0,
                cursor=cb_cursor,
                anchor="center",
            )
            if status != "done":
                cb_label.bind("<Button-1>", lambda _e, idx=index: toggle_hold_job(idx))
            queue_row_checkbox_labels[item_id] = cb_label
        place_queue_row_checkbox_labels()

    def clear_queue_row_dividers() -> None:
        for div in queue_row_dividers.values():
            div.destroy()
        queue_row_dividers.clear()

    def place_queue_row_dividers() -> None:
        total_width = queue_list.winfo_width() - 4
        if total_width <= 0:
            return
        for item_id, div in queue_row_dividers.items():
            cell_bbox = queue_list.bbox(item_id, "#0")
            if not cell_bbox:
                div.place_forget()
                continue
            _, y, _, height = cell_bbox
            if height <= 0:
                div.place_forget()
                continue
            div.place(x=0, y=y + height - 1, width=total_width, height=1)

    def build_queue_row_dividers() -> None:
        clear_queue_row_dividers()
        for item_id in queue_list.get_children():
            div = tk.Frame(queue_list, bg="#2e4466", bd=0, highlightthickness=0)
            queue_row_dividers[item_id] = div
        place_queue_row_dividers()

    def place_queue_col_dividers() -> None:
        if not queue_col_dividers:
            return
        children = queue_list.get_children()
        first_visible = next(
            (iid for iid in children if queue_list.bbox(iid, "thumb")), None
        )
        if not first_visible:
            for div in queue_col_dividers:
                div.place_forget()
            return
        min_y: int | None = None
        max_y: int | None = None
        for iid in children:
            bb = queue_list.bbox(iid, "thumb")
            if bb:
                if min_y is None or bb[1] < min_y:
                    min_y = bb[1]
                if max_y is None or bb[1] + bb[3] > max_y:
                    max_y = bb[1] + bb[3]
        if min_y is None or max_y is None:
            for div in queue_col_dividers:
                div.place_forget()
            return
        total_h = max_y - min_y
        for div, col in zip(queue_col_dividers, ["run", "thumb", "name", "source", "status", "actions"]):
            bb = queue_list.bbox(first_visible, col)
            if not bb:
                div.place_forget()
                continue
            div.place(x=bb[0], y=0, width=1, height=max_y)
            div.lift()

    def build_queue_col_dividers() -> None:
        nonlocal queue_col_dividers
        for div in queue_col_dividers:
            div.destroy()
        queue_col_dividers = [
            tk.Frame(queue_list, bg="#2e4466", bd=0, highlightthickness=0)
            for _ in range(6)
        ]
        place_queue_col_dividers()

    def clear_queue_row_thumb_labels() -> None:
        for thumb_label in queue_row_thumb_labels.values():
            thumb_label.destroy()
        queue_row_thumb_labels.clear()

    def place_queue_row_thumb_labels() -> None:
        for item_id, thumb_label in queue_row_thumb_labels.items():
            cell_bbox = queue_list.bbox(item_id, "thumb")
            if not cell_bbox:
                thumb_label.place_forget()
                continue

            x, y, width, height = cell_bbox
            if width <= 0 or height <= 0:
                thumb_label.place_forget()
                continue

            thumb_width = 40
            thumb_height = 40
            start_x = x + max(0, (width - thumb_width) // 2)
            start_y = y + max(0, (height - thumb_height) // 2)
            thumb_label.place(x=start_x, y=start_y, width=thumb_width, height=thumb_height)

    def build_queue_row_thumb_labels() -> None:
        clear_queue_row_thumb_labels()

        for item_id in queue_list.get_children():
            thumb_image = queue_thumb_by_item.get(item_id)
            if thumb_image is None:
                continue
            row_bg = row_background_for_item(item_id)
            thumb_label = tk.Label(
                queue_list,
                image=thumb_image,
                bd=0,
                relief="flat",
                highlightthickness=0,
                bg=row_bg,
                cursor="fleur",
            )
            bind_thumb_overlay_events(thumb_label)
            queue_row_thumb_labels[item_id] = thumb_label

        place_queue_row_thumb_labels()

    def clear_queue_row_action_buttons() -> None:
        for delete_button in queue_row_action_buttons.values():
            delete_button.destroy()
        queue_row_action_buttons.clear()

    def place_queue_row_action_buttons() -> None:
        for item_id, action_button in queue_row_action_buttons.items():
            cell_bbox = queue_list.bbox(item_id, "actions")
            if not cell_bbox:
                action_button.place_forget()
                continue

            x, y, width, height = cell_bbox
            if width <= 0 or height <= 0:
                action_button.place_forget()
                continue

            row_bg = row_background_for_item(item_id)
            action_button.configure(bg=row_bg)

            button_height = max(20, height - 10)
            delete_width = 24
            total_width = delete_width
            start_x = x + max(2, (width - total_width) // 2)
            start_y = y + max(2, (height - button_height) // 2)

            action_button.place(x=start_x, y=start_y, width=delete_width, height=button_height)

    def build_queue_row_action_buttons() -> None:
        clear_queue_row_action_buttons()

        for item_id in queue_list.get_children():
            try:
                index = int(item_id)
            except (TypeError, ValueError):
                continue

            status = detect_job_status(job_queue[index])
            is_running_row = status == "running" and run_in_progress
            action_button = tk.Label(
                queue_list,
                text="■" if is_running_row else "✕",
                font=("Segoe UI", 13, "bold"),
                bd=0,
                padx=0,
                pady=0,
                relief="flat",
                highlightthickness=0,
                cursor="hand2",
                fg="#f0a341" if is_running_row else "#e05252",
                bg="#1c2534",
            )
            if is_running_row:
                action_button.bind("<Button-1>", lambda _event: stop_running_job())
            else:
                action_button.bind("<Button-1>", lambda _event, idx=index: delete_job_with_confirmation(idx))
            queue_row_action_buttons[item_id] = action_button

        place_queue_row_action_buttons()

    def sync_all_row_overlays() -> None:
        place_queue_row_drag_handles()
        place_queue_row_checkbox_labels()
        place_queue_row_thumb_labels()
        place_queue_row_action_buttons()
        place_queue_row_dividers()
        place_queue_col_dividers()

    def sync_queue_row_action_buttons(_event: tk.Event | None = None) -> None:
        sync_all_row_overlays()
        update_queue_multi_action_state()

    def on_queue_yscroll(first: str, last: str) -> None:
        queue_scroll.set(first, last)
        root.after_idle(sync_all_row_overlays)

    def on_queue_double_click(event: tk.Event) -> str:
        clicked_item = queue_list.identify_row(event.y)
        if not clicked_item:
            return "break"
        clicked_col = queue_list.identify_column(event.x)
        if clicked_col in {"#0", "#1", "#6"}:
            return "break"
        try:
            clicked = int(clicked_item)
        except ValueError:
            return "break"
        if clicked < 0 or clicked >= len(job_queue):
            return "break"
        set_queue_selection(clicked)
        open_create_job_dialog(existing_job=job_queue[clicked])
        return "break"

    queue_list.configure(yscrollcommand=on_queue_yscroll)
    queue_list.bind("<<TreeviewSelect>>", sync_queue_row_action_buttons)
    queue_list.bind("<Double-1>", on_queue_double_click)
    queue_list.bind("<Configure>", lambda _event: root.after_idle(sync_all_row_overlays))

    def on_canvas_configure(_event: tk.Event) -> None:
        update_scrollbar_visibility()

    canvas.bind("<Configure>", on_canvas_configure)

    load_job_queue_from_disk()
    rebuild_folder_list(force=True)
    refresh_job_queue_list()
    sync_queue_row_action_buttons()
    update_start_button_state()
    update_scrollbar_visibility()
    root.mainloop()
    return 0


def main() -> int:
    parser = argparse.ArgumentParser(description="Train selected datasets with optional step selection.")
    parser.add_argument("names", nargs="*", help="Dataset/model names under training")
    parser.add_argument("--prep-dataset", dest="prep_dataset", action="store_true", help="Run dataset prep step")
    parser.add_argument("--cache-latents", dest="cache_latents", action="store_true", help="Run latent caching step")
    parser.add_argument("--cache-text", dest="cache_text", action="store_true", help="Run text encoder caching step")
    parser.add_argument("--train", dest="train", action="store_true", help="Run train step")
    args = parser.parse_args()

    if args.names:
        settings = app_settings.load_settings()
        runtime_config = runtime_config_from_settings(settings)
        if runtime_config is None:
            print(f"Missing settings file: {app_settings.SETTINGS_FILE}")
            print("Run without CLI args once to set Musubi-Tuner location.")
            return 1

        any_step_flag = args.prep_dataset or args.cache_latents or args.cache_text or args.train
        do_prep_dataset = args.prep_dataset if any_step_flag else True
        do_cache_latents = args.cache_latents if any_step_flag else True
        do_cache_text = args.cache_text if any_step_flag else True
        do_train = args.train if any_step_flag else True

        model_names = [name.strip() for name in args.names if name.strip()]
        return train_models(
            runtime_config,
            model_names,
            default_caption_keyword=settings.get(app_settings.DEFAULT_CAPTION_KEYWORD_KEY, ""),
            resolution=DEFAULT_RESOLUTION,
            network_dim=DEFAULT_NETWORK_DIM,
            network_alpha=DEFAULT_NETWORK_ALPHA,
            optimizer_type="prodigy",
            optimizer_args=DEFAULT_PRODIGY_OPTIMIZER_ARGS,
            learning_rate=DEFAULT_LEARNING_RATE,
            train_steps=DEFAULT_TRAIN_STEPS,
            enable_compile_optimizations=(
                settings.get(app_settings.ENABLE_COMPILE_OPTIMIZATIONS_KEY, "0").strip().lower() in {"1", "true", "yes", "on"}
            ),
            enable_cuda_allow_tf32=(
                settings.get(app_settings.ENABLE_CUDA_ALLOW_TF32_KEY, "1").strip().lower() in {"1", "true", "yes", "on"}
            ),
            enable_cuda_cudnn_benchmark=(
                settings.get(app_settings.ENABLE_CUDA_CUDNN_BENCHMARK_KEY, "1").strip().lower() in {"1", "true", "yes", "on"}
            ),
            enable_fp8_dit=(
                settings.get(app_settings.ENABLE_FP8_DIT_KEY, "0").strip().lower() in {"1", "true", "yes", "on"}
            ),
            enable_gradient_checkpointing_cpu_offload=(
                settings.get(app_settings.ENABLE_GRADIENT_CHECKPOINTING_CPU_OFFLOAD_KEY, "0").strip().lower()
                in {"1", "true", "yes", "on"}
            ),
            enable_training_logging=(
                settings.get(app_settings.TRAIN_ENABLE_LOGGING_KEY, "1").strip().lower() in {"1", "true", "yes", "on"}
            ),
            training_log_backend=get_train_log_backend_setting(settings),
            training_log_tracker_name=settings.get(app_settings.TRAIN_LOG_TRACKER_NAME_KEY, "").strip(),
            stream_training_output=(
                settings.get(app_settings.TRAIN_STREAM_TO_LOGGER_KEY, "0").strip().lower() in {"1", "true", "yes", "on"}
            ),
            auto_cleanup_states=(
                settings.get(app_settings.TRAIN_AUTO_CLEANUP_STATES_KEY, "1").strip().lower() in {"1", "true", "yes", "on"}
            ),
            logger=print,
            do_prep_dataset=do_prep_dataset,
            do_cache_latents=do_cache_latents,
            do_cache_text=do_cache_text,
            do_train=do_train,
        )

    return launch_ui()


if __name__ == "__main__":
    raise SystemExit(main())
