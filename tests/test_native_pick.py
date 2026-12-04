from __future__ import annotations

import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import MagicMock, patch

REPO = Path(__file__).resolve().parents[1]
if str(REPO) not in sys.path:
    sys.path.insert(0, str(REPO))

from src.web import native_pick
from src.web.native_pick import (
    NativePickUnavailable,
    _initial_dir,
    _path_from_file_uri,
    _portal_result_from_response,
    pick_path,
)


class NativePickTests(unittest.TestCase):
    def test_initial_dir_uses_parent_of_a_file(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            folder = Path(tmp)
            weight = folder / "model.safetensors"
            weight.write_bytes(b"x")
            self.assertEqual(Path(_initial_dir(str(weight))), folder.resolve())

    def test_path_from_file_uri_decodes(self) -> None:
        self.assertEqual(
            _path_from_file_uri("file:///mnt/Neuralnet/My%20Models"),
            "/mnt/Neuralnet/My Models",
        )

    def test_portal_response_maps_uri_to_path(self) -> None:
        result = _portal_result_from_response(
            0,
            {"uris": ["file:///mnt/Neuralnet/Musubi-Trainer"]},
        )
        self.assertEqual(result, {"cancelled": False, "path": "/mnt/Neuralnet/Musubi-Trainer"})

    def test_portal_response_cancel(self) -> None:
        self.assertEqual(_portal_result_from_response(1, {"uris": []}), {"cancelled": True, "path": ""})

    def test_pick_directory_returns_path(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            with (
                patch.object(native_pick, "_backends", return_value=[("tk", lambda: True, native_pick._pick_tk)]),
                patch("tkinter.Tk") as tk_cls,
                patch("tkinter.filedialog.askdirectory", return_value=tmp) as ask,
            ):
                tk_cls.return_value = MagicMock()
                result = pick_path(kind="dir", initial=tmp, title="Select folder")
            self.assertEqual(result, {"cancelled": False, "path": tmp})
            ask.assert_called_once()

    def test_pick_file_filters_safetensors(self) -> None:
        target = "/models/klein.safetensors"
        with (
            patch.object(native_pick, "_backends", return_value=[("tk", lambda: True, native_pick._pick_tk)]),
            patch("tkinter.Tk") as tk_cls,
            patch("tkinter.filedialog.askopenfilename", return_value=target) as ask,
        ):
            tk_cls.return_value = MagicMock()
            result = pick_path(kind="file", initial="/models", only="safetensors", title="Select model")
        self.assertEqual(result["path"], target)
        kwargs = ask.call_args.kwargs
        self.assertEqual(kwargs["filetypes"][0][1], "*.safetensors *.pth")

    def test_cancel_returns_cancelled(self) -> None:
        with (
            patch.object(native_pick, "_backends", return_value=[("tk", lambda: True, native_pick._pick_tk)]),
            patch("tkinter.Tk") as tk_cls,
            patch("tkinter.filedialog.askdirectory", return_value=""),
        ):
            tk_cls.return_value = MagicMock()
            result = pick_path(kind="dir")
        self.assertEqual(result, {"cancelled": True, "path": ""})

    def test_bad_kind_is_rejected(self) -> None:
        with self.assertRaises(ValueError):
            pick_path(kind="link")

    def test_missing_backends_is_unavailable(self) -> None:
        with patch.object(native_pick, "_backends", return_value=[("tk", lambda: False, native_pick._pick_tk)]):
            with self.assertRaises(NativePickUnavailable):
                pick_path(kind="dir")

    def test_zenity_preferred_over_tk_when_available(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            with (
                patch.object(native_pick, "platform") as plat,
                patch.object(native_pick, "_portal_available", return_value=False),
                patch.object(native_pick, "_zenity_available", return_value=True),
                patch.object(native_pick, "_kdialog_available", return_value=False),
                patch.object(native_pick, "_tk_available", return_value=True),
                patch.object(
                    native_pick,
                    "_pick_zenity",
                    return_value={"cancelled": False, "path": tmp},
                ) as zenity,
                patch.object(native_pick, "_pick_tk") as tk_pick,
            ):
                plat.system.return_value = "Linux"
                result = pick_path(kind="dir", initial=tmp, title="Select Trainers root folder")
            self.assertEqual(result["path"], tmp)
            zenity.assert_called_once()
            tk_pick.assert_not_called()

    def test_kde_orders_kdialog_before_zenity(self) -> None:
        with (
            patch.object(native_pick, "platform") as plat,
            patch.dict(native_pick.os.environ, {"XDG_CURRENT_DESKTOP": "KDE"}, clear=False),
        ):
            plat.system.return_value = "Linux"
            names = [name for name, _, _ in native_pick._linux_backends()]
        self.assertEqual(names[:4], ["portal", "kdialog", "zenity", "tk"])

    def test_non_kde_orders_zenity_before_kdialog(self) -> None:
        env = {
            "XDG_CURRENT_DESKTOP": "GNOME",
            "DESKTOP_SESSION": "gnome",
            "XDG_SESSION_DESKTOP": "gnome",
        }
        with (
            patch.object(native_pick, "platform") as plat,
            patch.dict(native_pick.os.environ, env, clear=False),
        ):
            plat.system.return_value = "Linux"
            names = [name for name, _, _ in native_pick._linux_backends()]
        self.assertEqual(names[:4], ["portal", "zenity", "kdialog", "tk"])

    def test_zenity_cancel_is_cancelled(self) -> None:
        completed = MagicMock(returncode=1, stdout="", stderr="")
        with patch.object(native_pick.subprocess, "run", return_value=completed):
            result = native_pick._pick_zenity(
                mode="dir",
                start="/tmp",
                label="Select folder",
                filter_only="",
            )
        self.assertEqual(result, {"cancelled": True, "path": ""})

    def test_kdialog_returns_path(self) -> None:
        completed = MagicMock(returncode=0, stdout="/mnt/Neuralnet/Trainers\n", stderr="")
        with patch.object(native_pick.subprocess, "run", return_value=completed) as run:
            result = native_pick._pick_kdialog(
                mode="dir",
                start="/mnt/Neuralnet",
                label="Select Trainers root folder",
                filter_only="",
            )
        self.assertEqual(result, {"cancelled": False, "path": "/mnt/Neuralnet/Trainers"})
        self.assertEqual(run.call_args.args[0][0], "kdialog")

    def test_falls_through_when_preferred_backend_fails(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            def boom(**_kwargs):
                raise NativePickUnavailable("zenity crashed")

            with (
                patch.object(
                    native_pick,
                    "_backends",
                    return_value=[
                        ("zenity", lambda: True, boom),
                        ("tk", lambda: True, native_pick._pick_tk),
                    ],
                ),
                patch("tkinter.Tk") as tk_cls,
                patch("tkinter.filedialog.askdirectory", return_value=tmp),
            ):
                tk_cls.return_value = MagicMock()
                result = pick_path(kind="dir", initial=tmp)
            self.assertEqual(result["path"], tmp)


if __name__ == "__main__":
    unittest.main()
