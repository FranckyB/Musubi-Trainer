from __future__ import annotations

import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import MagicMock, patch

REPO = Path(__file__).resolve().parents[1]
if str(REPO) not in sys.path:
    sys.path.insert(0, str(REPO))

from src.web.native_pick import NativePickUnavailable, _initial_dir, pick_path


class NativePickTests(unittest.TestCase):
    def test_initial_dir_uses_parent_of_a_file(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            folder = Path(tmp)
            weight = folder / "model.safetensors"
            weight.write_bytes(b"x")
            self.assertEqual(Path(_initial_dir(str(weight))), folder.resolve())

    def test_pick_directory_returns_path(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            with patch("tkinter.Tk") as tk_cls, patch("tkinter.filedialog.askdirectory", return_value=tmp) as ask:
                tk_cls.return_value = MagicMock()
                result = pick_path(kind="dir", initial=tmp, title="Select folder")
            self.assertEqual(result, {"cancelled": False, "path": tmp})
            ask.assert_called_once()

    def test_pick_file_filters_safetensors(self) -> None:
        target = "/models/klein.safetensors"
        with patch("tkinter.Tk") as tk_cls, patch("tkinter.filedialog.askopenfilename", return_value=target) as ask:
            tk_cls.return_value = MagicMock()
            result = pick_path(kind="file", initial="/models", only="safetensors", title="Select model")
        self.assertEqual(result["path"], target)
        kwargs = ask.call_args.kwargs
        self.assertEqual(kwargs["filetypes"][0][1], "*.safetensors *.pth")

    def test_cancel_returns_cancelled(self) -> None:
        with patch("tkinter.Tk") as tk_cls, patch("tkinter.filedialog.askdirectory", return_value=""):
            tk_cls.return_value = MagicMock()
            result = pick_path(kind="dir")
        self.assertEqual(result, {"cancelled": True, "path": ""})

    def test_bad_kind_is_rejected(self) -> None:
        with self.assertRaises(ValueError):
            pick_path(kind="link")

    def test_missing_tk_is_unavailable(self) -> None:
        real_import = __import__

        def fake_import(name, *args, **kwargs):
            if name == "tkinter" or name.startswith("tkinter."):
                raise ImportError("no tk")
            return real_import(name, *args, **kwargs)

        with patch("builtins.__import__", side_effect=fake_import):
            with self.assertRaises(NativePickUnavailable):
                pick_path(kind="dir")


if __name__ == "__main__":
    unittest.main()
