from __future__ import annotations

import json
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

REPO = Path(__file__).resolve().parents[1]
if str(REPO) not in sys.path:
    sys.path.insert(0, str(REPO))

from src.web.model_settings import browse_directory, catalog, path_exists, write_model_settings


class ModelSettingsTests(unittest.TestCase):
    def setUp(self) -> None:
        self._tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self._tmp.cleanup)
        self.file = Path(self._tmp.name) / "settings.json"
        self.file.write_text(json.dumps({
            "hf_token": "keep-me",
            "model_paths": "{}",
            "extra_search_paths": "[]",
            "klein_model_version": "klein-9b",
        }), encoding="utf-8")
        self._patch = patch("src.app_settings.SETTINGS_FILE", self.file)
        self._patch.start()
        self.addCleanup(self._patch.stop)

    def test_catalog_names_each_file(self) -> None:
        rows = catalog()["sdxl"]
        self.assertEqual(rows[0]["key"], "dit")
        self.assertIn("SDXL", rows[0]["label"])
        klein = {row["key"] for row in catalog()["klein-9b"]}
        self.assertEqual(klein, {"dit", "vae", "text_encoder"})

    def test_save_keeps_other_settings_and_records_the_path(self) -> None:
        saved = write_model_settings("/data/ComfyUI/models", "Models Folder", {
            "sdxl": {"dit": "/models/sd_xl.safetensors"},
            "not-a-model": {"dit": "/nope"},
            "klein-9b": {"dit": "/models/klein.safetensors", "nope": "/x"},
        })
        self.assertEqual(saved["paths"]["sdxl"]["dit"], "/models/sd_xl.safetensors")
        self.assertNotIn("not-a-model", saved["paths"])
        self.assertEqual(set(saved["paths"]["klein-9b"]), {"dit"})
        self.assertEqual(saved["comfy_path"], "/data/ComfyUI/models")
        disk = json.loads(self.file.read_text(encoding="utf-8"))
        self.assertEqual(disk["hf_token"], "keep-me")
        self.assertEqual(disk["klein_dit"], "/models/klein.safetensors")
        self.assertEqual(json.loads(disk["extra_search_paths"]), ["/data/ComfyUI/models"])

    def test_general_settings_round_trip(self) -> None:
        saved = write_model_settings("", "Models Folder", {}, {
            "trainers_root": "/trainers",
            "musubi_main_dir": "/trainers/musubi-main",
            "sd_scripts_dir": "/trainers/sd-scripts",
            "hf_token": "new-token",
            "caption_keyword": "ada",
            "save_every": "100",
            "tensorboard": True,
            "tracker": "runs",
            "stream_log": True,
            "tensorboard_background": False,
            "preferred": {"SDXL": "SDXL"},
        })
        general = saved["general"]
        self.assertEqual(general["trainers_root"], "/trainers")
        self.assertEqual(general["musubi_main_dir"], "/trainers/musubi-main")
        self.assertEqual(general["sd_scripts_dir"], "/trainers/sd-scripts")
        self.assertEqual(general["hf_token"], "new-token")
        self.assertEqual(general["caption_keyword"], "ada")
        self.assertEqual(general["save_every"], "100")
        self.assertTrue(general["tensorboard"])
        self.assertEqual(general["tracker"], "runs")
        self.assertTrue(general["stream_log"])
        self.assertFalse(general["tensorboard_background"])
        self.assertEqual(general["preferred"]["SDXL"], "SDXL")
        disk = json.loads(self.file.read_text(encoding="utf-8"))
        self.assertEqual(disk["hf_token"], "new-token")
        self.assertNotEqual(disk["hf_token"], "keep-me")

    def test_path_exists_only_for_a_real_file(self) -> None:
        target = Path(self._tmp.name) / "weights.safetensors"
        target.write_bytes(b"x")
        self.assertTrue(path_exists(str(target)))
        self.assertFalse(path_exists(str(target) + ".missing"))

    def test_browse_lists_a_folder(self) -> None:
        folder = Path(self._tmp.name) / "weights"
        folder.mkdir()
        (folder / "model.safetensors").write_bytes(b"x")
        (folder / "notes.txt").write_text("skip", encoding="utf-8")
        (folder / "preview.webp").write_bytes(b"x")
        (folder / "more").mkdir()
        listed = browse_directory(str(folder / "model.safetensors"), "safetensors")
        self.assertEqual(listed["path"], str(folder.resolve()))
        self.assertEqual(listed["dirs"], ["more"])
        self.assertEqual(listed["files"], ["model.safetensors"])
        with self.assertRaises(FileNotFoundError):
            browse_directory(str(folder / "missing"))
