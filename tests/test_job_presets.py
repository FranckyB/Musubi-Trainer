from __future__ import annotations

import tempfile
import unittest
from pathlib import Path

from src.web.job_presets import delete_preset, list_presets, save_preset


class JobPresetTests(unittest.TestCase):
    def setUp(self) -> None:
        self._tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self._tmp.cleanup)
        self.folder = Path(self._tmp.name)

    def test_save_lists_and_replaces_the_same_file(self) -> None:
        save_preset("sdxl", "SDXL", "Night", {"learning_rate": "2e-4"}, self.folder)
        save_preset("sdxl", "SDXL", "Night", {"learning_rate": "1e-4"}, self.folder)
        found = list_presets(self.folder)
        self.assertEqual(len(found), 1)
        self.assertEqual(found[0]["name"], "Night")
        self.assertEqual(found[0]["family"], "SDXL")
        self.assertEqual(found[0]["values"]["learning_rate"], "1e-4")
        self.assertEqual(len(list(self.folder.glob("*.preset.json"))), 1)

    def test_delete_removes_the_preset(self) -> None:
        save_preset("krea2", "Krea2", "Day", {"train_steps": "1000"}, self.folder)
        delete_preset("Krea2", "Day", self.folder)
        self.assertEqual(list_presets(self.folder), [])

    def test_fast_krea2_preset_is_discoverable_and_uses_balanced_defaults(self) -> None:
        presets = list_presets(Path(__file__).resolve().parents[1] / "Presets")
        preset = next(item for item in presets if item["name"] == "Fast Likeness ConvRot")
        self.assertEqual(preset["model"], "krea2")
        values = preset["values"]
        self.assertEqual(values["global_repeats"], "1")
        self.assertEqual(values["network_dim"], "32")
        self.assertEqual(values["network_alpha"], "32")
        self.assertEqual(values["enable_fp8"], "0")
        self.assertEqual(values["resolution"], "768")
        self.assertEqual(values["train_steps"], "4000")
        self.assertEqual(values["enable_grad_ckpt"], "0")
        self.assertEqual(values["enable_gc"], "0")
        self.assertEqual(values["blocks_to_swap"], "0")
        self.assertEqual(values["lr_scheduler"], "constant")
        self.assertEqual(values["lr_warmup_steps"], "0")


if __name__ == "__main__":
    unittest.main()
