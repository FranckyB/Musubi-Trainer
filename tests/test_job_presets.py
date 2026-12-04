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


if __name__ == "__main__":
    unittest.main()
