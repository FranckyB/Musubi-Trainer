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

from src import trainers_bootstrap as bootstrap


def _fake_musubi(path: Path) -> None:
    path.mkdir(parents=True, exist_ok=True)
    (path / "pyproject.toml").write_text("[project]\nname='musubi-tuner'\n", encoding="utf-8")
    (path / ".git").mkdir()


def _fake_sd_scripts(path: Path) -> None:
    path.mkdir(parents=True, exist_ok=True)
    (path / "requirements.txt").write_text("accelerate\n", encoding="utf-8")
    (path / "sdxl_train_network.py").write_text("# train\n", encoding="utf-8")
    (path / ".git").mkdir()


class TrainersBootstrapTests(unittest.TestCase):
    def setUp(self) -> None:
        self._tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self._tmp.cleanup)
        self.root = Path(self._tmp.name)
        self.workspace = self.root / "workspace"
        self.workspace.mkdir()
        self.settings_file = self.workspace / "settings.json"
        self.settings_file.write_text("{}", encoding="utf-8")
        self._settings_patch = patch("src.app_settings.SETTINGS_FILE", self.settings_file)
        self._settings_patch.start()
        self.addCleanup(self._settings_patch.stop)
        self._workspace_patch = patch.object(bootstrap, "workspace_dir", return_value=self.workspace)
        self._workspace_patch.start()
        self.addCleanup(self._workspace_patch.stop)

    def test_detects_valid_checkouts(self) -> None:
        musubi = self.root / "musubi-main"
        sd = self.root / "sd-scripts"
        _fake_musubi(musubi)
        _fake_sd_scripts(sd)
        self.assertTrue(bootstrap.is_valid_musubi_tuner_dir(musubi))
        self.assertTrue(bootstrap.is_valid_sd_scripts_dir(sd))
        self.assertFalse(bootstrap.is_valid_musubi_tuner_dir(self.root / "missing"))

    def test_ensure_default_trainers_clones_when_missing(self) -> None:
        cloned: list[tuple[str, str, str]] = []

        def fake_clone(target_dir: Path, repo_url: str, branch: str = "", logger=None):
            cloned.append((str(target_dir), repo_url, branch))
            if target_dir.name == "sd-scripts":
                _fake_sd_scripts(target_dir)
            else:
                _fake_musubi(target_dir)
            return True, ""

        with patch.object(bootstrap, "clone_backend_repo", side_effect=fake_clone):
            result = bootstrap.ensure_default_trainers(logger=lambda _line: None)

        self.assertTrue(result["ok"])
        kinds = {row["kind"] for row in result["results"]}
        self.assertEqual(kinds, {"musubi-main", "sd-scripts"})
        self.assertEqual(len(cloned), 2)
        from src import app_settings

        loaded = app_settings.load_settings()
        self.assertTrue(Path(loaded["musubi_main_dir"]).is_dir())
        self.assertTrue(Path(loaded["sd_scripts_dir"]).is_dir())
        self.assertEqual(Path(loaded["trainers_root"]), self.workspace / "Trainers")
        disk = json.loads(self.settings_file.read_text(encoding="utf-8"))
        self.assertIn("musubi-main", disk["musubi_main_dir"])
        self.assertIn("sd-scripts", disk["sd_scripts_dir"])

    def test_ensure_skips_clone_when_already_present(self) -> None:
        trainers = self.workspace / "Trainers"
        _fake_musubi(trainers / "musubi-main")
        _fake_sd_scripts(trainers / "sd-scripts")

        with patch.object(bootstrap, "clone_backend_repo") as clone:
            result = bootstrap.ensure_default_trainers(logger=lambda _line: None)
            clone.assert_not_called()

        self.assertTrue(result["ok"])
        self.assertTrue(all(row["ok"] for row in result["results"]))

    def test_ensure_or_update_pulls_existing_checkout(self) -> None:
        trainers = self.workspace / "Trainers"
        musubi = trainers / "musubi-main"
        _fake_musubi(musubi)
        settings = {
            "trainers_root": str(trainers),
            "musubi_main_dir": str(musubi),
        }
        with patch.object(bootstrap, "update_backend_repo", return_value=(True, "Already up to date.")) as update:
            message = bootstrap.ensure_or_update("musubi", settings, logger=lambda _line: None)
            update.assert_called_once()
        self.assertIn("Already up to date", message)


if __name__ == "__main__":
    unittest.main()
