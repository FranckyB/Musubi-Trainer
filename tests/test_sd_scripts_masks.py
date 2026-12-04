from __future__ import annotations

import argparse
import sys
import tempfile
import unittest
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
SD_SCRIPTS = REPO / "Trainers" / "sd-scripts"
if str(REPO) not in sys.path:
    sys.path.insert(0, str(REPO))

from PIL import Image

from src.train_sdxl import _sd_scripts_dataset_config


def _rgb(path: Path, color: tuple[int, int, int] = (180, 40, 40), size: tuple[int, int] = (64, 64)) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    Image.new("RGB", size, color).save(path)


def _gray(path: Path, value: int = 255, size: tuple[int, int] = (64, 64)) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    Image.new("L", size, value).save(path)


class SdScriptsMaskTests(unittest.TestCase):
    def setUp(self) -> None:
        self._tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self._tmp.cleanup)
        self.root = Path(self._tmp.name)
        self.logs: list[str] = []

    def _log(self, message: str) -> None:
        self.logs.append(message)

    def _write_launcher_toml(self, dataset: Path) -> Path:
        path = self.root / "dataset.toml"
        path.write_text(
            "\n".join(
                [
                    "[general]",
                    "resolution = [64, 64]",
                    'caption_extension = ".txt"',
                    "batch_size = 1",
                    "enable_bucket = false",
                    "",
                    "[[datasets]]",
                    f'image_directory = "{dataset}"',
                    'cache_directory = "/tmp/latents-cache"',
                    "num_repeats = 2",
                    "",
                ]
            ),
            encoding="utf-8",
        )
        return path

    def test_sidecar_becomes_conditioning_mask(self) -> None:
        dataset = self.root / "Ada"
        _rgb(dataset / "0001.png", (20, 80, 200))
        _gray(dataset / "0001-masklabel.png", 255)
        (dataset / "0001.txt").write_text("ada", encoding="utf-8")

        out, masked = _sd_scripts_dataset_config(self._write_launcher_toml(dataset), self._log)

        self.assertTrue(masked)
        copied = dataset / "masks" / "0001.png"
        self.assertTrue(copied.is_file())
        self.assertFalse((dataset / "0001-masklabel.png").exists())
        text = out.read_text(encoding="utf-8")
        self.assertIn(f'image_dir = "{dataset}"', text)
        self.assertNotIn("cache_directory", text)
        self.assertIn(f'conditioning_data_dir = "{dataset / "masks"}"', text)
        self.assertIn("num_repeats = 2", text)
        self._assert_sd_scripts_uses_the_mask(out, copied)

    def test_incomplete_masks_stay_off(self) -> None:
        dataset = self.root / "Ada"
        _rgb(dataset / "0001.png")
        _rgb(dataset / "0002.png", (10, 10, 10))
        _gray(dataset / "0001-masklabel.png", 128)

        out, masked = _sd_scripts_dataset_config(self._write_launcher_toml(dataset), self._log)

        self.assertFalse(masked)
        self.assertTrue((dataset / "masks" / "0001.png").is_file())
        self.assertFalse((dataset / "0001-masklabel.png").exists())
        self.assertFalse((dataset / "masks" / "0002.png").exists())
        text = out.read_text(encoding="utf-8")
        self.assertNotIn("conditioning_data_dir", text)
        self.assertTrue(any("masked loss off" in line for line in self.logs))
        self.assertIn(f'image_dir = "{dataset}"', text)
        self.assertNotIn("sd_train_images", text)

    def test_sd_scripts_config_omits_cache_directory(self) -> None:
        dataset = self.root / "Ada"
        _rgb(dataset / "0001.png")

        out, masked = _sd_scripts_dataset_config(self._write_launcher_toml(dataset), self._log)

        self.assertFalse(masked)
        text = out.read_text(encoding="utf-8")
        self.assertEqual(out.name, "dataset.sdxl.toml")
        self.assertNotIn("cache_directory", text)
        self.assertIn(f'image_dir = "{dataset}"', text)
        self.assertIn("num_repeats = 2", text)
        self.assertIn('caption_extension = ".txt"', text)

    def test_mask_folder_without_sidecar_still_enables_loss(self) -> None:
        dataset = self.root / "Ada"
        _rgb(dataset / "0001.png")
        _gray(dataset / "masks" / "0001.png", 200)

        _out, masked = _sd_scripts_dataset_config(self._write_launcher_toml(dataset), self._log)

        self.assertTrue(masked)
        self.assertFalse((self.root / "sd_train_images").exists())

    def _assert_sd_scripts_uses_the_mask(self, config_path: Path, mask_path: Path) -> None:
        if str(SD_SCRIPTS) not in sys.path:
            sys.path.insert(0, str(SD_SCRIPTS))
        import tomllib

        import torch
        from library.config_util import BlueprintGenerator, ConfigSanitizer, generate_dataset_group_by_blueprint
        from library.custom_train_functions import apply_masked_loss
        from library.utils import IMAGE_TRANSFORMS, load_image

        user_config = tomllib.loads(config_path.read_text(encoding="utf-8"))
        blueprint = BlueprintGenerator(ConfigSanitizer(True, True, True, True)).generate(
            user_config, argparse.Namespace()
        )
        dataset_group, _validation = generate_dataset_group_by_blueprint(blueprint.dataset_group)
        dataset = dataset_group.datasets[0]
        self.assertEqual(len(dataset.image_data), 1)
        info = next(iter(dataset.image_data.values()))
        self.assertEqual(info.caption, "ada")
        self.assertEqual(Path(info.cond_img_path).resolve(), mask_path.resolve())
        conditioning = IMAGE_TRANSFORMS(load_image(info.cond_img_path)).unsqueeze(0)
        self.assertEqual(tuple(conditioning.shape), (1, 3, 64, 64))
        loss = torch.ones(1, 4, 64, 64)
        masked_loss = apply_masked_loss(loss, {"conditioning_images": conditioning})
        self.assertGreater(float(masked_loss.mean()), 0.95)
        grey = mask_path.parent / "grey.png"
        _gray(grey, 128)
        grey_cond = IMAGE_TRANSFORMS(load_image(str(grey))).unsqueeze(0)
        grey_loss = apply_masked_loss(loss, {"conditioning_images": grey_cond})
        self.assertAlmostEqual(float(grey_loss.mean()), 128 / 255, places=2)
