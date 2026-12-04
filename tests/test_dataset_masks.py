from __future__ import annotations

import io
import sys
import tempfile
import unittest
from contextlib import redirect_stdout
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
if str(REPO) not in sys.path:
    sys.path.insert(0, str(REPO))

import numpy as np
from PIL import Image

from src import dataset_masks
from src.launcher_shared import dataset_image_files as launcher_image_files
from src.prep_datasets import create_missing_caption_files
from src.train_minimax import _build_minimax_cache_manifest
from src.train_utils import dataset_image_files as train_image_files


def _rgb(path: Path, color: tuple[int, int, int] = (180, 40, 40), size: tuple[int, int] = (4, 4)) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    Image.new("RGB", size, color).save(path)


def _gray(path: Path, value: int = 0, size: tuple[int, int] = (4, 4)) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    Image.new("L", size, value).save(path)


class DatasetMaskTests(unittest.TestCase):
    def setUp(self) -> None:
        self._tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self._tmp.cleanup)
        self.root = Path(self._tmp.name)

    def test_is_mask_sidecar(self) -> None:
        self.assertTrue(dataset_masks.is_mask_sidecar("0001-masklabel.png"))
        self.assertTrue(dataset_masks.is_mask_sidecar(Path("0001-masklabel.PNG")))
        self.assertTrue(dataset_masks.is_mask_sidecar("0001-MASKLABEL.png"))
        self.assertFalse(dataset_masks.is_mask_sidecar("0001.png"))
        self.assertFalse(dataset_masks.is_mask_sidecar("0001-mask.png"))

    def test_training_images_skip_sidecars_and_masks_dir(self) -> None:
        _rgb(self.root / "0001.jpg")
        _rgb(self.root / "0001.png")
        _gray(self.root / "0001-masklabel.png")
        _gray(self.root / "masks" / "hidden.png")
        names = [path.name for path in dataset_masks.training_images(self.root)]
        self.assertEqual(names, ["0001.jpg", "0001.png"])
        self.assertEqual(dataset_masks.image_dirs(self.root), [self.root])

    def test_images_subdirectory_layout(self) -> None:
        images = self.root / "images"
        _rgb(images / "0002.jpg")
        _gray(images / "0002-masklabel.PNG")
        _rgb(self.root / "stray.jpg")
        _gray(self.root / "masks" / "hidden.png")
        found = dataset_masks.training_images(self.root)
        self.assertEqual([path.name for path in found], ["0002.jpg"])
        self.assertEqual(dataset_masks.image_dirs(self.root), [images])
        self.assertEqual(dataset_masks.mask_path_for(self.root, found[0]), self.root / "masks" / "0002.png")

    def test_launcher_and_train_utils_ignore_sidecars(self) -> None:
        dataset = self.root / "Demo"
        _rgb(dataset / "a.jpg")
        _gray(dataset / "a-masklabel.png")
        _gray(dataset / "masks" / "a.png")
        self.assertEqual([path.name for path in launcher_image_files(self.root, "Demo")], ["a.jpg"])

        images = dataset / "images"
        _rgb(images / "b.jpeg")
        _gray(images / "b-masklabel.PNG")
        _rgb(dataset / "root-only.jpg")
        found = train_image_files(self.root, "Demo")
        self.assertEqual([path.name for path in found], ["b.jpeg"])

    def test_captions_are_not_created_for_sidecars(self) -> None:
        images = self.root / "images"
        _rgb(images / "0001.jpg")
        _gray(images / "0001-masklabel.png")
        scanned, created = create_missing_caption_files(images, "subject")
        self.assertEqual((scanned, created), (1, 1))
        self.assertEqual((images / "0001.txt").read_text(encoding="utf-8"), "subject")
        self.assertFalse((images / "0001-masklabel.txt").exists())

    def test_minimax_manifest_skips_sidecars(self) -> None:
        images = self.root / "images"
        _rgb(images / "0001.jpg")
        _gray(images / "0001-masklabel.png")
        config = self.root / "dataset.toml"
        config.write_text(f'[[datasets]]\nimage_directory = "{images.as_posix()}"\n', encoding="utf-8")
        manifest = _build_minimax_cache_manifest(config)
        paths = [str(item["path"]) for item in manifest["files"]]
        self.assertTrue(any(path.endswith("0001.jpg") for path in paths))
        self.assertFalse(any("masklabel" in path.casefold() for path in paths))

    def test_background_floor(self) -> None:
        self.assertEqual(float(dataset_masks.apply_background_floor(0, 0.1)), 0.1)
        np.testing.assert_allclose(
            dataset_masks.apply_background_floor(np.array([0.0, 0.1, 0.55, 1.0]), 0.1),
            [0.1, 0.1, 0.55, 1.0],
        )
        np.testing.assert_allclose(
            dataset_masks.apply_background_floor(np.array([0.0, 0.4, 1.0]), -0.2),
            [0.0, 0.4, 1.0],
        )
        np.testing.assert_allclose(
            dataset_masks.apply_background_floor(np.array([0.0, 0.4]), 3),
            [1.0, 1.0],
        )

    def test_save_mask_pairs_stem_and_bakes_floor(self) -> None:
        image = self.root / "0001.jpg"
        _rgb(image)
        mask = np.zeros((4, 4), np.float32)
        mask[0, 0] = 1.0
        self.assertEqual(dataset_masks.mask_path_for(self.root, image), self.root / "masks" / "0001.png")
        self.assertEqual(dataset_masks.write_mask_array(self.root, image, mask, 0.1, False), "made")
        saved_path = self.root / "masks" / "0001.png"
        self.assertTrue(saved_path.is_file())
        self.assertFalse((self.root / "0001.png").exists())
        with Image.open(saved_path) as saved:
            self.assertEqual(saved.mode, "L")
            self.assertEqual(saved.format, "PNG")
            self.assertEqual(saved.getpixel((0, 0)), 255)
            self.assertEqual(saved.getpixel((1, 0)), round(0.1 * 255))

        thin = np.full((4, 4), 0.01)
        self.assertEqual(dataset_masks.write_mask_array(self.root, self.root / "0002.jpg", thin, 0.1, False), "made")
        _rgb(self.root / "0002.jpg")
        with Image.open(self.root / "masks" / "0002.png") as saved:
            self.assertEqual(saved.getpixel((0, 0)), round(0.1 * 255))

    def test_write_mask_array_skips_empty_and_keeps_existing(self) -> None:
        image = self.root / "0001.jpg"
        _rgb(image)
        self.assertEqual(
            dataset_masks.write_mask_array(self.root, image, np.zeros((4, 4)), 0.1, False),
            "no_subject",
        )
        self.assertFalse((self.root / "masks" / "0001.png").exists())
        self.assertEqual(
            dataset_masks.write_mask_array(self.root, image, np.full((4, 4), 0.009), 0.1, False),
            "no_subject",
        )
        self.assertFalse((self.root / "masks").exists())

        mask = np.zeros((4, 4), np.float32)
        mask[0, 0] = 1.0
        dataset_masks.write_mask_array(self.root, image, mask, 0.1, False)
        self.assertEqual(dataset_masks.write_mask_array(self.root, image, np.ones((4, 4)), 0.0, False), "kept")
        with Image.open(self.root / "masks" / "0001.png") as saved:
            self.assertEqual(saved.getpixel((1, 0)), round(0.1 * 255))
        self.assertEqual(dataset_masks.write_mask_array(self.root, image, np.ones((4, 4)), 0.0, True), "made")
        with Image.open(self.root / "masks" / "0001.png") as saved:
            self.assertEqual(saved.getpixel((1, 0)), 255)

    def test_import_sidecars_moves_and_keeps_one_mask(self) -> None:
        source = self.root / "0001-masklabel.png"
        _gray(source, 200, (3, 2))
        _gray(self.root / "images" / "0002-masklabel.PNG", 40, (3, 2))
        _rgb(self.root / "images" / "0002.jpg")
        first = dataset_masks.import_sidecars(self.root)
        self.assertEqual(first["moved"], 1)
        self.assertTrue(source.is_file())
        destination = self.root / "masks" / "0002.png"
        self.assertTrue(destination.is_file())
        self.assertFalse((self.root / "images" / "0002-masklabel.PNG").exists())
        self.assertFalse((self.root / "images" / "masks").exists())
        with Image.open(destination) as saved:
            self.assertEqual(saved.getpixel((0, 0)), 40)

        _gray(self.root / "images" / "0002-masklabel.PNG", 10, (3, 2))
        second = dataset_masks.import_sidecars(self.root)
        self.assertEqual(second["moved"], 0)
        self.assertEqual(second["deleted"], 1)
        self.assertFalse((self.root / "images" / "0002-masklabel.PNG").exists())
        with Image.open(destination) as saved:
            self.assertEqual(saved.getpixel((0, 0)), 40)

        _gray(self.root / "images" / "0002-masklabel.PNG", 10, (3, 2))
        third = dataset_masks.import_sidecars(self.root, overwrite=True)
        self.assertEqual(third["moved"], 1)
        self.assertFalse((self.root / "images" / "0002-masklabel.PNG").exists())
        with Image.open(destination) as saved:
            self.assertEqual(saved.getpixel((0, 0)), 10)

    def test_import_sidecar_from_flat_layout(self) -> None:
        source = self.root / "0001-masklabel.png"
        _gray(source, 180, (2, 2))
        counts = dataset_masks.import_sidecars(self.root)
        self.assertEqual(counts["moved"], 1)
        self.assertFalse(source.exists())
        with Image.open(self.root / "masks" / "0001.png") as saved:
            self.assertEqual(saved.mode, "L")
            self.assertEqual(saved.getpixel((0, 0)), 180)

    def test_generate_masks_with_fake_segmenter(self) -> None:
        lines: list[str] = []
        updates: list[tuple[int, str]] = []

        class Segmenter:
            def classes(self, img: Image.Image) -> np.ndarray:
                height, width = img.height, img.width
                planes = np.zeros((height, width, 6), np.float32)
                if img.getpixel((0, 0)) == (180, 40, 40):
                    planes[..., dataset_masks.BACKGROUND] = 1.0
                    return planes
                planes[..., dataset_masks.BACKGROUND] = 1.0
                planes[:, : width // 2, dataset_masks.BACKGROUND] = 0.0
                planes[:, : width // 2, dataset_masks.BODY] = 1.0
                return planes

        original = dataset_masks.open_segmenter
        dataset_masks.open_segmenter = lambda models_dir, log=print: Segmenter()
        try:
            _rgb(self.root / "0001.png", color=(180, 40, 40), size=(4, 4))
            _rgb(self.root / "0002.png", color=(20, 20, 20), size=(4, 4))
            counts = dataset_masks.generate_masks(
                self.root, kind="person", background_floor=0.1, log=lines.append,
                progress=lambda done, line: updates.append((done, line)),
            )
        finally:
            dataset_masks.open_segmenter = original

        self.assertEqual(counts["made"], 1)
        self.assertEqual(counts["no_subject"], 1)
        self.assertEqual(counts["skipped"], 0)
        self.assertFalse((self.root / "masks" / "0001.png").exists())
        with Image.open(self.root / "masks" / "0002.png") as saved:
            self.assertEqual(saved.mode, "L")
            self.assertEqual(saved.getpixel((0, 0)), 255)
            self.assertEqual(saved.getpixel((3, 0)), round(0.1 * 255))
        self.assertEqual(len(lines), 2)
        self.assertEqual([done for done, _ in updates], [1, 2])
        self.assertIn("no subject", updates[0][1])
        self.assertEqual(dataset_masks.mask_coverage(self.root), (1, 2))

    def test_generate_masks_stops_before_writing(self) -> None:
        _rgb(self.root / "0001.png")
        counts = dataset_masks.generate_masks(self.root, stop=lambda: True, log=lambda _line: None)
        self.assertEqual(counts["made"], 0)
        self.assertFalse((self.root / "masks" / "0001.png").exists())

    def test_generate_masks_reports_each_image_outcome(self) -> None:
        from unittest.mock import patch

        class FakeSegmenter:
            def classes(self, image: Image.Image) -> np.ndarray:
                planes = np.zeros((image.height, image.width, 6), dtype=np.float32)
                planes[:, :, dataset_masks.BODY] = 1.0
                return planes

        for name in ("a.png", "b.png", "c.png"):
            _rgb(self.root / name)
        _gray(self.root / "masks" / "a.png", 100)
        (self.root / "b.png").write_bytes(b"invalid image")
        updates: list[tuple[int, str]] = []
        with patch.object(dataset_masks, "open_segmenter", return_value=FakeSegmenter()):
            counts = dataset_masks.generate_masks(
                self.root, log=lambda _line: None, progress=lambda done, line: updates.append((done, line))
            )
        self.assertEqual(counts, {"made": 1, "kept": 1, "skipped": 1, "no_subject": 0})
        self.assertEqual([done for done, _ in updates], [1, 2, 3])
        self.assertTrue((self.root / "masks" / "c.png").is_file())

    def test_generate_masks_keeps_existing_without_segmenter(self) -> None:
        image = self.root / "0001.jpg"
        _rgb(image)
        dataset_masks.save_mask(self.root / "masks" / "0001.png", np.full((4, 4), 0.25))

        def boom(models_dir, log=print):
            raise AssertionError("segmenter should not load when the mask already exists")

        original = dataset_masks.open_segmenter
        dataset_masks.open_segmenter = boom
        try:
            lines: list[str] = []
            counts = dataset_masks.generate_masks(self.root, log=lines.append)
        finally:
            dataset_masks.open_segmenter = original
        self.assertEqual(counts, {"made": 0, "kept": 1, "skipped": 0, "no_subject": 0})
        self.assertEqual(len(lines), 1)
        with Image.open(self.root / "masks" / "0001.png") as saved:
            self.assertEqual(saved.getpixel((0, 0)), round(0.25 * 255))

    def test_mask_from_kinds(self) -> None:
        classes = np.zeros((2, 2, 6), np.float32)
        classes[..., dataset_masks.BACKGROUND] = 0.05
        classes[..., dataset_masks.HAIR] = 0.10
        classes[..., dataset_masks.BODY] = 0.20
        classes[..., dataset_masks.FACE] = 0.15
        classes[..., dataset_masks.CLOTHES] = 0.25
        classes[..., dataset_masks.OTHER] = 0.25

        def pixel(kind: str) -> float:
            return float(dataset_masks.mask_from(classes, kind)[0, 0])

        self.assertAlmostEqual(pixel("person"), 0.95)
        self.assertAlmostEqual(pixel("no_clothes"), 0.45)
        self.assertAlmostEqual(pixel("head"), 0.25)
        self.assertAlmostEqual(pixel("body_clothes"), 0.70)
        self.assertAlmostEqual(pixel("body"), 0.20)
        self.assertAlmostEqual(pixel("clothes"), 0.50)
        self.assertAlmostEqual(pixel("not_faces"), 0.75)
        self.assertAlmostEqual(pixel("background"), 0.05)
        with self.assertRaises(ValueError):
            dataset_masks.mask_from(classes, "subject_only")

    def test_missing_runtime_message(self) -> None:
        real_import = __import__

        def blocked(name, globals=None, locals=None, fromlist=(), level=0):
            if name.startswith("ai_edge_litert") or name.startswith("tflite_runtime"):
                raise ImportError(name)
            return real_import(name, globals, locals, fromlist, level)

        builtins_import = sys.modules["builtins"].__import__
        sys.modules["builtins"].__import__ = blocked
        try:
            with self.assertRaises(RuntimeError) as caught:
                dataset_masks._interpreter_class()
        finally:
            sys.modules["builtins"].__import__ = builtins_import
        self.assertIn("segmenter runtime is missing", str(caught.exception))

    def test_status_cli(self) -> None:
        _rgb(self.root / "0001.jpg")
        _rgb(self.root / "0002.jpg")
        dataset_masks.save_mask(dataset_masks.mask_path_for(self.root, self.root / "0001.jpg"), np.ones((2, 2)))
        buffer = io.StringIO()
        with redirect_stdout(buffer):
            code = dataset_masks.main(["status", str(self.root)])
        self.assertEqual(code, 0)
        self.assertIn("1 of 2 training images have a mask", buffer.getvalue())
        self.assertIn(str(self.root / "masks"), buffer.getvalue())

    def test_default_models_dir(self) -> None:
        models = dataset_masks.default_models_dir()
        self.assertEqual(models.name, "Models")
        self.assertTrue(models.is_dir())


if __name__ == "__main__":
    unittest.main()
