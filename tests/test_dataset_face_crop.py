"""Face crop geometry, and that a run leaves the original file alone."""

from __future__ import annotations

import shutil
import sys
import tempfile
import time
import unittest
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
if str(REPO) not in sys.path:
    sys.path.insert(0, str(REPO))

from PIL import Image

from src.dataset_face_crop import (
    CropOptions,
    FaceBox,
    choose_ratio,
    detail_centre,
    exact_size,
    frame_box,
    run_crops,
    source_images,
    subject_box,
    target_area,
)
from src.web.datasets import create_dataset
from src.web.server import ToolJobs


def _wait(jobs: ToolJobs, timeout: float = 5) -> dict:
    deadline = time.monotonic() + timeout
    while jobs.snapshot("crop")["state"] == "running" and time.monotonic() < deadline:
        time.sleep(0.01)
    return jobs.snapshot("crop")


class RatioTests(unittest.TestCase):
    def test_target_area_matches_fizgig_one_megapixel(self) -> None:
        self.assertEqual(target_area(1.0), 992 * 992)

    def test_auto_ratio_picks_the_nearest_frame(self) -> None:
        self.assertEqual(choose_ratio(0.70), "3x4")
        self.assertEqual(choose_ratio(1.0), "1x1")
        self.assertEqual(choose_ratio(1.40), "4x3")
        # Geometric mean of 3:4 and 1:1. Both are equally far; 3×4 wins the tie.
        self.assertEqual(choose_ratio((0.75) ** 0.5), "3x4")

    def test_visible_subject_picks_a_covering_frame(self) -> None:
        _intended, visible = subject_box((400, 200, 700, 900), "face", 0, (2000, 2000))
        ratio = choose_ratio((visible[2] - visible[0]) / (visible[3] - visible[1]))
        self.assertEqual(ratio, "3x4")
        box = frame_box(visible, ratio, (2000, 2000))
        width, height = box[2] - box[0], box[3] - box[1]
        self.assertEqual(width * 4, height * 3)
        self.assertGreaterEqual(box[0], 0)
        self.assertGreaterEqual(box[1], 0)
        self.assertLessEqual(box[2], 2000)
        self.assertLessEqual(box[3], 2000)

    def test_forced_ratio_is_exact_and_wide_subjects_go_landscape(self) -> None:
        _intended, visible = subject_box((100, 400, 900, 700), "face", 0, (1200, 800))
        self.assertEqual(choose_ratio((visible[2] - visible[0]) / (visible[3] - visible[1])), "4x3")
        box = frame_box(visible, "1x1", (1200, 800))
        self.assertEqual(box[2] - box[0], box[3] - box[1])
        self.assertEqual(exact_size(90, 80, "4x3", 1200, 800), (88, 66))

    def test_flat_spot_moves_toward_the_detail(self) -> None:
        width = height = 800
        gray = Image.new("L", (256, 256), 40)
        pixels = gray.load()
        for x in range(160, 256):
            for y in range(256):
                pixels[x, y] = (x * 17 + y * 13) % 255
        moved = False
        for index in range(80):
            name = f"flat-{index}.png"
            bare = detail_centre(name, width, height, None)
            guided = detail_centre(name, width, height, gray)
            if bare[0] < width * 0.35 and guided[0] > bare[0] + 80:
                moved = True
                break
        self.assertTrue(moved, "a flat random spot should move toward the detailed side")


class RunTests(unittest.TestCase):
    def setUp(self) -> None:
        self.tmp = tempfile.TemporaryDirectory()
        self.root = Path(self.tmp.name)
        self.dataset = create_dataset(self.root, "People")
        self.folder = self.root / "People"

    def tearDown(self) -> None:
        self.tmp.cleanup()

    def _save(self, name: str, size: tuple[int, int], color: tuple[int, int, int] = (30, 60, 90)) -> Path:
        path = self.folder / name
        Image.new("RGB", size, color).save(path)
        return path

    def test_face_crop_writes_beside_the_original(self) -> None:
        source = self._save("portrait.jpg", (1200, 1600))
        before = source.read_bytes()

        def detect(_image):
            return [FaceBox((400, 300, 700, 780), "female", 0.9)]

        report = run_crops(
            self.folder,
            CropOptions(mode="face", megapixels=1.0, zoom="face", ratio="auto", padding=20, min_face=100),
            detect=detect,
        )
        self.assertEqual(source.read_bytes(), before)
        self.assertEqual(report.crops, 1)
        written = list(self.folder.glob("portrait__face_*.png"))
        self.assertEqual(len(written), 1)
        self.assertIn("3×4", report.results[0]["line"])
        with Image.open(written[0]) as crop:
            self.assertEqual(crop.size[0] * 4, crop.size[1] * 3)

    def test_wider_preset_and_forced_square(self) -> None:
        source = self._save("body.png", (1600, 2000))
        before = source.read_bytes()

        def detect(_image):
            return [FaceBox((700, 200, 1000, 560), "female", 0.95)]

        face = run_crops(
            self.folder,
            CropOptions(mode="face", zoom="face", ratio="auto", padding=0, min_face=0),
            detect=detect,
        )
        body = run_crops(
            self.folder,
            CropOptions(mode="face", zoom="upper", ratio="1x1", padding=0, min_face=0),
            detect=detect,
        )
        self.assertEqual(source.read_bytes(), before)
        self.assertEqual(len(list(self.folder.glob("body__*.png"))), 2)
        with Image.open(self.folder / "body__face_3x4.png") as tight, Image.open(self.folder / "body__upper_1x1.png") as wide:
            self.assertGreater(wide.size[0] * wide.size[1], tight.size[0] * tight.size[1])
            self.assertEqual(wide.size[0], wide.size[1])
        self.assertIn("3×4", face.results[0]["line"])
        self.assertIn("1×1", body.results[0]["line"])

    def test_no_face_and_small_face_keep_the_file_and_write_nothing(self) -> None:
        photo = self._save("empty.png", (800, 600), (20, 140, 40))
        small = self._save("tiny.png", (800, 800))
        before = {path.name: path.read_bytes() for path in (photo, small)}

        def detect(image: Image.Image):
            if image.size == (800, 600):
                return []
            return [FaceBox((100, 100, 180, 200))]

        report = run_crops(self.folder, CropOptions(mode="face", min_face=400), detect=detect)
        self.assertEqual(report.no_face, 1)
        self.assertEqual(report.too_small, 1)
        self.assertEqual(report.crops, 0)
        self.assertEqual([path.name for path in source_images(self.folder)], ["empty.png", "tiny.png"])
        for path in (photo, small):
            self.assertEqual(path.read_bytes(), before[path.name])
        self.assertEqual(list(self.folder.glob("*__*")), [])

    def test_resize_keeps_the_original_bytes(self) -> None:
        source = self._save("big.png", (2000, 1500))
        before = source.read_bytes()
        report = run_crops(self.folder, CropOptions(mode="resize", megapixels=0.25))
        self.assertEqual(source.read_bytes(), before)
        self.assertEqual(report.resized, 1)
        resized = self.folder / "big__resized.png"
        self.assertTrue(resized.is_file())
        with Image.open(resized) as image:
            self.assertLess(image.size[0] * image.size[1], 2000 * 1500)
            self.assertLessEqual(image.size[0] * image.size[1], target_area(0.25))

    def test_detail_crop_is_square_and_skips_a_small_picture(self) -> None:
        big = self._save("texture.png", (1200, 1000))
        small = self._save("small.png", (200, 180))
        before = big.read_bytes()
        report = run_crops(self.folder, CropOptions(mode="detail", megapixels=0.25))
        self.assertEqual(big.read_bytes(), before)
        self.assertEqual(report.details, 1)
        self.assertEqual(report.left_alone, 1)
        with Image.open(self.folder / "texture__detail.png") as crop:
            self.assertEqual(crop.size, (496, 496))
        self.assertFalse((self.folder / "small__detail.png").exists())

    def test_job_refuses_to_replace_the_original(self) -> None:
        source = self._save("again.jpg", (1800, 1200))
        before = source.read_bytes()
        jobs = ToolJobs(self.root)
        jobs.start_crops("People", {"mode": "resize", "megapixels": "0.25"})
        status = _wait(jobs)
        self.assertEqual(status["state"], "done", status)
        self.assertEqual(source.read_bytes(), before)
        self.assertTrue((self.folder / "again__resized.png").is_file())
        self.assertIn("Originals kept", status["message"])

    def test_outputs_are_not_cropped_again(self) -> None:
        self._save("shot.png", (900, 900))
        shutil.copyfile(self.folder / "shot.png", self.folder / "shot__face_1x1.png")

        def detect(_image):
            return [FaceBox((200, 200, 500, 500))]

        report = run_crops(self.folder, CropOptions(mode="face", ratio="1x1", padding=0, min_face=0), detect=detect)
        self.assertEqual(report.crops, 1)
        self.assertEqual(sorted(path.name for path in self.folder.iterdir()), ["shot.png", "shot__face_1x1.png"])


class RatioFrameTests(unittest.TestCase):
    def test_shoulders_are_taller_than_the_face(self) -> None:
        face = subject_box((500, 400, 800, 760), "face", 0, (2000, 3000))[1]
        shoulders = subject_box((500, 400, 800, 760), "shoulders", 0, (2000, 3000))[1]
        face_h = face[3] - face[1]
        shoulder_h = shoulders[3] - shoulders[1]
        self.assertGreater(shoulder_h, face_h * 1.5)


if __name__ == "__main__":
    unittest.main()
