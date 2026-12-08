"""Face crop geometry, and that a run leaves the original file alone."""

from __future__ import annotations

import hashlib
import os
import shutil
import sys
import tempfile
import time
import unittest
from pathlib import Path
from unittest.mock import patch

REPO = Path(__file__).resolve().parents[1]
if str(REPO) not in sys.path:
    sys.path.insert(0, str(REPO))

from PIL import Image

from src.dataset_face_crop import (
    INSIGHTFACE_FILES,
    CropOptions,
    FaceBox,
    face_too_small,
    choose_ratio,
    detail_centre,
    ensure_insightface_models,
    exact_size,
    frame_box,
    insightface_model_dir,
    parse_options,
    output_size,
    run_crops,
    source_images,
    subject_box,
    target_area,
)
from src.web.datasets import DatasetError, create_dataset
from src.web.server import ToolJobs


def _wait(jobs: ToolJobs, timeout: float = 5) -> dict:
    deadline = time.monotonic() + timeout
    while jobs.snapshot("crop")["state"] == "running" and time.monotonic() < deadline:
        time.sleep(0.01)
    return jobs.snapshot("crop")


class RatioTests(unittest.TestCase):
    def test_target_area_uses_the_selected_megapixels(self) -> None:
        for mp in (0.25, 0.37, 0.5, 0.75, 1.0, 1.5, 2.0, 2.4, 3.0, 4.2):
            with self.subTest(mp=mp):
                area = target_area(mp)
                self.assertEqual(area, round(mp * 1_000_000))
                for size in ((6000, 4000), (4000, 6000), (4000, 4000), (8000, 1000)):
                    width, height = output_size(size, area)
                    self.assertLessEqual(width * height, area)
                    self.assertGreaterEqual(width * height, area * 0.995)
                    self.assertLessEqual(abs(width - height * size[0] / size[1]), 8)

    def test_resize_does_not_upscale_even_a_narrow_image(self) -> None:
        self.assertEqual(output_size((800, 600), target_area(2)), (800, 600))
        width, height = output_size((8, 100000), target_area(0.25))
        self.assertLessEqual(width, 8)
        self.assertLessEqual(height, 100000)

    def test_infinite_minimum_face_is_rejected(self) -> None:
        with self.assertRaisesRegex(ValueError, "Min face width"):
            parse_options({"min_face": float("inf")})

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

    def test_every_original_lands_in_one_folder(self) -> None:
        one = self._save("one.jpg", (1800, 1200))
        two = self._save("two.jpg", (1600, 1200))
        before = {one.name: one.read_bytes(), two.name: two.read_bytes()}
        report = run_crops(self.folder, CropOptions(mode="resize", megapixels=0.25))
        self.assertEqual(report.resized, 2)
        self.assertEqual((self.folder / "originals" / "one.jpg").read_bytes(), before["one.jpg"])
        self.assertEqual((self.folder / "originals" / "two.jpg").read_bytes(), before["two.jpg"])
        self.assertTrue((self.folder / "one.png").is_file())
        self.assertTrue((self.folder / "two.png").is_file())
        self.assertFalse((self.folder / "originals_1").exists())
        self.assertFalse((self.folder / "originals_2").exists())
        self.assertEqual([path.name for path in source_images(self.folder)], ["one.png", "two.png"])

    def test_resize_keeps_the_original_bytes(self) -> None:
        source = self._save("big.png", (2000, 1500))
        before = source.read_bytes()
        report = run_crops(self.folder, CropOptions(mode="resize", megapixels=0.25))
        archived = self.folder / "originals" / "big.png"
        self.assertEqual(archived.read_bytes(), before)
        self.assertEqual(report.resized, 1)
        self.assertTrue(source.is_file())
        with Image.open(source) as image:
            self.assertLess(image.size[0] * image.size[1], 2000 * 1500)
            self.assertLessEqual(image.size[0] * image.size[1], target_area(0.25))

    def test_two_megapixel_resize_is_displayed_as_two_megapixels(self) -> None:
        self._save("large.jpg", (4000, 3000))
        report = run_crops(self.folder, CropOptions(mode="resize", megapixels=2.0))
        self.assertEqual(report.errors, 0)
        with Image.open(self.folder / "large.png") as image:
            self.assertLessEqual(image.width * image.height, 2_000_000)
            self.assertGreaterEqual(image.width * image.height, 1_990_000)
            self.assertEqual(f"{image.width * image.height / 1e6:.1f}", "2.0")

    def test_resize_refuses_a_png_belonging_to_another_source(self) -> None:
        source = self._save("same.jpg", (2000, 1500))
        other = self._save("same.png", (1200, 900), (120, 90, 60))
        originals = {path: path.read_bytes() for path in (source, other)}
        report = run_crops(self.folder, CropOptions(mode="resize", megapixels=0.25), images=[source])
        self.assertEqual(report.errors, 1)
        self.assertIn("Refusing to replace existing image", report.results[0]["line"])
        for path, data in originals.items():
            self.assertEqual(path.read_bytes(), data)
        self.assertFalse((self.folder / "originals").exists())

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
        archived = self.folder / "originals" / "again.jpg"
        self.assertEqual(archived.read_bytes(), before)
        self.assertFalse(source.exists())
        self.assertTrue((self.folder / "again.png").is_file())
        self.assertIn("Original moved", status["results"][0]["line"])

    def test_one_file_leaves_the_other_pictures_alone(self) -> None:
        one = self._save("one.jpg", (1800, 1200))
        before_one = one.read_bytes()
        other = self._save("two.jpg", (1800, 1200))
        before = other.read_bytes()
        jobs = ToolJobs(self.root)
        jobs.start_crops("People", {"mode": "resize", "megapixels": "0.25", "file": "one.jpg"})
        status = _wait(jobs)
        self.assertEqual(status["state"], "done", status)
        self.assertEqual(status["total"], 1)
        self.assertEqual((self.folder / "originals" / "one.jpg").read_bytes(), before_one)
        self.assertTrue((self.folder / "one.png").is_file())
        self.assertFalse((self.folder / "two.png").exists())
        self.assertEqual(other.read_bytes(), before)
        self.assertEqual(len(status["results"]), 1)
        self.assertTrue(str(status["results"][0]["file"]).startswith("one.jpg"))

    def test_stopped_crop_job_preserves_actual_progress(self) -> None:
        self._save("one.jpg", (800, 600))
        self._save("two.jpg", (800, 600))
        jobs = ToolJobs(self.root)
        from src.dataset_face_crop import CropReport

        def cancelled_run(*args, **kwargs):
            results = [{"file": "one.jpg", "line": "one.jpg: resized"}]
            kwargs["progress"](1, results[0]["line"], results)
            jobs.cancel("crop")
            return CropReport(resized=1, results=results)

        with patch("src.dataset_face_crop.run_crops", side_effect=cancelled_run):
            jobs.start_crops("People", {"mode": "resize"})
            status = _wait(jobs)
        self.assertEqual(status["state"], "done")
        self.assertEqual(status["done"], 1)
        self.assertEqual(status["total"], 2)
        self.assertTrue(status["message"].startswith("Stopped."))

    def test_a_crop_file_can_be_resized_without_recropping(self) -> None:
        self._save("shot.png", (900, 900))
        shutil.copyfile(self.folder / "shot.png", self.folder / "shot__resized.png")
        jobs = ToolJobs(self.root)
        jobs.start_crops("People", {"mode": "resize", "megapixels": "0.25", "file": "shot__resized.png"})
        status = _wait(jobs)
        self.assertEqual(status["state"], "done")
        self.assertIn("Pre-resize version can be restored", status["results"][0]["line"])

    def test_outputs_are_not_cropped_again(self) -> None:
        self._save("shot.png", (900, 900))
        shutil.copyfile(self.folder / "shot.png", self.folder / "shot__face_1x1.png")

        def detect(_image):
            return [FaceBox((200, 200, 500, 500))]

        report = run_crops(self.folder, CropOptions(mode="face", ratio="1x1", padding=0, min_face=0), detect=detect)
        self.assertEqual(report.crops, 1)
        self.assertEqual(sorted(path.name for path in self.folder.iterdir()), ["shot.png", "shot__face_1x1.png"])


class MissingFaceTests(unittest.TestCase):
    def setUp(self) -> None:
        self.tmp = tempfile.TemporaryDirectory()
        self.root = Path(self.tmp.name)
        self.dataset = create_dataset(self.root, "People")
        self.folder = self.root / "People"

    def tearDown(self) -> None:
        self.tmp.cleanup()

    def test_both_resizes_and_moves_the_original_when_no_face_is_found(self) -> None:
        source = self.folder / "plain.jpg"
        from PIL import Image
        Image.new("RGB", (1800, 1200), (40, 80, 120)).save(source)
        before = source.read_bytes()
        report = run_crops(
            self.folder,
            CropOptions(mode="resize_face", megapixels=0.25),
            detect=lambda _image: [],
        )
        self.assertEqual(report.no_face, 1)
        self.assertEqual(report.crops, 0)
        self.assertEqual(report.resized, 1)
        self.assertEqual((self.folder / "originals" / "plain.jpg").read_bytes(), before)
        self.assertFalse(source.exists())
        self.assertTrue((self.folder / "plain.png").is_file())

    def test_face_only_leaves_a_low_resolution_portrait_when_it_can_crop(self) -> None:
        source = self.folder / "portrait.jpg"
        from PIL import Image
        Image.new("RGB", (900, 1200), (90, 70, 60)).save(source)
        before = source.read_bytes()

        def detect(_image):
            return [FaceBox((220, 180, 520, 560), "female", 0.9)]

        report = run_crops(
            self.folder,
            CropOptions(mode="face", megapixels=0.25, min_face=400),
            detect=detect,
        )
        self.assertEqual(report.crops, 1)
        self.assertEqual(report.resized, 0)
        self.assertEqual(report.too_small, 0)
        self.assertEqual(source.read_bytes(), before)
        written = list(self.folder.glob("portrait__face_*.png"))
        self.assertEqual(len(written), 1)
        self.assertFalse((self.folder / "originals").exists())

    def test_both_crops_and_moves_a_low_resolution_portrait(self) -> None:
        source = self.folder / "portrait.jpg"
        from PIL import Image
        Image.new("RGB", (900, 1200), (90, 70, 60)).save(source)
        before = source.read_bytes()
        report = run_crops(
            self.folder,
            CropOptions(mode="resize_face", megapixels=0.25, min_face=400),
            detect=lambda _image: [FaceBox((220, 180, 520, 560), "female", 0.9)],
        )
        self.assertEqual(report.crops, 1)
        self.assertEqual(report.resized, 1)
        self.assertEqual((self.folder / "originals" / "portrait.jpg").read_bytes(), before)
        self.assertFalse(source.exists())
        self.assertTrue((self.folder / "portrait.png").is_file())
        self.assertEqual(len(list(self.folder.glob("portrait__face_*.png"))), 1)

    def test_a_small_face_in_a_large_photo_is_not_cropped(self) -> None:
        source = self.folder / "crowd.jpg"
        from PIL import Image
        Image.new("RGB", (2400, 1800), (30, 40, 50)).save(source)
        before = source.read_bytes()
        report = run_crops(
            self.folder,
            CropOptions(mode="face", megapixels=0.25, min_face=400),
            detect=lambda _image: [FaceBox((100, 100, 220, 260))],
        )
        self.assertEqual(report.too_small, 1)
        self.assertEqual(report.crops, 0)
        self.assertEqual(report.resized, 0)
        self.assertEqual(source.read_bytes(), before)
        self.assertFalse((self.folder / "originals").exists())
        both = run_crops(
            self.folder,
            CropOptions(mode="resize_face", megapixels=0.25, min_face=400),
            detect=lambda _image: [FaceBox((100, 100, 220, 260))],
        )
        self.assertEqual(both.crops, 0)
        self.assertEqual(both.resized, 1)
        self.assertEqual((self.folder / "originals" / "crowd.jpg").read_bytes(), before)
        self.assertFalse(face_too_small(280, (900, 1200), 400))
        self.assertTrue(face_too_small(120, (2400, 1800), 400))

    def test_resize_fallback_moves_a_png_that_does_not_shrink(self) -> None:
        source = self.folder / "0015.png"
        from PIL import Image
        Image.new("RGB", (640, 800), (80, 90, 100)).save(source)
        before = source.read_bytes()
        report = run_crops(
            self.folder,
            CropOptions(mode="resize_face", megapixels=4.2, zoom="shoulders", ratio="1x1"),
            detect=lambda _image: [],
        )
        self.assertEqual(report.no_face, 1)
        self.assertEqual(report.crops, 0)
        self.assertEqual(report.resized, 1)
        self.assertEqual((self.folder / "originals" / "0015.png").read_bytes(), before)
        self.assertEqual(source.read_bytes(), before)
        self.assertFalse(list(self.folder.glob("0015__shoulders_*.png")))
        plain = run_crops(self.folder, CropOptions(mode="resize", megapixels=4.2))
        self.assertEqual(plain.resized, 1)
        self.assertFalse((self.folder / "originals" / "0015_2.png").exists())
        self.assertEqual((self.folder / "originals" / "0015.png").read_bytes(), before)
        self.assertFalse((self.folder / "originals_2").exists())
        self.assertFalse((self.folder / "originals_1").exists())


class InsightFaceOnlyTests(unittest.TestCase):
    def test_a_yolo_request_does_not_select_that_finder(self) -> None:
        options = parse_options({"mode": "face", "detector": "yolo", "yolo_model": "anime.onnx"})
        self.assertEqual(options.detector, "insightface")
        self.assertEqual(options.yolo_model, "")


class FaceModelDownloadTests(unittest.TestCase):
    def setUp(self) -> None:
        self.tmp = tempfile.TemporaryDirectory()
        self.home = Path(self.tmp.name) / "insightface"
        self._old = os.environ.get("INSIGHTFACE_HOME")
        os.environ["INSIGHTFACE_HOME"] = str(self.home)

    def tearDown(self) -> None:
        if self._old is None:
            os.environ.pop("INSIGHTFACE_HOME", None)
        else:
            os.environ["INSIGHTFACE_HOME"] = self._old
        self.tmp.cleanup()

    def test_missing_face_finder_is_downloaded_and_checked(self) -> None:
        payload = b"face-finder"
        digest = hashlib.sha256(payload).hexdigest()
        files = {"det_10g.onnx": digest, "genderage.onnx": digest}
        notes: list[str] = []

        def fake_download(**kwargs):
            path = Path(self.tmp.name) / kwargs["filename"].replace("/", "_")
            path.write_bytes(payload)
            return str(path)

        with patch.dict(INSIGHTFACE_FILES, files, clear=True), patch(
            "huggingface_hub.hf_hub_download", side_effect=fake_download
        ) as download:
            folder = ensure_insightface_models(log=notes.append)
            self.assertEqual(download.call_count, 2)
            folder = ensure_insightface_models(log=notes.append)
            self.assertEqual(download.call_count, 2)
        self.assertEqual(folder, insightface_model_dir())
        self.assertEqual((folder / "det_10g.onnx").read_bytes(), payload)
        self.assertEqual((folder / "genderage.onnx").read_bytes(), payload)
        self.assertTrue(any("det_10g.onnx" in line for line in notes))

    def test_a_bad_download_is_not_kept(self) -> None:
        def fake_download(**kwargs):
            path = Path(self.tmp.name) / "bad.onnx"
            path.write_bytes(b"not-the-model")
            return str(path)

        with patch.dict(INSIGHTFACE_FILES, {"det_10g.onnx": "0" * 64}, clear=True), patch(
            "huggingface_hub.hf_hub_download", side_effect=fake_download
        ):
            with self.assertRaises(RuntimeError) as caught:
                ensure_insightface_models()
        self.assertIn("checksum", str(caught.exception))
        self.assertFalse((insightface_model_dir() / "det_10g.onnx").exists())

    def test_a_file_already_there_is_left_alone(self) -> None:
        folder = insightface_model_dir()
        folder.mkdir(parents=True)
        for name in ("det_10g.onnx", "genderage.onnx"):
            (folder / name).write_bytes(b"already-here")
        with patch("huggingface_hub.hf_hub_download") as download:
            ensure_insightface_models()
        download.assert_not_called()
        self.assertEqual((folder / "det_10g.onnx").read_bytes(), b"already-here")


class RatioFrameTests(unittest.TestCase):
    def test_shoulders_are_taller_than_the_face(self) -> None:
        face = subject_box((500, 400, 800, 760), "face", 0, (2000, 3000))[1]
        shoulders = subject_box((500, 400, 800, 760), "shoulders", 0, (2000, 3000))[1]
        face_h = face[3] - face[1]
        shoulder_h = shoulders[3] - shoulders[1]
        self.assertGreater(shoulder_h, face_h * 1.5)


if __name__ == "__main__":
    unittest.main()
