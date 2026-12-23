from __future__ import annotations

import io
import json
import tempfile
import threading
import time
import unittest
import urllib.request
from pathlib import Path
from unittest.mock import patch

from PIL import Image

from src.web.datasets import DatasetError, create_dataset, dataset_detail
from src.web.manual_crop import crop_info, crop_source, propose_face_crop, restore_crop, save_crop, restore_resize, resize_history
from src.dataset_face_crop import CropOptions, FaceBox, run_crops
from src.web.server import App, ToolJobs, TrainerServer


class ManualCropTests(unittest.TestCase):
    def setUp(self) -> None:
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.root = Path(self.temp.name)
        create_dataset(self.root, "Pictures")
        self.folder = self.root / "Pictures"
        self.image = self.folder / "photo.jpg"
        Image.new("RGB", (1200, 1000), (30, 60, 90)).save(self.image)
        self.original = self.image.read_bytes()
        (self.folder / "photo.txt").write_text("caption", encoding="utf-8")

    def save(self, ratio="3x4", box=None, filename="photo.jpg"):
        return save_crop(self.root, "Pictures", filename, {"ratio": ratio, "box": box or [300, 100, 900, 900]})

    def resize(self, mp=0.25):
        report = run_crops(self.folder, CropOptions(mode="resize", megapixels=mp))
        self.assertEqual(report.errors, 0, report.results)
        return report

    def test_default_ratio_is_closest_to_the_original(self) -> None:
        for size, ratio in (((1000,1000), "1x1"), ((900,1200), "3x4"), ((1200,900), "4x3"), ((1200,1000), "4x3")):
            with self.subTest(size=size):
                Image.new("RGB", size).save(self.image)
                self.assertEqual(crop_info(self.root, "Pictures", "photo.jpg")["ratio"], ratio)
                self.assertEqual(crop_info(self.root, "Pictures", "photo.jpg")["default_ratio"], ratio)

    def test_reset_ratio_uses_original_even_with_a_saved_crop_and_resize(self) -> None:
        self.save("1x1", [0, 0, 900, 900])
        self.resize()
        info = crop_info(self.root, "Pictures", "photo.png")
        self.assertEqual(info["ratio"], "1x1")
        self.assertEqual(info["default_ratio"], "4x3")
        self.assertEqual((info["width"], info["height"]), (1200, 1000))

    def test_face_preview_is_read_only_and_uses_original_after_crop_resize(self) -> None:
        self.save()
        self.resize()
        before = (self.folder / "photo.png").read_bytes()
        sizes = []
        def detect(image):
            sizes.append(image.size)
            return [FaceBox((400, 100, 800, 500))]
        frame = propose_face_crop(self.root, "Pictures", "photo.png", CropOptions(min_face=0), detect)
        self.assertEqual(sizes, [(1200, 1000)])
        self.assertEqual((self.folder / "photo.png").read_bytes(), before)
        self.assertEqual(frame["ratio"], "1x1")
        self.assertTrue(frame["source_digest"])
        result = save_crop(self.root, "Pictures", "photo.png", frame)
        self.assertEqual(result["width"], result["height"])
        self.assertFalse(crop_info(self.root, "Pictures", "photo.png")["resized"])

    def test_face_preview_no_face_and_small_face_leave_original_untouched(self) -> None:
        for faces in ([], [FaceBox((100, 100, 110, 120))]):
            frame = propose_face_crop(self.root, "Pictures", "photo.jpg", CropOptions(min_face=400), lambda image: faces)
            self.assertNotIn("box", frame)
            self.assertTrue(frame["message"])
        self.assertEqual(self.image.read_bytes(), self.original)
        self.assertFalse((self.folder / ".manual-crops.json").exists())

    def test_stale_face_preview_cannot_replace_changed_original(self) -> None:
        frame = propose_face_crop(self.root, "Pictures", "photo.jpg", CropOptions(min_face=0),
                                  lambda image: [FaceBox((200, 100, 600, 500))])
        Image.new("RGB", (1200, 1000), "red").save(self.image)
        with self.assertRaisesRegex(DatasetError, "original image changed"):
            save_crop(self.root, "Pictures", "photo.jpg", frame)

    def test_face_copy_keeps_source_caption_mask_and_has_independent_history(self) -> None:
        (self.folder / "masks").mkdir()
        mask = self.folder / "masks/photo.png"
        Image.new("L", (1200, 1000), 140).save(mask)
        original_mask = mask.read_bytes()
        frame = propose_face_crop(self.root, "Pictures", "photo.jpg", CropOptions(min_face=0),
                                  lambda image: [FaceBox((200, 100, 600, 500))])
        result = save_crop(self.root, "Pictures", "photo.jpg", {**frame, "keep_original": True})
        copy = result["file"]
        self.assertTrue(result["copy"])
        self.assertEqual(self.image.read_bytes(), self.original)
        self.assertEqual(mask.read_bytes(), original_mask)
        self.assertEqual((self.folder / Path(copy).with_suffix(".txt")).read_text(), "caption")
        self.assertEqual(len(dataset_detail(self.root, "Pictures")["shots"]), 2)
        self.assertTrue(crop_info(self.root, "Pictures", copy)["copy"])
        self.resize()
        restore_resize(self.root, "Pictures", copy)
        edited = save_crop(self.root, "Pictures", copy, {"ratio": "3x4", "box": [300, 100, 900, 900], "keep_original": True})
        self.assertEqual(edited["file"], copy)
        self.assertFalse((self.folder / f"{Path(copy).stem}__face_3x4.png").exists())
        self.assertEqual(restore_crop(self.root, "Pictures", copy)["removed"], True)
        self.assertFalse((self.folder / copy).exists())
        self.assertFalse((self.folder / Path(copy).with_suffix(".txt")).exists())
        self.assertFalse((self.folder / "masks" / copy).exists())
        restore_resize(self.root, "Pictures", "photo.png")
        self.assertEqual(self.image.read_bytes(), self.original)
        self.assertEqual(mask.read_bytes(), original_mask)

    def test_face_copy_collision_does_not_overwrite_previous_copy(self) -> None:
        body = {"ratio": "1x1", "box": [0, 0, 900, 900], "keep_original": True}
        result = save_crop(self.root, "Pictures", "photo.jpg", body)
        before = (self.folder / result["file"]).read_bytes()
        with self.assertRaisesRegex(DatasetError, "already exists"):
            save_crop(self.root, "Pictures", "photo.jpg", body)
        self.assertEqual((self.folder / result["file"]).read_bytes(), before)
        self.assertEqual(self.image.read_bytes(), self.original)

    def test_face_preview_job_selected_files_are_read_only(self) -> None:
        Image.new("RGB", (1200, 1000)).save(self.folder / "other.png")
        jobs = ToolJobs(self.root)
        with patch("src.dataset_face_crop.detector_problem", return_value=None), patch(
            "src.dataset_face_crop.load_face_detector", return_value=lambda image: [FaceBox((200, 100, 600, 500))]
        ):
            jobs.start_face_frames("Pictures", {"files": ["photo.jpg", "photo.jpg"], "min_face": 0})
            deadline = time.monotonic() + 3
            while jobs.snapshot("crop")["state"] == "running" and time.monotonic() < deadline:
                time.sleep(0.01)
        job = jobs.snapshot("crop")
        self.assertNotEqual(job["state"], "running")
        self.assertEqual([frame["file"] for frame in job["frames"]], ["photo.jpg"])
        self.assertEqual(self.image.read_bytes(), self.original)
        self.assertFalse((self.folder / ".manual-crops.json").exists())
        with self.assertRaises(DatasetError):
            jobs.start_face_frames("Pictures", {"files": ["../other.png"]})

    def test_face_preview_cancellation_keeps_completed_frames(self) -> None:
        Image.new("RGB", (1200, 1000)).save(self.folder / "other.png")
        jobs = ToolJobs(self.root)
        started, resume = threading.Event(), threading.Event()
        def detect(image):
            started.set()
            self.assertTrue(resume.wait(3))
            return [FaceBox((200, 100, 600, 500))]
        with patch("src.dataset_face_crop.detector_problem", return_value=None), patch(
            "src.dataset_face_crop.load_face_detector", return_value=detect
        ):
            jobs.start_face_frames("Pictures", {"files": ["photo.jpg", "other.png"], "min_face": 0})
            self.assertTrue(started.wait(3))
            jobs.cancel("crop")
            resume.set()
            deadline = time.monotonic() + 3
            while jobs.snapshot("crop")["state"] == "running" and time.monotonic() < deadline:
                time.sleep(0.01)
        job = jobs.snapshot("crop")
        self.assertEqual(job["state"], "done")
        self.assertEqual(job["done"], 1)
        self.assertIn("Stopped.", job["message"])
        self.assertEqual([frame["file"] for frame in job["frames"]], ["photo.jpg"])
        self.assertEqual(self.image.read_bytes(), self.original)

    def test_face_preview_detector_failure_is_reported_without_changing_images(self) -> None:
        jobs = ToolJobs(self.root)
        with patch("src.dataset_face_crop.detector_problem", return_value=None), patch(
            "src.dataset_face_crop.load_face_detector", side_effect=RuntimeError("Face finder failed")
        ):
            jobs.start_face_frames("Pictures", {"files": ["photo.jpg"]})
            deadline = time.monotonic() + 3
            while jobs.snapshot("crop")["state"] == "running" and time.monotonic() < deadline:
                time.sleep(0.01)
        self.assertEqual(jobs.snapshot("crop")["state"], "error")
        self.assertIn("Face finder failed", jobs.snapshot("crop")["message"])
        self.assertEqual(self.image.read_bytes(), self.original)

    def test_face_copy_after_resize_uses_original_and_keeps_resize_history(self) -> None:
        self.resize()
        before = (self.folder / "photo.png").read_bytes()
        frame = propose_face_crop(self.root, "Pictures", "photo.png", CropOptions(min_face=0),
                                  lambda image: [FaceBox((200, 100, 600, 500))])
        copy = save_crop(self.root, "Pictures", "photo.png", {**frame, "keep_original": True})["file"]
        self.assertEqual((self.folder / "photo.png").read_bytes(), before)
        self.assertEqual(resize_history(self.root, "Pictures")["files"], ["photo.png"])
        self.assertEqual((crop_info(self.root, "Pictures", copy)["width"], crop_info(self.root, "Pictures", copy)["height"]), (1200, 1000))
        restore_crop(self.root, "Pictures", copy)
        restore_resize(self.root, "Pictures", "photo.png")
        self.assertEqual(self.image.read_bytes(), self.original)

    def test_face_copy_write_failure_rolls_back_all_added_files(self) -> None:
        import os
        replace = os.replace
        def fail(source, target):
            if Path(target).name == ".manual-crops.json":
                raise OSError("Copy history failure")
            return replace(source, target)
        with patch("src.web.manual_crop.os.replace", side_effect=fail), self.assertRaisesRegex(DatasetError, "Copy history failure"):
            save_crop(self.root, "Pictures", "photo.jpg", {"ratio": "1x1", "box": [0, 0, 900, 900], "keep_original": True})
        self.assertEqual(self.image.read_bytes(), self.original)
        self.assertFalse((self.folder / "photo__face_1x1.png").exists())
        self.assertFalse((self.folder / "photo__face_1x1.txt").exists())
        self.assertEqual(list((self.folder / "originals/manual-crops").glob("*/source.jpg")), [])

    def test_face_copy_rejects_unmappable_added_mask_and_non_boolean_option(self) -> None:
        with self.assertRaisesRegex(DatasetError, "enabled or disabled"):
            save_crop(self.root, "Pictures", "photo.jpg", {"keep_original": "yes", "ratio": "1x1", "box": [0, 0, 900, 900]})
        self.save()
        (self.folder / "masks").mkdir()
        Image.new("L", (600, 800), 140).save(self.folder / "masks/photo.png")
        with self.assertRaisesRegex(DatasetError, "mask was added"):
            save_crop(self.root, "Pictures", "photo.png", {"keep_original": True, "ratio": "1x1", "box": [0, 0, 900, 900]})
        self.assertFalse((self.folder / "photo__face_1x1.png").exists())

    def test_face_preview_http_endpoint_and_busy_guard(self) -> None:
        app = App(self.root, self.root / "Archives")
        server = TrainerServer(("127.0.0.1", 0), app)
        thread = threading.Thread(target=server.serve_forever, daemon=True)
        thread.start()
        url = f"http://127.0.0.1:{server.server_port}/api/datasets/Pictures/face-frames"
        request = urllib.request.Request(url, data=json.dumps({"files": ["photo.jpg"], "min_face": 0}).encode(),
                                         method="POST", headers={"Content-Type": "application/json"})
        try:
            with patch("src.dataset_face_crop.detector_problem", return_value=None), patch(
                "src.dataset_face_crop.load_face_detector", return_value=lambda image: [FaceBox((200, 100, 600, 500))]
            ):
                with urllib.request.urlopen(request) as response:
                    self.assertEqual(response.status, 200)
                deadline = time.monotonic() + 3
                while app.jobs.snapshot("crop")["state"] == "running" and time.monotonic() < deadline:
                    time.sleep(0.01)
                self.assertEqual(len(app.jobs.snapshot("crop")["frames"]), 1)
                app.jobs._begin("mask", "Pictures", 1)
                with self.assertRaises(urllib.error.HTTPError) as error:
                    urllib.request.urlopen(request)
                self.assertEqual(error.exception.code, 409)
                error.exception.close()
            self.assertEqual(self.image.read_bytes(), self.original)
        finally:
            server.shutdown(); thread.join(3); server.server_close()

    def test_crop_resize_restore_resize_then_restore_crop(self) -> None:
        self.save()
        crop_bytes = (self.folder / "photo.png").read_bytes()
        self.resize()
        with Image.open(self.folder / "photo.png") as image:
            self.assertLess(image.width * image.height, 480000)
            self.assertEqual(image.width * 4, image.height * 3)
        info = crop_info(self.root, "Pictures", "photo.png")
        self.assertTrue(info["cropped"])
        self.assertTrue(info["resized"])
        self.assertEqual((info["width"], info["height"]), (1200,1000))
        self.assertEqual(restore_resize(self.root, "Pictures", "photo.png")["file"], "photo.png")
        self.assertEqual((self.folder / "photo.png").read_bytes(), crop_bytes)
        self.assertFalse(crop_info(self.root, "Pictures", "photo.png")["resized"])
        restore_crop(self.root, "Pictures", "photo.png")
        self.assertEqual(self.image.read_bytes(), self.original)

    def test_repeated_resize_uses_full_resolution_crop(self) -> None:
        self.save()
        crop_bytes = (self.folder / "photo.png").read_bytes()
        self.resize()
        self.resize(1.0)
        self.assertEqual((self.folder / "photo.png").read_bytes(), crop_bytes)
        self.assertEqual((self.folder / "originals/photo.png").read_bytes(), crop_bytes)
        self.assertFalse((self.folder / "originals/photo_2.png").exists())
        restore_resize(self.root, "Pictures", "photo.png")
        self.assertEqual((self.folder / "photo.png").read_bytes(), crop_bytes)

    def test_resize_then_crop_uses_original_not_downscaled_pixels(self) -> None:
        self.resize()
        info = crop_info(self.root, "Pictures", "photo.png")
        self.assertEqual((info["width"], info["height"]), (1200,1000))
        self.assertTrue(info["resized"])
        self.save("4x3", [0,0,1200,900], "photo.png")
        with Image.open(self.folder / "photo.png") as image:
            self.assertEqual(image.size, (1200,900))
        self.assertEqual(resize_history(self.root, "Pictures")["files"], [])
        restore_crop(self.root, "Pictures", "photo.png")
        self.assertEqual(self.image.read_bytes(), self.original)

    def test_recrop_after_resize_clears_obsolete_resize(self) -> None:
        self.save()
        self.resize()
        self.save("1x1", [0,0,900,900], "photo.png")
        self.assertEqual(resize_history(self.root, "Pictures")["files"], [])
        with Image.open(self.folder / "photo.png") as image:
            self.assertEqual(image.size, (900,900))
        with self.assertRaisesRegex(DatasetError, "no tracked resize"):
            restore_resize(self.root, "Pictures", "photo.png")
        self.resize()
        restore_resize(self.root, "Pictures", "photo.png")
        with Image.open(self.folder / "photo.png") as image:
            self.assertEqual(image.size, (900,900))
        restore_crop(self.root, "Pictures", "photo.png")
        self.assertEqual(self.image.read_bytes(), self.original)

    def test_restore_crop_after_resize_restores_full_original_and_clears_resize(self) -> None:
        self.save()
        self.resize()
        restore_crop(self.root, "Pictures", "photo.png")
        self.assertEqual(self.image.read_bytes(), self.original)
        self.assertEqual(resize_history(self.root, "Pictures")["files"], [])

    def test_masks_follow_crop_resize_and_separate_restores(self) -> None:
        (self.folder / "masks").mkdir()
        mask = self.folder / "masks/photo.png"
        Image.new("L", (1200,1000), 140).save(mask)
        original = mask.read_bytes()
        self.save()
        crop_mask = mask.read_bytes()
        self.resize()
        with Image.open(mask) as image, Image.open(self.folder / "photo.png") as photo:
            self.assertEqual(image.size, photo.size)
        restore_resize(self.root, "Pictures", "photo.png")
        self.assertEqual(mask.read_bytes(), crop_mask)
        self.resize()
        self.save("1x1", [0,0,900,900], "photo.png")
        with Image.open(mask) as image:
            self.assertEqual(image.size, (900,900))
        restore_crop(self.root, "Pictures", "photo.png")
        self.assertEqual(mask.read_bytes(), original)

    def test_resize_first_mask_then_crop_restores_original_mask(self) -> None:
        (self.folder / "masks").mkdir()
        mask = self.folder / "masks/photo.png"
        Image.new("L", (1200,1000), 140).save(mask)
        original = mask.read_bytes()
        self.resize()
        self.save(filename="photo.png")
        with Image.open(mask) as image:
            self.assertEqual(image.size, (600,800))
        restore_crop(self.root, "Pictures", "photo.png")
        self.assertEqual(mask.read_bytes(), original)

    def test_untracked_same_stem_backup_does_not_block_or_replace_crop_source(self) -> None:
        (self.folder / "originals").mkdir()
        (self.folder / "originals/photo.jpg").write_bytes(self.original)
        self.image.unlink()
        Image.new("RGB", (600,500)).save(self.folder / "photo.png")
        info = crop_info(self.root, "Pictures", "photo.png")
        self.assertEqual((info["width"], info["height"]), (600, 500))
        with Image.open(io.BytesIO(crop_source(self.root, "Pictures", "photo.png"))) as image:
            self.assertEqual(image.size, (600, 500))
        self.save("1x1", [0, 0, 400, 400], "photo.png")
        restore_crop(self.root, "Pictures", "photo.png")
        with Image.open(self.folder / "photo.png") as image:
            self.assertEqual(image.size, (600, 500))
        self.assertEqual((self.folder / "originals/photo.jpg").read_bytes(), self.original)

    def test_same_name_backup_is_preserved_when_resizing_untracked_image(self) -> None:
        (self.folder / "originals").mkdir()
        backup = self.folder / "originals/photo.jpg"
        backup.write_bytes(b"unrelated archived file")
        self.resize()
        self.assertEqual(backup.read_bytes(), b"unrelated archived file")
        self.assertEqual((self.folder / "originals/photo_2.jpg").read_bytes(), self.original)
        restore_resize(self.root, "Pictures", "photo.png")
        self.assertEqual(self.image.read_bytes(), self.original)
        self.assertEqual(backup.read_bytes(), b"unrelated archived file")

    def test_untracked_backup_does_not_block_automatic_crop(self) -> None:
        (self.folder / "originals").mkdir()
        (self.folder / "originals/photo.jpg").write_bytes(self.original)
        called = []
        report = run_crops(self.folder, CropOptions(mode="face", min_face=0),
                           detect=lambda image: called.append(image.size) or [])
        self.assertEqual(report.errors, 0)
        self.assertEqual(called, [(1200, 1000)])

    def test_automatic_face_crop_blocks_downscaled_source(self) -> None:
        self.resize()
        called = []
        report = run_crops(self.folder, CropOptions(mode="face"),
                           detect=lambda image: called.append(image.size) or [FaceBox((0,0,100,100))])
        self.assertEqual(report.errors, 1)
        self.assertEqual(called, [])
        self.assertIn("Restore the pre-resize version", report.results[0]["line"])

    def test_external_changes_and_missing_resize_backup_are_not_ignored(self) -> None:
        self.resize()
        current = self.folder / "photo.png"
        before = current.read_bytes()
        Image.new("RGB", (100,100)).save(current)
        with self.assertRaisesRegex(DatasetError, "changed after resizing"):
            crop_info(self.root, "Pictures", "photo.png")
        current.write_bytes(before)
        (self.folder / "originals/photo.jpg").unlink()
        with self.assertRaisesRegex(DatasetError, "backup is missing"):
            crop_info(self.root, "Pictures", "photo.png")

    def test_resize_failure_rolls_back_crop_and_history(self) -> None:
        self.save()
        current = self.folder / "photo.png"
        before = current.read_bytes()
        import os
        replace = os.replace
        def fail(source, target):
            if Path(target).name == ".image-resizes.json":
                raise OSError("test resize history failure")
            return replace(source, target)
        with patch("src.web.manual_crop.os.replace", side_effect=fail):
            report = run_crops(self.folder, CropOptions(mode="resize", megapixels=0.25))
        self.assertEqual(report.errors, 1)
        self.assertEqual(current.read_bytes(), before)
        self.assertEqual(resize_history(self.root, "Pictures")["files"], [])
        self.assertEqual(crop_info(self.root, "Pictures", "photo.png")["box"], [300,100,900,900])

    def test_resize_rejects_changed_backup_and_mask(self) -> None:
        (self.folder / "masks").mkdir()
        mask = self.folder / "masks/photo.png"
        Image.new("L", (1200,1000), 140).save(mask)
        self.resize()
        Image.new("L", (540,450), 30).save(mask)
        report = run_crops(self.folder, CropOptions(mode="resize", megapixels=0.25))
        self.assertEqual(report.errors, 1)
        self.assertIn("mask changed", report.results[0]["line"])
        restore_resize(self.root, "Pictures", "photo.png")
        self.resize()
        (self.folder / "originals/photo.jpg").write_bytes(b"changed")
        with self.assertRaisesRegex(DatasetError, "backup changed"):
            restore_resize(self.root, "Pictures", "photo.png")

    def test_recrop_failure_keeps_resize_stage_intact(self) -> None:
        self.save()
        self.resize()
        current = self.folder / "photo.png"
        before = current.read_bytes()
        import os
        replace = os.replace
        def fail(source, target):
            if Path(target).name == ".image-resizes.json":
                raise OSError("test re-crop history failure")
            return replace(source, target)
        with patch("src.web.manual_crop.os.replace", side_effect=fail), self.assertRaises(DatasetError):
            self.save("1x1", [0,0,900,900], "photo.png")
        self.assertEqual(current.read_bytes(), before)
        self.assertTrue(crop_info(self.root, "Pictures", "photo.png")["resized"])
        self.assertEqual(crop_info(self.root, "Pictures", "photo.png")["box"], [300,100,900,900])
        restore_resize(self.root, "Pictures", "photo.png")

    def test_tooljobs_restore_all_keeps_crops_and_respects_active_tools(self) -> None:
        self.save()
        Image.new("RGB", (1000,1000)).save(self.folder / "other.png")
        self.resize()
        jobs = ToolJobs(self.root)
        jobs._begin("crop", "Pictures", 2)
        with self.assertRaisesRegex(DatasetError, "Stop dataset tools"):
            jobs.restore_resizes("Pictures")
        jobs._finish("crop", "done")
        result = jobs.restore_resizes("Pictures")
        self.assertEqual(set(result["restored"]), {"photo.png", "other.png"})
        self.assertTrue(crop_info(self.root, "Pictures", "photo.png")["cropped"])
        self.assertEqual(resize_history(self.root, "Pictures")["files"], [])

    def test_automatic_crop_safeguard_runs_before_detector_checks(self) -> None:
        self.resize()
        jobs = ToolJobs(self.root)
        with patch("src.dataset_face_crop.detector_problem") as detector:
            with self.assertRaisesRegex(DatasetError, "Restore the pre-resize version"):
                jobs.start_crops("Pictures", {"mode": "face", "file": "photo.png"})
            detector.assert_not_called()
        self.assertNotEqual(jobs.snapshot("crop")["state"], "running")

    def test_batch_restore_reports_partial_failure_and_preserves_remaining_history(self) -> None:
        Image.new("RGB", (1000, 1000)).save(self.folder / "zzz.png")
        self.resize()
        (self.folder / "originals/zzz.png").unlink()
        with self.assertRaisesRegex(DatasetError, "Restored 1 images; could not restore zzz.png"):
            ToolJobs(self.root).restore_resizes("Pictures")
        self.assertEqual(self.image.read_bytes(), self.original)
        self.assertEqual(resize_history(self.root, "Pictures")["files"], ["zzz.png"])

    def test_crop_and_restore_preserve_original_bytes_and_caption(self) -> None:
        result = self.save()
        self.assertEqual(result, {"file": "photo.png", "width": 600, "height": 800})
        self.assertFalse(self.image.exists())
        self.assertEqual(len(list((self.folder / "originals/manual-crops").glob("*/source.jpg"))), 1)
        with Image.open(self.folder / "photo.png") as image:
            self.assertEqual(image.size, (600, 800))
        detail = dataset_detail(self.root, "Pictures")
        self.assertEqual(len(detail["shots"]), 1)
        self.assertEqual((self.folder / "photo.txt").read_text(), "caption")
        self.assertEqual(restore_crop(self.root, "Pictures", "photo.png")["file"], "photo.jpg")
        self.assertEqual(self.image.read_bytes(), self.original)
        self.assertFalse((self.folder / "photo.png").exists())
        self.save()

    def test_recrop_uses_full_original_and_only_one_backup(self) -> None:
        self.save()
        info = crop_info(self.root, "Pictures", "photo.png")
        self.assertEqual((info["width"], info["height"]), (1200, 1000))
        self.assertTrue(info["cropped"])
        with Image.open(io.BytesIO(crop_source(self.root, "Pictures", "photo.png"))) as source:
            self.assertEqual(source.size, (1200, 1000))
        self.save("4x3", [0, 0, 1200, 900], "photo.png")
        with Image.open(self.folder / "photo.png") as image:
            self.assertEqual(image.size, (1200, 900))
        self.assertEqual(len(list((self.folder / "originals/manual-crops").glob("*/source.jpg"))), 1)
        restore_crop(self.root, "Pictures", "photo.png")
        self.assertEqual(self.image.read_bytes(), self.original)

    def test_masks_are_cropped_and_restored_exactly(self) -> None:
        masks = self.folder / "masks"
        masks.mkdir()
        mask = masks / "photo.png"
        Image.new("L", (1200, 1000), 140).save(mask)
        before = mask.read_bytes()
        self.save()
        with Image.open(mask) as image:
            self.assertEqual(image.size, (600, 800))
        self.save("1x1", [0, 0, 900, 900], "photo.png")
        with Image.open(mask) as image:
            self.assertEqual(image.size, (900, 900))
        restore_crop(self.root, "Pictures", "photo.png")
        self.assertEqual(mask.read_bytes(), before)

    def test_new_mask_is_removed_on_restore_without_original_mask(self) -> None:
        self.save()
        (self.folder / "masks").mkdir()
        mask = self.folder / "masks/photo.png"
        Image.new("L", (600, 800), 255).save(mask)
        with self.assertRaisesRegex(DatasetError, "mask was added"):
            self.save("1x1", [0, 0, 900, 900], "photo.png")
        restore_crop(self.root, "Pictures", "photo.png")
        self.assertFalse(mask.exists())

    def test_invalid_ratios_bounds_and_numbers_do_not_change_source(self) -> None:
        for body in (
            {"ratio": "free", "box": [0, 0, 100, 100]},
            {"ratio": "1x1", "box": [0, 0, 100, 101]},
            {"ratio": "3x4", "box": [-3, 0, 300, 404]},
            {"ratio": "1x1", "box": [0, 0, 1201, 1201]},
            {"ratio": "1x1", "box": [0, 0, 1.5, 1.5]},
            {"ratio": "1x1", "box": [0, 0, float("inf"), 100]},
            {"ratio": "1x1", "box": [False, 0, 100, 100]},
            {"ratio": "1x1", "box": [0, 0, 10 ** 400, 10 ** 400]},
        ):
            with self.subTest(body=body), self.assertRaises(DatasetError):
                save_crop(self.root, "Pictures", "photo.jpg", body)
        self.assertEqual(self.image.read_bytes(), self.original)
        self.assertFalse((self.folder / "originals").exists())

    def test_same_name_png_is_not_overwritten(self) -> None:
        other = self.folder / "photo.png"
        Image.new("RGB", (800, 600)).save(other)
        before = other.read_bytes()
        with self.assertRaisesRegex(DatasetError, "existing image"):
            self.save()
        self.assertEqual(other.read_bytes(), before)
        self.assertEqual(self.image.read_bytes(), self.original)

    def test_changed_image_and_missing_backup_are_reported(self) -> None:
        self.save()
        path = self.folder / "photo.png"
        before = path.read_bytes()
        Image.new("RGB", (600, 800), (255, 0, 0)).save(path)
        with self.assertRaisesRegex(DatasetError, "changed outside"):
            restore_crop(self.root, "Pictures", "photo.png")
        path.write_bytes(before)
        backup = next((self.folder / "originals/manual-crops").glob("*/source.jpg"))
        backup.unlink()
        with self.assertRaisesRegex(DatasetError, "backup is missing"):
            crop_info(self.root, "Pictures", "photo.png")

    def test_mismatched_mask_leaves_every_file_unchanged(self) -> None:
        (self.folder / "masks").mkdir()
        mask = self.folder / "masks/photo.png"
        Image.new("L", (100, 100)).save(mask)
        before = mask.read_bytes()
        with self.assertRaisesRegex(DatasetError, "Align the original mask"):
            self.save()
        self.assertEqual(self.image.read_bytes(), self.original)
        self.assertEqual(mask.read_bytes(), before)
        self.assertFalse((self.folder / "originals").exists())

    def test_write_failure_rolls_back_image_and_backups(self) -> None:
        import os
        replace = os.replace

        def fail(source, target):
            if Path(target).name == ".manual-crops.json":
                raise OSError("test write failure")
            return replace(source, target)

        with patch("src.web.manual_crop.os.replace", side_effect=fail), self.assertRaisesRegex(DatasetError, "test write failure"):
            self.save()
        self.assertEqual(self.image.read_bytes(), self.original)
        self.assertFalse((self.folder / "photo.png").exists())
        self.assertEqual(list((self.folder / "originals/manual-crops").glob("*/source.jpg")), [])

    def test_links_and_traversal_are_rejected(self) -> None:
        with self.assertRaises(DatasetError):
            crop_info(self.root, "Pictures", "../photo.jpg")
        outside = self.root / "outside"
        outside.mkdir()
        (self.folder / "originals").symlink_to(outside, target_is_directory=True)
        with self.assertRaisesRegex(DatasetError, "inside the dataset"):
            self.save()
        self.assertEqual(list(outside.iterdir()), [])

    def test_running_dataset_tool_blocks_manual_edits(self) -> None:
        jobs = ToolJobs(self.root)
        jobs._begin("mask", "Pictures", 1)
        with self.assertRaisesRegex(DatasetError, "Stop dataset tools"):
            jobs.manual_crop("Pictures", "photo.jpg", {"ratio": "1x1", "box": [0, 0, 900, 900]})

    def test_png_original_is_restored_exactly(self) -> None:
        self.image.unlink()
        image = self.folder / "photo.png"
        Image.new("RGBA", (1200, 1000), (30, 60, 90, 120)).save(image)
        original = image.read_bytes()
        self.save(filename="photo.png")
        restore_crop(self.root, "Pictures", "photo.png")
        self.assertEqual(image.read_bytes(), original)

    def test_palette_transparency_is_preserved_in_crop_and_preview(self) -> None:
        self.image.unlink()
        image = Image.new("P", (1200, 1000), 0)
        image.putpalette([30, 60, 90] * 256)
        image.save(self.folder / "photo.png", transparency=0)
        with Image.open(io.BytesIO(crop_source(self.root, "Pictures", "photo.png"))) as preview:
            self.assertEqual(preview.convert("RGBA").getpixel((0, 0))[3], 0)
        self.save(filename="photo.png")
        with Image.open(self.folder / "photo.png") as cropped:
            self.assertEqual(cropped.getpixel((0, 0))[3], 0)

    def test_exif_rotated_image_crops_in_upright_coordinates(self) -> None:
        image = Image.new("RGB", (1000, 1200), (30, 60, 90))
        exif = image.getexif()
        exif[274] = 6
        image.save(self.image, exif=exif)
        original = self.image.read_bytes()
        info = crop_info(self.root, "Pictures", "photo.jpg")
        self.assertEqual((info["width"], info["height"]), (1200, 1000))
        self.save("4x3", [0, 0, 1200, 900])
        with Image.open(self.folder / "photo.png") as cropped:
            self.assertEqual(cropped.size, (1200, 900))
        restore_crop(self.root, "Pictures", "photo.png")
        self.assertEqual(self.image.read_bytes(), original)

    def test_http_crop_source_save_and_restore_routes(self) -> None:
        server = TrainerServer(("127.0.0.1", 0), App(self.root, self.root / "Archives"))
        thread = threading.Thread(target=server.serve_forever, daemon=True)
        thread.start()
        base = f"http://127.0.0.1:{server.server_port}/api/datasets/Pictures/manual-crop/"

        def request(path, method="GET", body=None):
            data = json.dumps(body).encode() if body is not None else None
            with urllib.request.urlopen(urllib.request.Request(
                base + path, data=data, method=method, headers={"Content-Type": "application/json"}
            )) as response:
                return response.read()

        try:
            self.assertFalse(json.loads(request("photo.jpg"))["cropped"])
            with Image.open(io.BytesIO(request("photo.jpg/source"))) as image:
                self.assertEqual(image.size, (1200, 1000))
            saved = json.loads(request("photo.jpg", "PUT", {"ratio": "3x4", "box": [300, 100, 900, 900]}))
            self.assertEqual(saved["file"], "photo.png")
            self.assertTrue(json.loads(request("photo.png"))["cropped"])
            self.resize()
            with urllib.request.urlopen(base.replace("manual-crop/", "resize-history")) as response:
                self.assertEqual(json.loads(response.read())["files"], ["photo.png"])
            with urllib.request.urlopen(urllib.request.Request(
                base.replace("manual-crop/", "resize/restore"),
                data=json.dumps({"file":"photo.png"}).encode(), method="POST",
                headers={"Content-Type":"application/json"},
            )) as response:
                self.assertEqual(json.loads(response.read())["restored"], ["photo.png"])
            self.assertTrue(json.loads(request("photo.png"))["cropped"])
            restored = json.loads(request("photo.png/restore", "POST", {}))
            self.assertEqual(restored["file"], "photo.jpg")
            self.assertEqual(self.image.read_bytes(), self.original)
        finally:
            server.shutdown(); thread.join(3); server.server_close()


if __name__ == "__main__":
    unittest.main()
