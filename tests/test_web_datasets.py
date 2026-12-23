from __future__ import annotations

import json
import io
import sys
import tempfile
import threading
import time
import unittest
import urllib.error
import urllib.parse
import urllib.request
from pathlib import Path
from unittest.mock import patch

REPO = Path(__file__).resolve().parents[1]
if str(REPO) not in sys.path:
    sys.path.insert(0, str(REPO))

from PIL import Image

from src.runtime_config import runtime_config_for_model
from src.web.datasets import (
    DatasetError,
    add_files,
    archive_datasets,
    create_dataset,
    dataset_detail,
    delete_dataset,
    edit_captions,
    read_media,
    list_datasets,
    media_sources,
    preview_mask,
    remove_image,
    replace_captions,
    restore_datasets,
    summarize,
    write_caption,
)
from src.web.server import App, ToolJobs, TrainerServer, warn_missing_trainers, video_thumbnail


def _rgb(path: Path, size: tuple[int, int] = (8, 4)) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    Image.new("RGB", size, (20, 40, 80)).save(path)


class DatasetApiTests(unittest.TestCase):
    def test_auto_split_passes_minimax_mode_to_worker(self) -> None:
        audio = self.root / "Ada" / "voice.wav"
        audio.touch()
        jobs = ToolJobs(self.root)
        done = threading.Event()

        def fake_split(*args, **kwargs):
            self.assertTrue(kwargs["minimax"])
            done.set()
            return {"chunks": 1, "skipped": 0, "errors": 0, "error": "", "stopped": False}

        with patch("src.dataset_audio.split_dataset", side_effect=fake_split):
            jobs.start_audio("Ada", "split", {"stems": ["voice"], "minimax": True})
            self.assertTrue(done.wait(5))
            deadline = time.monotonic() + 5
            while jobs.snapshot("audio")["state"] == "running" and time.monotonic() < deadline:
                time.sleep(0.01)
            self.assertEqual(jobs.snapshot("audio")["state"], "done")

    def test_video_thumbnail_cache_reuses_frames_and_invalidates_on_change(self) -> None:
        import subprocess

        video_thumbnail.cache_clear()
        self.addCleanup(video_thumbnail.cache_clear)
        with patch("src.dataset_audio.ffmpeg_executable", return_value="ffmpeg"), patch(
            "src.web.server.subprocess.run",
            return_value=subprocess.CompletedProcess([], 0, b"jpeg", b""),
        ) as run:
            self.assertEqual(video_thumbnail("/mock.mp4", 1, 10), b"jpeg")
            self.assertEqual(video_thumbnail("/mock.mp4", 1, 10), b"jpeg")
            self.assertEqual(run.call_count, 1)
            video_thumbnail("/mock.mp4", 2, 10)
            self.assertEqual(run.call_count, 2)

    def test_launch_trainer_check_warns_without_installing(self) -> None:
        with patch("src.web.server.trainer_status", return_value={
            "musubi-main": {"configured": False, "label": "Musubi", "path": "/missing"},
            "sd-scripts": {"configured": True, "label": "sd-scripts", "path": "/linked"},
        }), patch("src.trainers_bootstrap.clone_backend_repo") as clone:
            with self.assertLogs("src.web.server", level="WARNING") as captured:
                warn_missing_trainers()
            clone.assert_not_called()
        self.assertEqual(len(captured.output), 1)
        self.assertIn("Auto-Download", captured.output[0])

    def setUp(self) -> None:
        self._tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self._tmp.cleanup)
        self.root = Path(self._tmp.name) / "Datasets"
        self.archives = Path(self._tmp.name) / "Archives" / "Datasets"
        self.root.mkdir()
        _rgb(self.root / "Ada" / "0001.png", (10, 20))
        _rgb(self.root / "Ada" / "0001-masklabel.png")
        (self.root / "Ada" / "0001.txt").write_text("soft light", encoding="utf-8")

    def test_caption_activity_reports_preparation_and_success_only_after_inference(self) -> None:
        _rgb(self.root / "Ada" / "0002.png")
        first = threading.Event()
        release_first = threading.Event()
        second = threading.Event()
        release_second = threading.Event()
        jobs = ToolJobs(self.root)

        def fake_caption(*args, **kwargs):
            if not first.is_set():
                first.set()
                if not release_first.wait(5):
                    raise RuntimeError("Test timed out")
            else:
                second.set()
                if not release_second.wait(5):
                    raise RuntimeError("Test timed out")
            return "caption"

        with patch("src.web.server.caption_image", side_effect=fake_caption):
            try:
                jobs.start_captions("Ada", "florence-promptgen", "Caption", False, None, "")
                self.assertTrue(first.wait(5))
                snapshot = jobs.snapshot("caption")
                self.assertIn("Preparing Florence-2 PromptGen", snapshot["message"])
                self.assertEqual(snapshot["done"], 0)
                release_first.set()
                self.assertTrue(second.wait(5))
                snapshot = jobs.snapshot("caption")
                self.assertIn("Florence-2 PromptGen ready", snapshot["message"])
                self.assertEqual(snapshot["done"], 1)
            finally:
                release_first.set()
                release_second.set()
            deadline = time.monotonic() + 5
            while jobs.snapshot("caption")["state"] == "running" and time.monotonic() < deadline:
                time.sleep(0.01)
            self.assertEqual(jobs.snapshot("caption")["state"], "done")

    def test_caption_cancellation_reports_actual_completed_count(self) -> None:
        _rgb(self.root / "Ada" / "0002.png")
        started = threading.Event()
        release = threading.Event()
        jobs = ToolJobs(self.root)

        def fake_caption(*args, **kwargs):
            started.set()
            if not release.wait(5):
                raise RuntimeError("Test timed out")
            return "caption"

        with patch("src.web.server.caption_image", side_effect=fake_caption):
            try:
                jobs.start_captions("Ada", "florence-promptgen", "Caption", False, None, "")
                self.assertTrue(started.wait(5))
                jobs.cancel("caption")
            finally:
                release.set()
            deadline = time.monotonic() + 5
            while jobs.snapshot("caption")["state"] == "running" and time.monotonic() < deadline:
                time.sleep(0.01)
            snapshot = jobs.snapshot("caption")
            self.assertEqual(snapshot["state"], "done")
            self.assertEqual(snapshot["message"], "Stopped after 1.")
            self.assertEqual(snapshot["done"], 1)
            self.assertEqual(snapshot["total"], 2)

    def test_sidecar_is_moved_into_the_mask_folder(self) -> None:
        summary = summarize(self.root / "Ada")
        self.assertEqual(summary["images"], 1)
        self.assertEqual(summary["masks"], 1)
        self.assertEqual(summary["preview_masks"], 1)
        self.assertFalse((self.root / "Ada" / "0001-masklabel.png").exists())
        self.assertTrue((self.root / "Ada" / "masks" / "0001.png").is_file())
        self.assertIsNotNone(preview_mask(self.root / "Ada", self.root / "Ada" / "0001.png"))

    def test_media_library_preview_matches_first_dataset_item(self) -> None:
        folder = self.root / "Clips"
        folder.mkdir()
        (folder / "first.mp4").write_bytes(b"video")
        (folder / "audio.wav").write_bytes(b"RIFF")
        video = summarize(folder)
        self.assertEqual(video["preview_video"], "")
        self.assertEqual(video["preview"], "audio")
        (folder / "first.mp4").unlink()
        audio = summarize(folder)
        self.assertEqual(audio["preview"], "audio")
        self.assertEqual(audio["preview_video"], "")

    def test_video_and_audio_items_share_alphabetical_order(self) -> None:
        folder = self.root / "Clips"
        folder.mkdir()
        (folder / "musubi.kind").write_text("video", encoding="utf-8")
        for name in ("Zebra.mp4", "Beta_audio.wav", "alpha.mp4"):
            (folder / name).write_bytes(b"media")
        self.assertEqual([path.name for path in media_sources(folder)], ["alpha.mp4", "Beta_audio.wav", "Zebra.mp4"])

    def test_delete_dataset_removes_only_selected_folder(self) -> None:
        create_dataset(self.root, "Keep")
        delete_dataset(self.root, "Ada")
        self.assertFalse((self.root / "Ada").exists())
        self.assertTrue((self.root / "Keep").is_dir())
        for name in ("..", "../outside"):
            with self.assertRaises(DatasetError):
                delete_dataset(self.root, name)
        (self.root / "Linked").symlink_to(self.root / "Keep", target_is_directory=True)
        with self.assertRaises(DatasetError):
            delete_dataset(self.root, "Linked")
        self.assertTrue((self.root / "Keep").is_dir())

    def test_mask_job_reports_progress_and_preserves_cancelled_count(self) -> None:
        import numpy as np

        _rgb(self.root / "Ada" / "0002.png")
        reached_second = threading.Event()
        release_second = threading.Event()

        class FakeSegmenter:
            calls = 0

            def classes(self, image: Image.Image) -> np.ndarray:
                self.calls += 1
                if self.calls == 2:
                    reached_second.set()
                    if not release_second.wait(5):
                        raise RuntimeError("Test timed out")
                planes = np.zeros((image.height, image.width, 6), dtype=np.float32)
                planes[:, :, 2] = 1.0
                return planes

        _rgb(self.root / "Ada" / "0003.png")
        jobs = ToolJobs(self.root)
        with patch("src.dataset_masks.open_segmenter", return_value=FakeSegmenter()):
            try:
                jobs.start_masks("Ada", "person", 0.1, False)
                self.assertTrue(reached_second.wait(5))
                snapshot = jobs.snapshot("mask")
                self.assertEqual((snapshot["state"], snapshot["done"], snapshot["total"]), ("running", 1, 3))
                jobs.cancel("mask")
            finally:
                release_second.set()
            deadline = time.monotonic() + 5
            while jobs.snapshot("mask")["state"] == "running" and time.monotonic() < deadline:
                time.sleep(0.01)
            snapshot = jobs.snapshot("mask")
        self.assertEqual((snapshot["state"], snapshot["done"], snapshot["total"]), ("done", 2, 3))
        self.assertIn("Stopped.", snapshot["message"])
        self.assertTrue((self.root / "Ada" / "masks" / "0001.png").is_file())
        self.assertTrue((self.root / "Ada" / "masks" / "0002.png").is_file())
        self.assertFalse((self.root / "Ada" / "masks" / "0003.png").exists())

    def test_mask_job_reports_segmenter_failure_after_first_image(self) -> None:
        import numpy as np

        _rgb(self.root / "Ada" / "0002.png")

        class FakeSegmenter:
            calls = 0

            def classes(self, image: Image.Image) -> np.ndarray:
                self.calls += 1
                if self.calls == 2:
                    raise RuntimeError("Segmenter failed")
                planes = np.zeros((image.height, image.width, 6), dtype=np.float32)
                planes[:, :, 2] = 1.0
                return planes

        jobs = ToolJobs(self.root)
        with patch("src.dataset_masks.open_segmenter", return_value=FakeSegmenter()):
            jobs.start_masks("Ada", "person", 0.1, False)
            deadline = time.monotonic() + 5
            while jobs.snapshot("mask")["state"] == "running" and time.monotonic() < deadline:
                time.sleep(0.01)
            snapshot = jobs.snapshot("mask")
        self.assertEqual((snapshot["state"], snapshot["done"], snapshot["total"]), ("error", 1, 2))
        self.assertIn("Segmenter failed", snapshot["message"])
        self.assertTrue((self.root / "Ada" / "masks" / "0001.png").is_file())
        self.assertFalse((self.root / "Ada" / "masks" / "0002.png").exists())

    def test_mask_http_single_generation_clear_and_clear_all(self) -> None:
        import numpy as np

        dataset = self.root / "Ada"
        _rgb(dataset / "0002.png")
        _rgb(dataset / "masks" / "0001.png")
        _rgb(dataset / "masks" / "0002.png")
        before_second = (dataset / "masks" / "0002.png").read_bytes()

        class FakeSegmenter:
            def classes(self, image: Image.Image) -> np.ndarray:
                planes = np.zeros((image.height, image.width, 6), dtype=np.float32)
                planes[:, :, 2] = 1.0
                return planes

        app = App(self.root, self.archives)
        server = TrainerServer(("127.0.0.1", 0), app)
        thread = threading.Thread(target=server.serve_forever, daemon=True)
        thread.start()
        self.addCleanup(server.server_close)
        self.addCleanup(server.shutdown)
        base = f"http://127.0.0.1:{server.server_address[1]}/api/datasets/Ada/masks"

        def request(url: str, method: str, body: dict | None = None) -> dict:
            data = json.dumps(body).encode() if body is not None else None
            req = urllib.request.Request(url, data=data, method=method, headers={"Content-Type": "application/json"})
            with urllib.request.urlopen(req) as response:
                return json.load(response)

        with patch("src.dataset_masks.open_segmenter", return_value=FakeSegmenter()):
            request(base, "POST", {"file": "0001.png", "overwrite": True})
            deadline = time.monotonic() + 5
            while app.jobs.snapshot("mask")["state"] == "running" and time.monotonic() < deadline:
                time.sleep(0.01)
        result = app.jobs.snapshot("mask")
        self.assertEqual((result["state"], result["done"], result["total"]), ("done", 1, 1))
        with Image.open(dataset / "masks" / "0001.png") as mask:
            self.assertEqual(mask.getpixel((0, 0)), 255)
        self.assertEqual((dataset / "masks" / "0002.png").read_bytes(), before_second)
        request(base + "/0001.png", "DELETE")
        self.assertFalse((dataset / "masks" / "0001.png").exists())
        self.assertFalse((dataset / "0001-masklabel.png").exists())
        self.assertTrue((dataset / "masks" / "0002.png").exists())
        self.assertTrue((dataset / "0001.png").exists())
        self.assertTrue((dataset / "0001.txt").exists())
        with self.assertRaises(urllib.error.HTTPError) as missing:
            request(base, "POST", {"file": "../0001.png"})
        self.assertEqual(missing.exception.code, 404)
        request(base, "DELETE")
        self.assertFalse((dataset / "masks" / "0002.png").exists())
        self.assertTrue((dataset / "0002.png").exists())

    def test_selected_tools_keep_unselected_files_unchanged(self) -> None:
        import numpy as np

        dataset = self.root / "Ada"
        _rgb(dataset / "0002.jpg", (2000, 1500))
        _rgb(dataset / "0003.png", (1600, 1200))
        (dataset / "0002.txt").write_text("soft light", encoding="utf-8")
        unselected = {file: (dataset / file).read_bytes() for file in ("0001.png", "0001.txt", "0001-masklabel.png")}
        original_jpeg = (dataset / "0002.jpg").read_bytes()
        app = App(self.root, self.archives)
        server = TrainerServer(("127.0.0.1", 0), app)
        threading.Thread(target=server.serve_forever, daemon=True).start()
        self.addCleanup(server.server_close)
        self.addCleanup(server.shutdown)
        base = f"http://127.0.0.1:{server.server_address[1]}/api/datasets/Ada/"

        def request(path: str, body: dict | None = None, method: str = "POST") -> dict:
            data = json.dumps(body).encode() if body is not None else None
            req = urllib.request.Request(base + path, data=data, method=method,
                                         headers={"Content-Type": "application/json"})
            with urllib.request.urlopen(req) as response:
                return json.load(response)

        def wait(kind: str) -> dict:
            deadline = time.monotonic() + 5
            while app.jobs.snapshot(kind)["state"] == "running" and time.monotonic() < deadline:
                time.sleep(0.01)
            result = app.jobs.snapshot(kind)
            self.assertEqual(result["state"], "done", result)
            return result

        request("text", {"files": ["0002.jpg"], "prefix": "portrait", "write": True})
        self.assertEqual((dataset / "0002.txt").read_text(), "portrait, soft light")
        result = request("duplicates", {"files": ["0001.png", "0003.png"]})
        for group in result["groups"]:
            self.assertNotIn("0002.jpg", [group["keep"]["file"], *[item["file"] for item in group["copies"]]])
        self.assertTrue(result["groups"])

        class FakeSegmenter:
            def classes(self, image: Image.Image) -> np.ndarray:
                planes = np.zeros((image.height, image.width, 6), dtype=np.float32)
                planes[:, :, 2] = 1.0
                return planes

        with patch("src.dataset_masks.open_segmenter", return_value=FakeSegmenter()):
            request("masks", {"files": ["0003.png"], "overwrite": True})
            self.assertEqual(wait("mask")["total"], 1)
        self.assertTrue((dataset / "masks/0003.png").exists())
        request("masks", {"files": ["0003.png"]}, "DELETE")
        self.assertFalse((dataset / "masks/0003.png").exists())

        request("crops", {"files": ["0002.jpg", "0003.png"], "mode": "resize", "megapixels": 0.25})
        self.assertEqual(wait("crop")["total"], 2)
        with Image.open(dataset / "0002.png") as image:
            self.assertAlmostEqual(image.width * image.height / 1_000_000, 0.25, delta=0.002)
        history = request("resize-history", method="GET")
        self.assertEqual(history["originals"]["0002.png"], "0002.jpg")
        result = request("resize/restore", {"files": ["0002.png"]})
        self.assertEqual(result["renamed"], {"0002.png": "0002.jpg"})
        self.assertEqual((dataset / "0002.jpg").read_bytes(), original_jpeg)
        self.assertEqual(request("resize-history", method="GET")["files"], ["0003.png"])
        for file, before in unselected.items():
            self.assertEqual((dataset / file).read_bytes(), before, file)

        for files in ([], None, "0001.png", [1], ["../0001.png"], ["0001.png", "missing.png"]):
            for path in ("text", "duplicates", "masks", "crops", "resize/restore"):
                with self.subTest(path=path, files=files), self.assertRaises(urllib.error.HTTPError) as error:
                    request(path, {"files": files, "prefix": "bad", "write": True, "mode": "resize"})
                self.assertIn(error.exception.code, (400, 404))
                error.exception.close()
        self.assertEqual((dataset / "0001.txt").read_bytes(), unselected["0001.txt"])

    def test_clear_masks_rejects_running_generation(self) -> None:
        jobs = ToolJobs(self.root)
        jobs._begin("mask", "Ada", 1)
        with self.assertRaises(DatasetError):
            jobs.clear_masks("Ada", "0001.png")
        with self.assertRaises(DatasetError):
            jobs.clear_masks("Ada")
        self.assertTrue((self.root / "Ada" / "0001-masklabel.png").exists())

    def test_regenerate_mask_preview_is_undoable_without_writing(self) -> None:
        import numpy as np

        dataset = self.root / "Ada"
        original = (dataset / "0001-masklabel.png").read_bytes()
        app = App(self.root, self.archives)
        server = TrainerServer(("127.0.0.1", 0), app)
        threading.Thread(target=server.serve_forever, daemon=True).start()
        self.addCleanup(server.server_close)
        self.addCleanup(server.shutdown)
        url = f"http://127.0.0.1:{server.server_address[1]}/api/datasets/Ada/masks/0001.png/regenerate"
        request = urllib.request.Request(url, data=json.dumps({"kind": "person", "floor": 0.1}).encode(),
                                         headers={"Content-Type": "application/json"}, method="POST")

        class FakeSegmenter:
            def classes(self, image):
                result = np.zeros((image.height, image.width, 6), dtype=np.float32)
                result[..., 0] = 1
                result[:, :5, 0] = 0
                return result

        with patch("src.dataset_masks.open_segmenter", return_value=FakeSegmenter()):
            with urllib.request.urlopen(request) as response:
                self.assertEqual(response.headers.get_content_type(), "image/png")
                with Image.open(io.BytesIO(response.read())) as mask:
                    self.assertEqual((mask.size, mask.getpixel((0, 0)), mask.getpixel((9, 0))), ((10, 20), 255, 26))
        self.assertEqual((dataset / "0001-masklabel.png").read_bytes(), original)
        self.assertFalse((dataset / "masks" / "0001.png").exists())
        app.jobs._begin("mask", "Ada", 1)
        with self.assertRaises(urllib.error.HTTPError) as error:
            urllib.request.urlopen(request)
        self.assertEqual(error.exception.code, 409)
        error.exception.close()

    def test_edit_mask_http_saves_grayscale_and_rejects_invalid_or_busy(self) -> None:
        dataset = self.root / "Ada"
        app = App(self.root, self.archives)
        server = TrainerServer(("127.0.0.1", 0), app)
        threading.Thread(target=server.serve_forever, daemon=True).start()
        self.addCleanup(server.server_close)
        self.addCleanup(server.shutdown)
        base = f"http://127.0.0.1:{server.server_address[1]}/api/datasets/Ada/masks/"

        def png(size: tuple[int, int], value: int) -> bytes:
            data = io.BytesIO()
            Image.new("L", size, value).save(data, format="PNG")
            return data.getvalue()

        def put(filename: str, data: bytes) -> None:
            request = urllib.request.Request(base + filename, data=data, method="PUT",
                                             headers={"Content-Type": "image/png"})
            with urllib.request.urlopen(request) as response:
                self.assertEqual(json.load(response), {"ok": True})

        put("0001.png", png((10, 20), 128))
        target = dataset / "masks" / "0001.png"
        with Image.open(target) as mask:
            self.assertEqual((mask.mode, mask.size, mask.getpixel((0, 0))), ("L", (10, 20), 128))
        self.assertFalse((dataset / "0001-masklabel.png").exists())
        before = target.read_bytes()
        for filename, data, code in (
            ("0001.png", png((2, 2), 0), 400),
            ("0001.png", b"not a png", 400),
            ("%2E%2E%2F0001.png", png((10, 20), 0), 404),
        ):
            with self.subTest(filename=filename), self.assertRaises(urllib.error.HTTPError) as error:
                put(filename, data)
            self.assertEqual(error.exception.code, code)
            error.exception.close()
            self.assertEqual(target.read_bytes(), before)
        app.jobs._begin("mask", "Ada", 1)
        with self.assertRaises(urllib.error.HTTPError) as error:
            put("0001.png", png((10, 20), 0))
        self.assertEqual(error.exception.code, 409)
        error.exception.close()
        self.assertEqual(target.read_bytes(), before)

    def test_edit_mask_uses_upright_dimensions_and_keeps_black(self) -> None:
        from src.web.datasets import save_edited_mask

        image = self.root / "Ada" / "rotated.jpg"
        exif = Image.Exif()
        exif[274] = 6
        Image.new("RGB", (4, 8)).save(image, exif=exif)
        payload = io.BytesIO()
        Image.new("L", (8, 4), 0).save(payload, format="PNG")
        save_edited_mask(self.root, "Ada", image.name, payload.getvalue())
        with Image.open(self.root / "Ada" / "masks" / "rotated.png") as mask:
            self.assertEqual((mask.mode, mask.size, mask.getextrema()), ("L", (8, 4), (0, 0)))

    def test_krea2_mask_validation_distinguishes_size_from_mode(self) -> None:
        from src.krea2_masked_loss import mask_sources

        dataset = self.root / "Ada"
        image_dir = self.root / "validation-images"
        image_dir.mkdir()
        _rgb(image_dir / "one.png", (10, 20))
        masks = image_dir / "masks"
        masks.mkdir()
        config = dataset / "validation.toml"
        config.write_text(f'[[datasets]]\nimage_directory = "{image_dir.as_posix()}"\n')
        target = masks / "one.png"
        Image.new("L", (8, 16), 128).save(target)
        with self.assertRaisesRegex(RuntimeError, r"has size \(8, 16\); expected image size \(10, 20\)"):
            mask_sources(config)
        Image.new("RGB", (10, 20)).save(target)
        with self.assertRaisesRegex(RuntimeError, "has mode RGB; expected grayscale"):
            mask_sources(config)
        Image.new("L", (10, 20), 128).save(target)
        self.assertEqual(mask_sources(config)[0][:2], (image_dir / "one.png", target))

    def test_edit_mask_composites_transparency_over_black(self) -> None:
        from src.web.datasets import save_edited_mask

        payload = io.BytesIO()
        Image.new("RGBA", (10, 20), (255, 255, 255, 128)).save(payload, format="PNG")
        save_edited_mask(self.root, "Ada", "0001.png", payload.getvalue())
        with Image.open(self.root / "Ada" / "masks" / "0001.png") as mask:
            self.assertEqual((mask.mode, mask.getpixel((0, 0))), ("L", 128))

    def test_caption_and_mask_stop_can_close_when_idle_or_finished(self) -> None:
        jobs = ToolJobs(self.root)
        for kind in ("mask", "caption"):
            with self.subTest(kind=kind):
                with self.assertRaises(DatasetError):
                    jobs.cancel(kind)
                self.assertEqual(jobs.cancel(kind, allow_idle=True)["state"], "idle")
                jobs._begin(kind, "Ada", 1)
                self.assertEqual(jobs.cancel(kind, allow_idle=True)["message"], "Stopping…")
                self.assertTrue(jobs._cancelled(kind))
                jobs._finish(kind, "Stopped.")
                self.assertEqual(jobs.cancel(kind, allow_idle=True)["state"], "done")

    def test_idle_stop_http_is_optional_for_caption_and_masks(self) -> None:
        server = TrainerServer(("127.0.0.1", 0), App(self.root, self.archives))
        threading.Thread(target=server.serve_forever, daemon=True).start()
        self.addCleanup(server.server_close)
        self.addCleanup(server.shutdown)
        for kind in ("captions", "masks"):
            url = f"http://127.0.0.1:{server.server_address[1]}/api/datasets/jobs/{kind}/cancel"
            for allow_idle in (True, False):
                request = urllib.request.Request(
                    url, data=json.dumps({"allow_idle": allow_idle}).encode(),
                    headers={"Content-Type": "application/json"}, method="POST",
                )
                if allow_idle:
                    with urllib.request.urlopen(request) as response:
                        self.assertEqual(json.load(response)["state"], "idle")
                else:
                    with self.assertRaises(urllib.error.HTTPError) as error:
                        urllib.request.urlopen(request)
                    self.assertEqual(error.exception.code, 400)

    def test_caption_round_trip_and_replace(self) -> None:
        write_caption(self.root, "Ada", "0001", "soft light, plain wall")
        self.assertEqual((self.root / "Ada" / "0001.txt").read_text(encoding="utf-8"), "soft light, plain wall")
        updated = replace_captions(self.root, "Ada", "plain wall", "studio")
        self.assertEqual(updated, 1)
        detail = dataset_detail(self.root, "Ada")
        self.assertEqual(detail["shots"][0]["caption"], "soft light, studio")
        self.assertEqual(detail["shots"][0]["w"], 10)
        self.assertEqual(detail["shots"][0]["h"], 20)

    def test_remove_drops_the_sidecar(self) -> None:
        remove_image(self.root, "Ada", "0001")
        self.assertFalse((self.root / "Ada" / "0001.png").exists())
        self.assertFalse((self.root / "Ada" / "0001-masklabel.png").exists())
        self.assertEqual(summarize(self.root / "Ada")["images"], 0)

    def test_removing_selected_clips_keeps_other_clips_and_discards_selected_backups(self) -> None:
        from src.dataset_audio import ensure_backup, has_backup

        folder = self.root / "Voice"
        folder.mkdir()
        clips = [folder / f"clip_{index}.wav" for index in range(3)]
        with patch("src.dataset_audio.workspace_root", return_value=self.root.parent):
            for clip in clips:
                clip.write_bytes(b"audio")
                clip.with_suffix(".txt").write_text(clip.stem)
                ensure_backup(folder, clip)
            for clip in clips[:2]:
                remove_image(self.root, "Voice", clip.stem)
                self.assertFalse(clip.exists())
                self.assertFalse(clip.with_suffix(".txt").exists())
                self.assertFalse(has_backup(folder, clip))
            self.assertEqual(clips[2].read_bytes(), b"audio")
            self.assertEqual(clips[2].with_suffix(".txt").read_text(), clips[2].stem)
            self.assertTrue(has_backup(folder, clips[2]))

    def test_existing_media_stems_support_spaces_unicode_and_glob_characters(self) -> None:
        stem = "A photo [1].part？"
        image = self.root / "Ada" / f"{stem}.png"
        _rgb(image)
        mask = self.root / "Ada" / "masks" / f"{stem}.png"
        _rgb(mask)
        sidecar = self.root / "Ada" / f"{stem}-masklabel.txt"
        sidecar.write_text("sidecar", encoding="utf-8")
        unrelated = self.root / "Ada" / "A photo 1.part？-masklabel.txt"
        unrelated.write_text("keep", encoding="utf-8")

        write_caption(self.root, "Ada", stem, "new caption")
        self.assertEqual(image.with_suffix(".txt").read_text(encoding="utf-8"), "new caption")
        remove_image(self.root, "Ada", stem)
        self.assertFalse(image.exists())
        self.assertFalse(mask.exists())
        self.assertFalse(sidecar.exists())
        self.assertTrue(unrelated.exists())
        for invalid in ("../0001", "/0001", "missing", r"..\0001"):
            with self.subTest(stem=invalid), self.assertRaises(DatasetError):
                write_caption(self.root, "Ada", invalid, "invalid")

    def test_http_masks_support_real_image_filenames(self) -> None:
        stems = ["a photo", "video_snapshot_01.35.295", "name [1]？"]
        for stem in stems:
            _rgb(self.root / "Ada" / f"{stem}.jpg")
            _rgb(self.root / "Ada" / "masks" / f"{stem}.png")
        server = TrainerServer(("127.0.0.1", 0), App(self.root, self.archives))
        thread = threading.Thread(target=server.serve_forever, daemon=True)
        thread.start()
        self.addCleanup(server.server_close)
        self.addCleanup(server.shutdown)
        base = f"http://127.0.0.1:{server.server_address[1]}/media/Ada/mask/"
        for stem in stems:
            with self.subTest(stem=stem), urllib.request.urlopen(base + urllib.parse.quote(stem, safe="")) as response:
                self.assertEqual(response.headers.get("Content-Type"), "image/png")
                self.assertTrue(response.read().startswith(b"\x89PNG"))
        with self.assertRaises(urllib.error.HTTPError) as error:
            urllib.request.urlopen(base + urllib.parse.quote("../0001", safe=""))
        self.assertEqual(error.exception.code, 404)
        error.exception.close()

    def test_browser_favicon_requests_have_an_icon(self) -> None:
        server = TrainerServer(("127.0.0.1", 0), App(self.root, self.archives))
        thread = threading.Thread(target=server.serve_forever, daemon=True)
        thread.start()
        self.addCleanup(server.server_close)
        self.addCleanup(server.shutdown)
        base = f"http://127.0.0.1:{server.server_address[1]}"
        for path in ("/favicon.ico", "/mask-toggle.png"):
            with self.subTest(path=path), urllib.request.urlopen(base + path) as response:
                self.assertEqual(response.status, 200)
                self.assertEqual(response.headers.get("Content-Type"), "image/png")
                self.assertTrue(response.read().startswith(b"\x89PNG"))
        with urllib.request.urlopen(base) as response:
            self.assertIn(b'<link rel="icon" type="image/png" href="/mask-toggle.png">', response.read())

    def test_media_supports_ranges_and_cached_video_thumbnails(self) -> None:
        folder = self.root / "Video"
        folder.mkdir()
        (folder / "clip.mp4").write_bytes(b"0123456789")
        server = TrainerServer(("127.0.0.1", 0), App(self.root, self.archives))
        threading.Thread(target=server.serve_forever, daemon=True).start()
        self.addCleanup(server.server_close)
        self.addCleanup(server.shutdown)
        base = f"http://127.0.0.1:{server.server_address[1]}/media/Video"
        for spec, expected in (("bytes=2-5", b"2345"), ("bytes=-3", b"789"), ("bytes=7-", b"789")):
            request = urllib.request.Request(base + "/clip.mp4", headers={"Range": spec})
            with urllib.request.urlopen(request) as response:
                self.assertEqual(response.status, 206)
                self.assertEqual(response.read(), expected)
        with patch("src.web.server.video_thumbnail", return_value=b"jpeg") as thumbnail:
            with urllib.request.urlopen(base + "/thumbnail/clip.mp4") as response:
                self.assertEqual(response.headers["Content-Type"], "image/jpeg")
                self.assertEqual(response.read(), b"jpeg")
            thumbnail.assert_called_once()

    def test_archive_and_restore(self) -> None:
        create_dataset(self.root, "NewSet")
        archive_datasets(self.root, self.archives, ["Ada"])
        self.assertFalse((self.root / "Ada").exists())
        self.assertTrue((self.archives / "Ada" / "0001.png").is_file())
        restore_datasets(self.root, self.archives, ["Ada"])
        self.assertTrue((self.root / "Ada" / "0001.png").is_file())

    def test_text_edit_previews_before_it_writes(self) -> None:
        preview = edit_captions(self.root, "Ada", find="Soft", replacement="Hard", ignore_case=True, write=False)
        self.assertEqual(preview["changed"], 1)
        self.assertEqual((self.root / "Ada" / "0001.txt").read_text(encoding="utf-8"), "soft light")
        applied = edit_captions(self.root, "Ada", prefix="studio", trigger="soft light", write=True)
        self.assertEqual(applied["changed"], 1)
        self.assertEqual((self.root / "Ada" / "0001.txt").read_text(encoding="utf-8"), "soft light, studio")
        again = edit_captions(self.root, "Ada", prefix="studio", trigger="soft light", write=True)
        self.assertEqual(again["changed"], 0)

    def test_text_preview_highlights_changed_words_and_preserves_full_caption(self) -> None:
        path = self.root / "Ada" / "0001.txt"
        original = "The image shows a woman.\n" + "More description. " * 20 + "An image."
        path.write_text(original, encoding="utf-8")
        result = edit_captions(self.root, "Ada", find="image", replacement="photo")
        segments = result["samples"][0]["segments"]
        self.assertEqual("".join(part["text"] for part in segments), original.replace("image", "photo"))
        self.assertEqual([part["text"] for part in segments if part["changed"]], ["photo", "photo"])
        self.assertEqual(path.read_text(encoding="utf-8"), original)
        added = edit_captions(self.root, "Ada", prefix="portrait", suffix="soft light")
        self.assertIn("portrait", "".join(part["text"] for part in added["samples"][0]["segments"] if part["changed"]))
        removed = edit_captions(self.root, "Ada", find="image", replacement="")
        self.assertEqual("".join(part["text"] for part in removed["samples"][0]["segments"]), original.replace("image", ""))

    def test_create_remembers_the_media_kind(self) -> None:
        created = create_dataset(self.root, "Voice", "audio")
        self.assertEqual(created["media"], "audio")
        self.assertEqual((self.root / "Voice" / "musubi.kind").read_text(encoding="utf-8").strip(), "audio")
        (self.root / "Voice" / "take.wav").write_bytes(b"RIFF")
        (self.root / "Voice" / "take.txt").write_text("hello", encoding="utf-8")
        edited = edit_captions(self.root, "Voice", find="hello", replacement="there", write=True)
        self.assertEqual(edited["changed"], 1)
        self.assertEqual((self.root / "Voice" / "take.txt").read_text(encoding="utf-8"), "there")
        heard = self.root / "Heard"
        heard.mkdir()
        (heard / "a.wav").write_bytes(b"RIFF")
        self.assertEqual(read_media(heard), "audio")
        reel = self.root / "Reel"
        reel.mkdir()
        (reel / "a.mp4").write_bytes(b"mp4")
        self.assertEqual(read_media(reel), "video")
        self.assertEqual(read_media(self.root / "Ada"), "image")

    def test_external_folders_are_discovered_and_empty_folders_infer_later(self) -> None:
        for name, filename, kind in (
            ("Image set (v2)", "photo.png", "image"),
            ("Voix été [1]", "take.WAV", "audio"),
            ("Video set.2", "clip.MP4", "video"),
        ):
            folder = self.root / name
            folder.mkdir()
            before = {item["name"]: item for item in list_datasets(self.root)}[name]
            self.assertTrue(before["empty"])
            if kind == "image":
                _rgb(folder / filename)
            else:
                (folder / filename).write_bytes(b"media")
            after = {item["name"]: item for item in list_datasets(self.root)}[name]
            self.assertFalse(after["empty"])
            self.assertEqual(after["media"], kind)
            self.assertEqual(dataset_detail(self.root, name)["shots"][0]["file"], filename)
            self.assertFalse((folder / "musubi.kind").exists())

    def test_untyped_empty_dataset_accepts_audio_or_video_uploads(self) -> None:
        for kind, filename in (("audio", "take.wav"), ("video", "clip.mp4")):
            name = f"Empty {kind}"
            created = create_dataset(self.root, name)
            self.assertTrue(created["empty"])
            self.assertFalse((self.root / name / "musubi.kind").exists())
            result = add_files(self.root, name, [(filename, b"media")])
            self.assertEqual(result["saved"], [filename])
            self.assertEqual(read_media(self.root / name), kind)
            self.assertFalse(summarize(self.root / name)["empty"])
        create_dataset(self.root, "Explicit", "audio")
        with self.assertRaises(DatasetError):
            add_files(self.root, "Explicit", [("clip.mp4", b"video")])

    def test_external_dataset_names_still_reject_paths_and_hidden_folders(self) -> None:
        for name in ("..", "../outside", "nested/folder", "nested\\folder", ".hidden", "bad\nname"):
            with self.subTest(name=name), self.assertRaises(DatasetError):
                create_dataset(self.root, name)
        outside = Path(self._tmp.name) / "Outside"
        outside.mkdir()
        (self.root / "Linked outside").symlink_to(outside, target_is_directory=True)
        self.assertNotIn("Linked outside", [item["name"] for item in list_datasets(self.root)])

    def test_audio_card_points_at_the_first_clip(self) -> None:
        voice = self.root / "Voice"
        voice.mkdir()
        (voice / "b.wav").write_bytes(b"RIFF")
        (voice / "a.wav").write_bytes(b"RIFF")
        summary = summarize(voice)
        self.assertEqual(summary["media"], "audio")
        self.assertEqual(summary["preview"], "a")
        self.assertEqual(summary["thumb"], "")

    def test_add_files_keeps_only_the_dataset_type(self) -> None:
        create_dataset(self.root, "Voice", "audio")
        saved = add_files(self.root, "Voice", [("take.wav", b"RIFF"), ("photo.png", b"nope"), ("../escape.wav", b"no")])
        self.assertEqual(saved["saved"], ["take.wav"])
        self.assertIn("photo.png", saved["rejected"])
        self.assertTrue((self.root / "Voice" / "take.wav").is_file())
        self.assertFalse((self.root / "escape.wav").exists())

    def test_rejects_a_path_name(self) -> None:
        with self.assertRaises(DatasetError):
            dataset_detail(self.root, "../Ada")

    def test_ltx_uses_the_musubi_checkout(self) -> None:
        settings = {
            "trainers_root": "/tmp/trainers",
            "musubi_main_dir": "/tmp/trainers/musubi-main",
            "musubi_ltx_dir": "/tmp/trainers/musubi-ltx",
            "sd_scripts_dir": "/tmp/trainers/sd-scripts",
        }
        ltx = runtime_config_for_model(settings, "ltx-2.3")
        sdxl = runtime_config_for_model(settings, "sdxl")
        klein = runtime_config_for_model(settings, "klein-9b")
        self.assertIsNotNone(ltx)
        self.assertEqual(ltx.musubi_dir, Path("/tmp/trainers/musubi-main"))
        self.assertEqual(klein.musubi_dir, Path("/tmp/trainers/musubi-main"))
        self.assertEqual(sdxl.musubi_dir, Path("/tmp/trainers/sd-scripts"))

    def test_http_list_hides_captions(self) -> None:
        server = TrainerServer(("127.0.0.1", 0), App(self.root, self.archives))
        thread = threading.Thread(target=server.serve_forever, daemon=True)
        thread.start()
        self.addCleanup(server.shutdown)
        self.addCleanup(server.server_close)
        port = server.server_address[1]
        with urllib.request.urlopen(f"http://127.0.0.1:{port}/api/datasets") as response:
            payload = json.loads(response.read().decode("utf-8"))
        self.assertEqual(payload["datasets"][0]["name"], "Ada")
        self.assertNotIn("caption", payload["datasets"][0])
        self.assertEqual(payload["datasets"][0]["preview_masks"], 1)
        with urllib.request.urlopen(f"http://127.0.0.1:{port}/api/captioners") as response:
            captioners = json.loads(response.read().decode("utf-8"))["captioners"]
        self.assertTrue(any(item["id"] == "florence-promptgen" and item["available"] for item in captioners))
        self.assertTrue(any(item["id"] == "joycaption" and item["available"] for item in captioners))
        with urllib.request.urlopen(f"http://127.0.0.1:{port}/mask-toggle.png") as response:
            icon = response.read()
        self.assertEqual(response.headers.get("Content-Type"), "image/png")
        self.assertTrue(icon.startswith(b"\x89PNG"))
