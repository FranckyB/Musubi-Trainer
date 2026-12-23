from __future__ import annotations

import json
import ast
import shutil
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path
import threading
import tomllib
import urllib.request
from unittest.mock import Mock

REPO = Path(__file__).resolve().parents[1]
if str(REPO) not in sys.path:
    sys.path.insert(0, str(REPO))

from src.web.datasets import DatasetError
from src.web.train_queue import TrainQueue, _run_saved_job, prepare_job_folder


class QueueActionTests(unittest.TestCase):
    def test_minimax_options_persist_and_dispatch(self) -> None:
        from unittest.mock import patch
        from src import app_settings

        spec = {
            "name": "MiniRun", "datasets": ["Ada"], "model": "minimax-h3",
            "minimax_guidance_loss": True, "minimax_text_encoder_blocks_to_swap": 50,
            "minimax_block_swap_ring_size": 1, "minimax_convrot_int8": True, "minimax_prune_adaln": True,
        }
        self.queue.create_jobs([spec])
        job = self.queue._read("MiniRun")
        job["training_dir"] = str(self.jobs / "MiniRun")
        for key in ("minimax_guidance_loss", "minimax_convrot_int8", "minimax_prune_adaln"):
            self.assertEqual(job[key], "1")
        self.assertEqual(job["minimax_text_encoder_blocks_to_swap"], "50")
        self.assertEqual(job["minimax_block_swap_ring_size"], "1")
        settings = {app_settings.MODEL_PATHS_KEY: json.dumps({
            "minimax-h3": {"video_vae": "/models/video", "audio_vae": "/models/audio"}
        })}
        calls = []

        def fake_run(runtime, *, minimax_guidance_loss, minimax_text_encoder_blocks_to_swap,
                     minimax_block_swap_ring_size, minimax_convrot_int8, minimax_prune_adaln):
            calls.append((minimax_guidance_loss, minimax_text_encoder_blocks_to_swap,
                          minimax_block_swap_ring_size, minimax_convrot_int8, minimax_prune_adaln))
            return 0

        with patch("src.app_settings.load_settings", return_value=settings), patch(
            "src.runtime_config.runtime_config_for_model", return_value=self.merge_runtime()
        ), patch("src.train_dispatch.run_job_for_model", return_value=fake_run):
            _run_saved_job(job, lambda _: None, lambda: False)
            for key in list(job):
                if key.startswith("minimax_"):
                    job.pop(key)
            _run_saved_job(job, lambda _: None, lambda: False)
        self.assertEqual(calls, [(True, 50, 1, True, True), (False, 0, 2, False, False)])
        self.queue.edit_job("MiniRun", {**spec, "minimax_guidance_loss": False})
        self.assertEqual(self.queue._read("MiniRun")["minimax_guidance_loss"], "0")
        with self.assertRaisesRegex(DatasetError, "between 0 and 50"):
            self.queue.edit_job("MiniRun", {**spec, "minimax_text_encoder_blocks_to_swap": 51})

    def test_krea2_normalization_persistence_and_dispatch(self) -> None:
        from unittest.mock import patch

        self.queue.create_jobs([{"name": "Normalize", "datasets": ["Ada"], "model": "krea2",
                                 "masked": True, "krea2_normalize_mask_loss": True}])
        job = self.queue._read("Normalize")
        job["training_dir"] = str(self.jobs / "Normalize")
        self.assertEqual(job["krea2_normalize_mask_loss"], "1")
        self.assertEqual(self.queue._read("AdaRun")["krea2_normalize_mask_loss"], "0")
        copy = self.queue.duplicate_job("Normalize")
        self.assertEqual(self.queue._read(copy["name"])["krea2_normalize_mask_loss"], "1")
        self.queue.edit_job(copy["name"], {"name": copy["name"], "datasets": ["Ada"], "model": "krea2",
                                          "masked": True, "krea2_normalize_mask_loss": False})
        self.assertEqual(self.queue._read(copy["name"])["krea2_normalize_mask_loss"], "0")
        calls = []

        def run(runtime, *, krea2_normalize_mask_loss):
            calls.append(krea2_normalize_mask_loss)
            return 0

        with patch("src.app_settings.load_settings", return_value={}), patch(
            "src.runtime_config.runtime_config_for_model", return_value=self.merge_runtime()
        ), patch("src.train_dispatch.run_job_for_model", return_value=run):
            _run_saved_job(job, lambda _: None, lambda: False)
            job.pop("krea2_normalize_mask_loss")
            _run_saved_job(job, lambda _: None, lambda: False)
        self.assertEqual(calls, [True, False])

    def test_krea2_mask_choice_is_persisted_and_restored_for_runner(self) -> None:
        from unittest.mock import patch
        from src.dataset_masks import masked_choice

        self.queue.create_jobs([{"name": "MaskedKrea", "datasets": ["Ada"], "model": "krea2", "masked": True}])
        self.assertEqual(self.queue._read("MaskedKrea")["masked_loss"], "1")
        choices = []
        self.queue._runner = lambda *args: choices.append(masked_choice()) or 0
        with patch("src.web.train_queue.prepare_job_folder", return_value=self.jobs / "MaskedKrea/output"):
            self.queue._run_current("MaskedKrea")
        self.assertEqual(choices, [True])
        self.assertIsNone(masked_choice())

    def setUp(self) -> None:
        self._tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self._tmp.cleanup)
        root = Path(self._tmp.name)
        self.datasets = root / "Datasets"
        self.jobs = root / "Jobs"
        self.archives = root / "Archives"
        (self.datasets / "Ada").mkdir(parents=True)
        self.queue = TrainQueue(self.jobs, self.datasets)
        self.queue.create_jobs([{"name": "AdaRun", "datasets": ["Ada"], "model": "sdxl"}])

    def merge_runtime(self):
        from src.runtime_config import RuntimeConfig

        root = Path(self._tmp.name) / "musubi"
        (root / "src" / "musubi_tuner").mkdir(parents=True, exist_ok=True)
        return RuntimeConfig(root, Path(sys.executable), self.jobs, "klein-base-9b", None, None, None)

    def test_minimax_forwards_both_configured_vaes(self) -> None:
        from unittest import mock
        from src import app_settings

        calls = []

        def fake_run(runtime, *, video_vae_path, audio_vae_path):
            calls.append((video_vae_path, audio_vae_path))
            return 0

        settings = {app_settings.MODEL_PATHS_KEY: json.dumps({
            "minimax-h3": {"video_vae": "/models/video.safetensors", "audio_vae": "/models/audio.safetensors"}
        })}
        job = self.queue._read("AdaRun")
        job["model"] = "minimax-h3"
        job["training_dir"] = str(self.jobs / "AdaRun")
        with mock.patch("src.app_settings.load_settings", return_value=settings), mock.patch(
            "src.runtime_config.runtime_config_for_model", return_value=self.merge_runtime()
        ), mock.patch("src.train_dispatch.run_job_for_model", return_value=fake_run):
            self.assertEqual(_run_saved_job(job, lambda _: None, lambda: False), 0)
            self.assertEqual(calls, [(Path("/models/video.safetensors"), Path("/models/audio.safetensors"))])
            settings[app_settings.MODEL_PATHS_KEY] = "{}"
            with self.assertRaisesRegex(DatasetError, "MiniMax H3 model paths"):
                _run_saved_job(job, lambda _: None, lambda: False)

    def test_krea2_forwards_checkpointing_choice(self) -> None:
        from unittest import mock

        job = self.queue._read("AdaRun")
        job["model"] = "krea2"
        job["training_dir"] = str(self.jobs / "AdaRun")
        with mock.patch("src.app_settings.load_settings", return_value={}), mock.patch(
            "src.runtime_config.runtime_config_for_model", return_value=self.merge_runtime()
        ), mock.patch("src.train_krea2.run_steps_for_model") as pipeline, mock.patch(
            "src.train_krea2.write_recorded_completed_steps"
        ):
            for value in ("0", "1"):
                job["enable_grad_ckpt"] = value
                self.assertEqual(_run_saved_job(job, lambda _: None, lambda: False), 0)
        self.assertEqual(
            [call.kwargs["enable_gradient_checkpointing"] for call in pipeline.call_args_list],
            [False, True],
        )

    def test_minimax_reports_standalone_audio_mixed_with_video(self) -> None:
        folder = self.datasets / "Ada"
        (folder / "video.mp4").touch()
        (folder / "separate.wav").touch()
        job = {"training_name": "VideoRun", "model": "minimax-h3", "datasets_json": json.dumps([{"name": "Ada"}])}
        with self.assertRaisesRegex(DatasetError, "standalone audio clips"):
            prepare_job_folder(self.jobs, self.datasets, job)
        (folder / "separate.wav").rename(folder / "video.wav")
        prepare_job_folder(self.jobs, self.datasets, job)
        config = tomllib.loads((self.jobs / "VideoRun" / "dataset.toml").read_text(encoding="utf-8"))
        self.assertEqual(config["datasets"][0]["video_directory"], str(folder))

    @unittest.skipUnless(shutil.which("ffmpeg") and shutil.which("ffprobe"), "ffmpeg and ffprobe required")
    def test_minimax_audio_preparation_is_isolated_and_refreshes(self) -> None:
        import wave

        folder = self.datasets / "Audio"
        folder.mkdir()
        (folder / "musubi.kind").write_text("audio", encoding="utf-8")
        (folder / "unrelated.mp4").touch()
        clip = folder / "voice.wav"

        def write_audio(seconds: float) -> None:
            with wave.open(str(clip), "wb") as file:
                file.setnchannels(1)
                file.setsampwidth(2)
                file.setframerate(8000)
                file.writeframes(b"\0\x20" * int(8000 * seconds))

        write_audio(5.5)
        caption = folder / "voice.txt"
        caption.write_text("first", encoding="utf-8")
        job = {"training_name": "AudioRun", "model": "minimax-h3", "datasets_json": json.dumps([{"name": "Audio"}])}
        prepare_job_folder(self.jobs, self.datasets, job)
        config_path = self.jobs / "AudioRun" / "dataset.toml"
        config = tomllib.loads(config_path.read_text(encoding="utf-8"))
        entry = config["datasets"][0]
        videos = Path(entry["video_directory"])
        self.assertEqual(videos.parent, self.jobs / "AudioRun")
        self.assertEqual(entry["target_frames"], [124])
        self.assertEqual(config["general"]["batch_size"], 1)
        video = next(videos.glob("*.mp4"))
        text = video.with_suffix(".txt")
        self.assertEqual(text.read_text(encoding="utf-8"), "first")
        probe = subprocess.run(
            [shutil.which("ffprobe"), "-v", "error", "-count_frames", "-show_entries",
             "stream=codec_type,nb_read_frames", "-of", "json", str(video)],
            capture_output=True, text=True, check=True,
        )
        streams = json.loads(probe.stdout)["streams"]
        self.assertTrue(any(stream["codec_type"] == "audio" for stream in streams))
        self.assertGreaterEqual(int(next(stream for stream in streams if stream["codec_type"] == "video")["nb_read_frames"]), 124)
        from unittest import mock
        from src import app_settings, train_minimax
        from src.runtime_config import RuntimeConfig

        weights = self.jobs / "weights.safetensors"
        weights.touch()
        runtime = RuntimeConfig(self.jobs, Path(sys.executable), self.jobs, "minimax-h3", weights, None, weights)
        settings = {app_settings.MODEL_PATHS_KEY: json.dumps({
            "minimax-h3": {"video_vae": str(weights), "audio_vae": str(weights)}
        })}
        job["training_dir"] = str(self.jobs / "AudioRun")
        job["output_dir"] = str(self.jobs / "AudioRun" / "output")
        with mock.patch("src.app_settings.load_settings", return_value=settings), mock.patch(
            "src.runtime_config.runtime_config_for_model", return_value=runtime
        ), mock.patch.object(train_minimax, "run_command") as launch:
            self.assertEqual(_run_saved_job(job, lambda _: None, lambda: False), 0)
        self.assertEqual(len(launch.call_args_list), 3)
        args = tomllib.loads((self.jobs / "AudioRun" / "training_args.toml").read_text(encoding="utf-8"))
        self.assertFalse(args["video_only"])
        self.assertFalse(args["one_frame"])
        self.assertEqual(args["audio_vae"], str(weights))
        old_video_time = video.stat().st_mtime_ns
        old_config_time = config_path.stat().st_mtime_ns
        prepare_job_folder(self.jobs, self.datasets, job)
        self.assertEqual(video.stat().st_mtime_ns, old_video_time)
        self.assertEqual(config_path.stat().st_mtime_ns, old_config_time)
        caption.write_text("changed", encoding="utf-8")
        write_audio(6)
        prepare_job_folder(self.jobs, self.datasets, job)
        self.assertEqual(text.read_text(encoding="utf-8"), "changed")
        self.assertNotEqual(video.stat().st_mtime_ns, old_video_time)
        job["training_name"] = "OtherRun"
        prepare_job_folder(self.jobs, self.datasets, job)
        self.assertTrue((self.jobs / "OtherRun" / "minimax_audio_dataset_0").is_dir())
        clip.rename(folder / "renamed.wav")
        prepare_job_folder(self.jobs, self.datasets, job)
        self.assertEqual(len(list((self.jobs / "OtherRun" / "minimax_audio_dataset_0").glob("*.mp4"))), 1)
        self.assertTrue(video.is_file())
        with wave.open(str(folder / "renamed.wav"), "wb") as file:
            file.setnchannels(1)
            file.setsampwidth(2)
            file.setframerate(8000)
            file.writeframes(b"\0\0" * 8000)
        with self.assertRaisesRegex(DatasetError, "at least 5.17 seconds"):
            prepare_job_folder(self.jobs, self.datasets, job)

    def test_job_thumbnail_survives_dataset_and_job_archiving_and_rename(self) -> None:
        from PIL import Image
        image = self.datasets / "Ada" / "portrait.png"
        Image.new("RGB", (500, 300), "red").save(image)
        self.queue.snapshot_dataset_thumbnails(["Ada"], self.archives)
        saved = self.queue.job_thumbnail("AdaRun")
        with Image.open(saved) as thumb:
            self.assertEqual(thumb.size, (256, 154))
        self.assertEqual(self.queue.list_jobs()[0]["thumb"], "/api/jobs/AdaRun/thumbnail")
        self.queue.archive_finished(self.archives, ["AdaRun"])
        shutil_path = self.archives / "Datasets" / "Ada"
        shutil_path.parent.mkdir(parents=True)
        (self.datasets / "Ada").rename(shutil_path)
        self.queue.restore_jobs(self.archives, ["AdaRun"])
        self.assertTrue(self.queue.job_thumbnail("AdaRun").is_file())
        with self.assertRaises(DatasetError):
            self.queue.edit_job("AdaRun", {"name": "AdaRun", "datasets": ["Ada"], "model": "sdxl"})
        (self.datasets / "New").mkdir()
        Image.new("RGB", (80, 80), "blue").save(self.datasets / "New" / "blue.png")
        self.queue.edit_job("AdaRun", {"name": "Renamed", "datasets": ["New"], "model": "sdxl"})
        with Image.open(self.queue.job_thumbnail("Renamed")) as thumb:
            self.assertEqual(thumb.getpixel((0, 0)), (0, 0, 255))
        self.assertEqual(self.queue.list_jobs()[0]["thumb"], "/api/jobs/Renamed/thumbnail")

    def test_restore_legacy_job_recovers_thumbnail_from_archived_dataset(self) -> None:
        from PIL import Image
        Image.new("RGB", (40, 30), "green").save(self.datasets / "Ada" / "portrait.png")
        self.queue.archive_finished(self.archives, ["AdaRun"])
        (self.archives / "Jobs" / "AdaRun" / "thumbnail.png").unlink()
        archived_dataset = self.archives / "Datasets" / "Ada"
        archived_dataset.parent.mkdir(parents=True)
        (self.datasets / "Ada").rename(archived_dataset)
        self.queue.restore_jobs(self.archives, ["AdaRun"])
        self.assertTrue(self.queue.job_thumbnail("AdaRun").is_file())

    def test_existing_restored_job_recovers_legacy_archived_thumbnail(self) -> None:
        from PIL import Image
        Image.new("RGB", (40, 30), "green").save(self.datasets / "Ada" / "portrait.png")
        archived_dataset = self.archives / "Datasets" / "Ada"
        archived_dataset.parent.mkdir(parents=True)
        (self.datasets / "Ada").rename(archived_dataset)
        self.assertFalse((self.jobs / "AdaRun" / "thumbnail.png").exists())
        self.queue.restore_legacy_thumbnails(self.archives)
        self.assertTrue(self.queue.job_thumbnail("AdaRun").is_file())

    def test_snapshot_existing_archived_jobs_before_dataset_disappears(self) -> None:
        from PIL import Image
        Image.new("RGB", (40, 30), "green").save(self.datasets / "Ada" / "portrait.png")
        self.queue.archive_finished(self.archives, ["AdaRun"])
        thumbnail = self.archives / "Jobs" / "AdaRun" / "thumbnail.png"
        thumbnail.unlink()
        self.queue.snapshot_dataset_thumbnails(["Ada"], self.archives)
        self.assertTrue(thumbnail.is_file())

    def test_audio_thumbnail_and_image_snapshot_on_job_creation(self) -> None:
        import math
        import struct
        import wave
        from PIL import Image
        Image.new("RGB", (20, 20), "red").save(self.datasets / "Ada" / "portrait.png")
        self.queue.create_jobs([{"name": "Image", "datasets": ["Ada"], "model": "sdxl"}])
        self.assertTrue(self.queue.job_thumbnail("Image").is_file())
        audio = self.datasets / "Audio"
        audio.mkdir()
        (audio / "musubi.kind").write_text("audio", encoding="utf-8")
        with wave.open(str(audio / "clip.wav"), "wb") as file:
            file.setparams((1, 2, 8000, 0, "NONE", "not compressed"))
            file.writeframes(b"".join(struct.pack("<h", int(12000 * math.sin(i / 10))) for i in range(8000)))
        self.queue.create_jobs([{"name": "Audio", "datasets": ["Audio"], "model": "sdxl"}])
        with Image.open(self.queue.job_thumbnail("Audio")) as thumb:
            self.assertEqual(thumb.size, (256, 144))
            self.assertNotEqual(thumb.getpixel((40, 72)), thumb.getpixel((40, 0)))

    @unittest.skipUnless(shutil.which("ffmpeg"), "ffmpeg is required for video thumbnails")
    def test_video_job_thumbnail_uses_first_frame(self) -> None:
        from PIL import Image
        folder = self.datasets / "Video"
        folder.mkdir()
        (folder / "musubi.kind").write_text("video", encoding="utf-8")
        subprocess.run(
            ["ffmpeg", "-loglevel", "error", "-f", "lavfi", "-i", "color=c=red:s=64x48:r=1",
             "-t", "1", "-threads", "1", str(folder / "clip.mp4")],
            check=True, capture_output=True,
        )
        self.queue.create_jobs([{"name": "Video", "datasets": ["Video"], "model": "sdxl"}])
        with Image.open(self.queue.job_thumbnail("Video")) as thumb:
            red, green, blue = thumb.getpixel((10, 10))
            self.assertGreater(red, 200)
            self.assertLess(green + blue, 50)

    def test_dataset_archive_route_preserves_legacy_job_thumbnail(self) -> None:
        from PIL import Image
        from src.web.server import App, TrainerServer
        Image.new("RGB", (40, 30), "red").save(self.datasets / "Ada" / "portrait.png")
        server = TrainerServer(("127.0.0.1", 0), App(self.datasets, self.archives))
        thread = threading.Thread(target=server.serve_forever, daemon=True)
        thread.start()
        self.addCleanup(server.shutdown)
        self.addCleanup(server.server_close)
        base = f"http://127.0.0.1:{server.server_address[1]}"
        request = urllib.request.Request(
            base + "/api/datasets/archive", method="POST",
            data=json.dumps({"names": ["Ada"]}).encode(),
            headers={"Content-Type": "application/json"},
        )
        with urllib.request.urlopen(request) as response:
            self.assertEqual(json.load(response)["archived"], ["Ada"])
        self.assertFalse((self.datasets / "Ada").exists())
        with urllib.request.urlopen(base + "/api/jobs/AdaRun/thumbnail") as response:
            self.assertTrue(response.read().startswith(b"\x89PNG"))

    def test_training_uses_empty_caption_default_and_full_output(self) -> None:
        from unittest import mock
        from src.train_utils import prep_dataset_minimal

        calls = []

        def fake_run(runtime, *, default_caption_keyword, stream_training_output, training_log_tracker_name):
            calls.append((default_caption_keyword, stream_training_output, training_log_tracker_name))
            prep_dataset_minimal(self.jobs, "AdaRun", default_caption_keyword, 1024)
            return 0

        images = self.jobs / "AdaRun" / "images"
        images.mkdir()
        (images / "missing.png").touch()
        (images / "existing.png").touch()
        (images / "existing.txt").write_text("keep caption", encoding="utf-8")
        with mock.patch("src.app_settings.load_settings", return_value={
            "default_caption_keyword": "old keyword",
            "train_stream_to_logger": "0",
            "train_log_tracker_name": "existing tracker",
        }), mock.patch("src.runtime_config.runtime_config_for_model", return_value=self.merge_runtime()), mock.patch(
            "src.train_dispatch.run_job_for_model", return_value=fake_run
        ):
            job = self.queue._read("AdaRun")
            job["training_dir"] = str(self.jobs / "AdaRun")
            result = _run_saved_job(job, lambda message: None, lambda: False)
        self.assertEqual(result, 0)
        self.assertEqual(calls, [("", True, "existing tracker")])
        self.assertEqual((images / "missing.txt").read_text(encoding="utf-8"), "")
        self.assertEqual((images / "existing.txt").read_text(encoding="utf-8"), "keep caption")

    def test_hold_delete_restore_and_stop_one(self) -> None:
        held = self.queue.hold("AdaRun", True)
        self.assertEqual(held["status"], "paused")
        self.assertTrue(held["hold"])
        self.assertIsNone(next((job for job in self.queue.list_jobs() if job["status"] == "queued"), None))
        released = self.queue.hold("AdaRun", False)
        self.assertEqual(released["status"], "queued")
        self.assertFalse(released["hold"])

        self.queue.archive_finished(self.archives, ["AdaRun"])
        self.assertEqual(self.queue.list_jobs(), [])
        self.assertEqual(self.queue.list_archived(self.archives), ["AdaRun"])
        self.assertEqual(self.queue.restore_jobs(self.archives, ["AdaRun"]), ["AdaRun"])
        self.assertEqual(self.queue.list_jobs()[0]["name"], "AdaRun")

        stopped = self.queue.stop_one("AdaRun")
        self.assertEqual(stopped["status"], "cancelled")
        self.queue._state = "running"
        self.queue._name = "AdaRun"
        with self.assertRaises(DatasetError):
            self.queue.delete_job("AdaRun")
        self.queue._state = "idle"
        self.queue._name = ""
        self.queue.delete_job("AdaRun")
        self.assertEqual(self.queue.list_jobs(), [])

    def test_new_jobs_default_to_rank_eight_without_changing_explicit_values(self) -> None:
        stored = self.queue._read("AdaRun")
        self.assertEqual(stored["network_dim"], "8")
        self.assertEqual(stored["network_alpha"], "8")
        self.queue.create_jobs([{
            "name": "CustomRank", "datasets": ["Ada"], "model": "sdxl", "dim": 13, "alpha": 7,
        }])
        custom = self.queue._read("CustomRank")
        self.assertEqual(custom["network_dim"], "13")
        self.assertEqual(custom["network_alpha"], "7")

    def test_reorder_persists_queue_order(self) -> None:
        self.queue.create_jobs([{"name": "BeaRun", "datasets": ["Ada"], "model": "moss-image"}])
        names = [job["name"] for job in self.queue.list_jobs()]
        self.assertEqual(names, ["AdaRun", "BeaRun"])
        reordered = self.queue.reorder(["BeaRun", "AdaRun"])
        self.assertEqual([job["name"] for job in reordered], ["BeaRun", "AdaRun"])
        self.assertEqual([job["name"] for job in self.queue.list_jobs()], ["BeaRun", "AdaRun"])
        with self.assertRaises(DatasetError):
            self.queue.reorder(["AdaRun"])

    def test_edit_preserves_job_identity_and_operational_state(self) -> None:
        saved = self.queue._read("AdaRun")
        saved["status"] = "paused"
        saved["hold"] = "1"
        saved["desktop_only_option"] = "keep me"
        saved["ltx_gemma_load_in_4bit"] = "0"
        self.queue._write(saved)
        updated = self.queue.edit_job("AdaRun", {
            "name": "AdaRun",
            "datasets": [{"name": "Ada", "repeats": 3}],
            "model": "sdxl",
            "learning_rate": "0.0002",
            "train_steps": 2000,
        })
        stored = self.queue._read("AdaRun")
        self.assertEqual(updated["name"], "AdaRun")
        self.assertEqual(stored["status"], "paused")
        self.assertEqual(stored["hold"], "1")
        self.assertEqual(stored["desktop_only_option"], "keep me")
        self.assertEqual(stored["ltx_gemma_load_in_4bit"], "0")
        self.assertEqual(stored["learning_rate"], "0.0002")
        self.assertEqual(stored["train_steps"], "2000")
        self.assertEqual(json.loads(stored["datasets_json"])[0]["num_repeats"], 3)

    def test_edit_rename_preserves_order_progress_and_output_files(self) -> None:
        self.queue.create_jobs([{"name": "BeaRun", "datasets": ["Ada"], "model": "sdxl"}])
        folder = self.jobs / "AdaRun"
        output = folder / "output"
        output.mkdir()
        (output / "AdaRun-step00000500.safetensors").write_bytes(b"weights")
        (output / "AdaRun-step00000500-state").mkdir()
        (output / "AdaRun_Klein.safetensors").write_bytes(b"final")
        (folder / "progress.json").write_text('{"completed_step": 500}', encoding="utf-8")
        (folder / "cache").mkdir()
        (folder / "cache" / "data").write_bytes(b"cache")
        job = self.queue._read("AdaRun")
        job["desktop_only_option"] = "keep"
        job["hold"] = "1"
        self.queue._write(job)
        result = self.queue.edit_job("AdaRun", {
            "name": "New Name", "datasets": ["Ada"], "model": "sdxl", "steps": 1000,
        })
        renamed = self.jobs / "New Name"
        self.assertFalse(folder.exists())
        self.assertEqual(result["name"], "New Name")
        self.assertEqual(result["status"], "paused")
        stored = self.queue._read("New Name")
        self.assertEqual([stored[key] for key in ("id", "job_name", "training_name")], ["New Name"] * 3)
        self.assertEqual(stored["training_dir"], str(renamed))
        self.assertEqual(stored["output_dir"], str(renamed / "output"))
        self.assertEqual(stored["desktop_only_option"], "keep")
        self.assertEqual((renamed / "cache" / "data").read_bytes(), b"cache")
        self.assertEqual((renamed / "output" / "New Name-step00000500.safetensors").read_bytes(), b"weights")
        self.assertTrue((renamed / "output" / "New Name-step00000500-state").is_dir())
        self.assertTrue((renamed / "output" / "New Name_Klein.safetensors").is_file())
        self.assertEqual([job["name"] for job in self.queue.list_jobs()], ["New Name", "BeaRun"])
        self.queue.hold("New Name", False)
        self.assertEqual(self.queue.job_settings("New Name")["status"], "resume")

    def test_edit_rename_rejects_duplicate_and_unsafe_paths(self) -> None:
        self.queue.create_jobs([{"name": "Other", "datasets": ["Ada"], "model": "sdxl"}])
        spec = {"name": "other", "datasets": ["Ada"], "model": "sdxl"}
        with self.assertRaises(DatasetError):
            self.queue.edit_job("AdaRun", spec)
        with self.assertRaises(DatasetError):
            self.queue.edit_job("AdaRun", {**spec, "name": ""})
        self.queue._state = "running"
        self.queue._name = "AdaRun"
        with self.assertRaises(DatasetError):
            self.queue.edit_job("AdaRun", {**spec, "name": "NewName"})
        self.queue._state = "idle"
        self.queue._name = ""
        job = self.queue._read("AdaRun")
        job["output_dir"] = str(self.jobs / "Other")
        self.queue._write(job)
        with self.assertRaises(DatasetError):
            self.queue.edit_job("AdaRun", {**spec, "name": "NewName"})
        self.assertTrue((self.jobs / "AdaRun").is_dir())

    def test_edit_rename_handles_case_only_changes_and_checkpoint_conflicts(self) -> None:
        output = self.jobs / "AdaRun" / "output"
        output.mkdir()
        (output / "AdaRun.safetensors").write_bytes(b"old")
        (output / "NewName.safetensors").write_bytes(b"other")
        spec = {"name": "NewName", "datasets": ["Ada"], "model": "sdxl"}
        with self.assertRaises(DatasetError):
            self.queue.edit_job("AdaRun", spec)
        self.assertEqual((output / "AdaRun.safetensors").read_bytes(), b"old")
        self.assertEqual((output / "NewName.safetensors").read_bytes(), b"other")
        result = self.queue.edit_job("AdaRun", {**spec, "name": "adarun"})
        self.assertEqual(result["name"], "adarun")
        self.assertEqual((self.jobs / "adarun" / "output" / "adarun.safetensors").read_bytes(), b"old")

    def test_edit_rename_rolls_back_on_settings_write_failure(self) -> None:
        from unittest import mock
        order = self.queue._order()
        from src.launcher_shared import JOB_SETTINGS_FILE_NAME
        settings = self.jobs / "AdaRun" / JOB_SETTINGS_FILE_NAME
        original = settings.read_bytes()
        output = settings.parent / "output"
        output.mkdir()
        (output / "AdaRun-step00000010.safetensors").write_bytes(b"checkpoint")
        with mock.patch.object(self.queue, "_write", side_effect=OSError("disk error")):
            with self.assertRaisesRegex(DatasetError, "disk error"):
                self.queue.edit_job("AdaRun", {"name": "NewName", "datasets": ["Ada"], "model": "sdxl"})
        self.assertFalse((self.jobs / "NewName").exists())
        self.assertEqual(settings.read_bytes(), original)
        self.assertEqual((output / "AdaRun-step00000010.safetensors").read_bytes(), b"checkpoint")
        self.assertEqual(self.queue._order(), order)

    def test_edit_recalculates_done_and_resume_from_progress(self) -> None:
        folder = self.jobs / "AdaRun"
        output = folder / "output"
        output.mkdir()
        (output / "AdaRun-step00001000.safetensors").write_bytes(b"checkpoint")
        (folder / "progress.json").write_text('{"completed_step": 1000}', encoding="utf-8")
        saved = self.queue._read("AdaRun")
        saved["status"] = "done"
        self.queue._write(saved)
        spec = {"name": "AdaRun", "datasets": ["Ada"], "model": "sdxl", "network": "lora", "steps": 2000}
        self.assertEqual(self.queue.edit_job("AdaRun", spec)["status"], "resume")
        self.assertEqual(self.queue.job_settings("AdaRun")["status"], "resume")
        with self.assertRaises(DatasetError):
            self.queue.edit_job("AdaRun", {**spec, "model": "moss-image"})
        self.assertEqual(self.queue.edit_job("AdaRun", {**spec, "steps": 1000})["status"], "done")

    def test_maintenance_refuses_paths_in_another_job_or_symlinks(self) -> None:
        other = self.jobs / "Other"
        other.mkdir()
        marker = other / "keep"
        marker.write_text("safe", encoding="utf-8")
        job = self.queue._read("AdaRun")
        job["output_dir"] = str(other)
        self.queue._write(job)
        with self.assertRaises(DatasetError):
            self.queue.reset_job("AdaRun")
        self.assertTrue(marker.exists())
        job["output_dir"] = str(self.jobs / "AdaRun" / "output")
        self.queue._write(job)
        (self.jobs / "AdaRun" / "cache").symlink_to(other, target_is_directory=True)
        with self.assertRaises(DatasetError):
            self.queue.force_recache("AdaRun")
        with self.assertRaises(DatasetError):
            self.queue.reset_job("AdaRun")
        self.assertTrue(marker.exists())
        with self.assertRaises(DatasetError):
            self.queue.job_settings("../Other")

    def test_duplicate_job_gets_fresh_identity_and_adjacent_order(self) -> None:
        self.queue.create_jobs([{"name": "BeaRun", "datasets": ["Ada"], "model": "sdxl"}])
        duplicate = self.queue.duplicate_job("AdaRun")
        self.assertEqual(duplicate["name"], "AdaRun_copy")
        self.assertEqual([job["name"] for job in self.queue.list_jobs()], ["AdaRun", "AdaRun_copy", "BeaRun"])
        stored = self.queue._read("AdaRun_copy")
        self.assertEqual(stored["status"], "queued")
        self.assertEqual(stored["hold"], "0")
        self.assertEqual(stored["training_dir"], str(self.jobs / "AdaRun_copy"))
        self.assertEqual(stored["output_dir"], str(self.jobs / "AdaRun_copy" / "output"))

    def test_running_job_can_be_duplicated_without_its_artifacts(self) -> None:
        job = self.queue._read("AdaRun")
        job.update(model="krea2", masked_loss="1", krea2_normalize_mask_loss="1")
        self.queue._write(job)
        original_dir = self.jobs / "AdaRun"
        (original_dir / "output").mkdir()
        (original_dir / "output" / "step.safetensors").write_text("checkpoint")
        (original_dir / "cache").mkdir()
        (original_dir / "cache" / "latent.safetensors").write_text("cache")
        self.queue._state = "running"
        self.queue._name = "AdaRun"
        result = self.queue.duplicate_job("AdaRun")
        copy = self.queue._read(result["name"])
        self.assertEqual(copy["masked_loss"], "1")
        self.assertEqual(copy["krea2_normalize_mask_loss"], "1")
        self.assertEqual(copy["status"], "queued")
        self.assertEqual(copy["hold"], "0")
        self.assertFalse((self.jobs / result["name"] / "output").exists())
        self.assertFalse((self.jobs / result["name"] / "cache").exists())
        self.assertTrue((original_dir / "output" / "step.safetensors").is_file())
        self.assertEqual(self.queue._name, "AdaRun")

    def test_duplicate_does_not_use_an_existing_unmanaged_folder(self) -> None:
        existing = self.jobs / "AdaRun_copy"
        existing.mkdir()
        (existing / "keep").write_text("safe", encoding="utf-8")
        self.assertEqual(self.queue.duplicate_job("AdaRun")["name"], "AdaRun_copy_2")
        self.assertEqual((existing / "keep").read_text(encoding="utf-8"), "safe")

    def test_duplicate_preserves_missing_dataset_references(self) -> None:
        source = self.queue._read("AdaRun")
        source["datasets_json"] = json.dumps([
            {"name": "Ada", "num_repeats": 3},
            {"name": "Archived", "num_repeats": 7},
        ])
        self.queue._write(source)
        (self.datasets / "Ada").rmdir()
        duplicate = self.queue.duplicate_job("AdaRun")
        stored = self.queue._read(duplicate["name"])
        self.assertEqual(stored["datasets_json"], source["datasets_json"])
        self.assertEqual(duplicate["datasets"], ["Ada", "Archived"])
        self.assertEqual(stored["status"], "queued")
        self.assertFalse((self.datasets / "Ada").exists())
        self.assertFalse((self.datasets / "Archived").exists())
        with self.assertRaises(DatasetError):
            prepare_job_folder(self.jobs, self.datasets, stored)

    def test_desktop_duplicate_does_not_prepare_or_require_datasets(self) -> None:
        tree = ast.parse((REPO / "src/app.py").read_text(encoding="utf-8"))
        function = next(node for node in ast.walk(tree) if isinstance(node, ast.FunctionDef) and node.name == "duplicate_job")
        job = self.queue._read("AdaRun")
        queue = [job]
        save = Mock()
        context = {
            "job_queue": queue,
            "selected_queue_index": lambda: 0,
            "unique_job_name": lambda name: name,
            "training_job_dir_path": lambda name: self.jobs / name,
            "save_job_to_disk": save,
            "messagebox": Mock(),
            "root": Mock(),
            **{name: Mock() for name in (
                "save_job_order", "refresh_job_queue_list", "set_queue_selection",
                "update_start_button_state", "log",
            )},
        }
        exec(compile(ast.Module(body=[function], type_ignores=[]), "src/app.py", "exec"), context)
        (self.datasets / "Ada").rmdir()
        context["duplicate_job"]()
        self.assertEqual(len(queue), 2)
        self.assertEqual(queue[1]["training_name"], "AdaRun_copy")
        self.assertEqual(queue[1]["datasets_json"], job["datasets_json"])
        self.assertEqual(queue[1]["status"], "queued")
        save.assert_called_once_with(queue[1])
        context["messagebox"].showerror.assert_not_called()

    def test_force_recache_and_reset_remove_only_job_artifacts(self) -> None:
        original_settings = self.queue._read("AdaRun")
        folder = self.jobs / "AdaRun"
        cache = folder / "cache_latents"
        (cache / "nested").mkdir(parents=True)
        (cache / "nested" / "latent.bin").write_bytes(b"cache")
        (cache / "encode.bin").write_bytes(b"cache")
        counts = self.queue.force_recache("AdaRun")
        self.assertEqual(counts, {"files": 1, "folders": 1})
        self.assertTrue(cache.is_dir())
        self.assertEqual(list(cache.iterdir()), [])

        output = folder / "output"
        output.mkdir()
        (output / "step00000010.safetensors").write_bytes(b"checkpoint")
        (folder / "logs").mkdir()
        (folder / "logs" / "events").write_bytes(b"log")
        (folder / "progress.json").write_text("{}", encoding="utf-8")
        (folder / "training_args.toml").write_text("args", encoding="utf-8")
        reset = self.queue.reset_job("AdaRun")
        self.assertGreaterEqual(reset["files"], 3)
        self.assertTrue(output.is_dir())
        self.assertEqual(list(output.iterdir()), [])
        self.assertFalse((folder / "logs").exists())
        self.assertFalse((folder / "progress.json").exists())
        self.assertFalse((folder / "training_args.toml").exists())
        self.assertEqual(self.queue._read("AdaRun")["status"], "queued")
        self.assertEqual(self.queue._read("AdaRun"), original_settings)
        self.assertTrue((self.datasets / "Ada").is_dir())

    def test_reset_completed_job_preserves_settings_and_hold(self) -> None:
        stored = self.queue._read("AdaRun")
        stored.update(status="done", hold="1", learning_rate="0.000123", train_steps="2345")
        self.queue._write(stored)
        self.queue.reset_job("AdaRun")
        self.assertEqual(self.queue._read("AdaRun"), {**stored, "status": "paused"})

    def test_job_accepts_discovered_dataset_names_with_spaces_and_punctuation(self) -> None:
        name = "Images été (v2)"
        (self.datasets / name).mkdir()
        self.queue.create_jobs([{"name": "ImportedRun", "datasets": [name], "model": "sdxl"}])
        stored = self.queue._read("ImportedRun")
        self.assertEqual(json.loads(stored["datasets_json"])[0]["name"], name)
        duplicate = self.queue.duplicate_job("ImportedRun")
        self.assertEqual(duplicate["datasets"], [name])

    def test_fix_lora_names_repairs_mismatched_elements(self) -> None:
        output = self.jobs / "AdaRun" / "output"
        output.mkdir(parents=True)
        (output / "OldName-step00000010.safetensors").write_bytes(b"checkpoint")
        (output / "OldName-resume.safetensors").write_bytes(b"resume")
        job = self.queue._read("AdaRun")
        job["status"] = "broken"
        job["hold"] = "1"
        self.queue._write(job)
        self.assertEqual(self.queue.list_jobs()[0]["status"], "broken")
        result = self.queue.fix_lora_names("AdaRun")
        self.assertEqual(result, {"renamed": 2, "conflicts": 0})
        self.assertTrue((output / "AdaRun-step00000010.safetensors").is_file())
        self.assertTrue((output / "AdaRun-resume.safetensors").is_file())
        self.assertEqual(self.queue.list_jobs()[0]["status"], "paused")
        self.assertEqual(self.queue.job_settings("AdaRun")["status"], "resume")

    def test_http_job_edit_and_duplicate_routes(self) -> None:
        from src.web.server import App, TrainerServer

        server = TrainerServer(("127.0.0.1", 0), App(self.datasets, self.archives))
        thread = threading.Thread(target=server.serve_forever, daemon=True)
        thread.start()
        self.addCleanup(server.shutdown)
        self.addCleanup(server.server_close)
        base = f"http://127.0.0.1:{server.server_address[1]}"

        def request(path: str, method: str = "GET", body: dict | None = None) -> dict:
            data = json.dumps(body).encode("utf-8") if body is not None else None
            req = urllib.request.Request(
                base + path,
                data=data,
                headers={"Content-Type": "application/json"},
                method=method,
            )
            with urllib.request.urlopen(req) as response:
                return json.loads(response.read().decode("utf-8"))

        settings = request("/api/jobs/AdaRun")["settings"]
        self.assertEqual(settings["job_name"], "AdaRun")
        from PIL import Image
        Image.new("RGB", (50, 50), "red").save(self.datasets / "Ada" / "preview.png")
        self.queue.snapshot_dataset_thumbnails(["Ada"], self.archives)
        with urllib.request.urlopen(base + "/api/jobs/AdaRun/thumbnail") as response:
            self.assertEqual(response.headers.get_content_type(), "image/png")
            self.assertTrue(response.read().startswith(b"\x89PNG"))
        edited = request("/api/jobs/AdaRun", "PUT", {
            "name": "AdaRun",
            "datasets": ["Ada"],
            "model": "sdxl",
            "learning_rate": "0.0003",
        })
        self.assertEqual(edited["job"]["name"], "AdaRun")
        self.assertEqual(self.queue._read("AdaRun")["learning_rate"], "0.0003")
        duplicated = request("/api/jobs/duplicate", "POST", {"name": "AdaRun"})
        self.assertEqual(duplicated["job"]["name"], "AdaRun_copy")
        renamed = request("/api/jobs/AdaRun", "PUT", {
            "name": "Renamed", "datasets": ["Ada"], "model": "sdxl",
        })
        self.assertEqual(renamed["job"]["name"], "Renamed")
        self.assertEqual(request("/api/jobs/Renamed")["settings"]["job_name"], "Renamed")
        self.assertFalse((self.jobs / "AdaRun").exists())

    def test_merge_writes_beside_the_checkpoints(self) -> None:
        from unittest import mock

        output = self.jobs / "AdaRun" / "output"
        output.mkdir(parents=True)
        (output / "step000100.safetensors").write_bytes(b"a")
        (output / "step000200.safetensors").write_bytes(b"b")
        stored = self.queue._read("AdaRun")
        stored["output_dir"] = str(output)
        stored["status"] = "done"
        self.queue._write(stored)
        def write_output(command, **_kwargs):
            Path(command[command.index("--output_file") + 1]).write_bytes(b"merged")

        runtime = self.merge_runtime()
        with mock.patch("src.runtime_config.runtime_config_for_model", return_value=runtime) as configure, mock.patch(
            "src.train_utils.run_command", side_effect=write_output
        ) as merge:
            result = self.queue.merge_loras("AdaRun", ["step000100.safetensors", "step000200.safetensors"], "balanced", "beta")
        self.assertTrue(result["file"].endswith(".safetensors"))
        command = merge.call_args.args[0]
        self.assertEqual(configure.call_args.args[1], "klein-base-9b")
        self.assertEqual(command[0], str(runtime.musubi_python))
        self.assertEqual(command[command.index("--musubi_src") + 1], str(runtime.musubi_dir / "src"))
        self.assertTrue(command[1].endswith("post_hoc_ema_compat.py"))
        self.assertIn("--no_sort", command)
        self.assertEqual(command[command.index("--beta") + 1], "0.9")
        self.assertNotIn("--sigma_rel", command)
        self.assertTrue(command[command.index("--output_file") + 1].startswith(str(output)))
        self.assertEqual(merge.call_args.kwargs["cwd"], runtime.musubi_dir)
        self.assertTrue(merge.call_args.kwargs["stream_to_logger"])

    def test_ema_merge_skips_the_file_with_no_step_and_keeps_order(self) -> None:
        from unittest import mock

        output = self.jobs / "AdaRun" / "output"
        output.mkdir(parents=True)
        (output / "AdaRun.safetensors").write_bytes(b"final")
        (output / "AdaRun-step000300.safetensors").write_bytes(b"c")
        (output / "AdaRun-step000100.safetensors").write_bytes(b"a")
        (output / "merged_100-200.safetensors").write_bytes(b"old")
        (output / "AdaRun-step000200.safetensors").write_bytes(b"b")
        stored = self.queue._read("AdaRun")
        stored["output_dir"] = str(output)
        self.queue._write(stored)
        expected = [
            "AdaRun-step000100.safetensors",
            "AdaRun-step000200.safetensors",
            "AdaRun-step000300.safetensors",
        ]
        self.assertEqual(self.queue.ema_checkpoint_files("AdaRun"), expected)

        def write_output(command, **_kwargs) -> None:
            Path(command[command.index("--output_file") + 1]).write_bytes(b"merged")

        comfy = Path(self._tmp.name) / "Comfy" / "models"
        with mock.patch("src.runtime_config.runtime_config_for_model", return_value=self.merge_runtime()), mock.patch(
            "src.train_utils.run_command", side_effect=write_output
        ) as merge:
            result = self.queue.merge_loras(
                "AdaRun",
                None,
                "smooth",
                "sigma_rel",
                send_to_comfy=True,
                comfy_path=str(comfy),
            )
        command = merge.call_args.args[0]
        paths = command[4:command.index("--output_file")]
        self.assertEqual([Path(path).name for path in paths], expected)
        self.assertIn("--no_sort", command)
        self.assertEqual(command[command.index("--sigma_rel") + 1], "0.25")
        self.assertTrue((comfy / "loras" / "training" / "AdaRun" / result["file"]).is_file())
        self.assertFalse((output / result["file"]).exists())
        self.assertEqual(Path(result["comfy"]), Path(command[command.index("--output_file") + 1]))
        self.assertEqual(Path(command[command.index("--output_file") + 1]).name, result["file"])

    def test_merge_reports_missing_trainer_and_missing_output(self) -> None:
        from unittest import mock

        output = self.jobs / "AdaRun" / "output"
        output.mkdir()
        for step in (100, 200):
            (output / f"step{step}.safetensors").touch()
        with mock.patch("src.runtime_config.runtime_config_for_model", return_value=None):
            with self.assertRaisesRegex(DatasetError, "trainer Python"):
                self.queue.merge_loras("AdaRun", None, "balanced", "beta")
        runtime = self.merge_runtime()
        with mock.patch("src.runtime_config.runtime_config_for_model", return_value=runtime), mock.patch(
            "src.train_utils.run_command"
        ):
            with self.assertRaisesRegex(DatasetError, "did not produce"):
                self.queue.merge_loras("AdaRun", None, "balanced", "beta")

    def test_send_to_comfy_copies_then_moves_all_loras_into_job_folder(self) -> None:
        output = self.jobs / "AdaRun" / "output"
        output.mkdir()
        filenames = ["AdaRun.safetensors", "AdaRun-step100.safetensors", "AdaRun-beta.safetensors"]
        for filename in filenames:
            (output / filename).write_bytes(filename.encode())
        (output / "training.json").write_text("{}")
        comfy = Path(self._tmp.name) / "Comfy" / "models"
        result = self.queue.send_to_comfy("AdaRun", "copy", str(comfy))
        dest = comfy / "loras" / "training" / "AdaRun"
        self.assertEqual(Path(result["destination"]), dest)
        self.assertCountEqual(result["files"], filenames)
        for filename in filenames:
            self.assertEqual((dest / filename).read_bytes(), (output / filename).read_bytes())
        self.assertFalse((dest / "training.json").exists())
        skipped = self.queue.send_to_comfy("AdaRun", "move", str(comfy))
        self.assertEqual(skipped["files"], [])
        self.assertCountEqual(skipped["skipped"], filenames)
        self.assertTrue(all((output / filename).exists() for filename in filenames))
        for filename in filenames:
            (dest / filename).unlink()
        moved = self.queue.send_to_comfy("AdaRun", "move", str(comfy / "loras"))
        self.assertCountEqual(moved["files"], filenames)
        self.assertTrue(all((dest / filename).exists() for filename in filenames))
        self.assertFalse(any((output / filename).exists() for filename in filenames))
        self.assertTrue((output / "training.json").exists())

    def test_existing_merge_does_not_block_other_comfy_transfers(self) -> None:
        for action in ("copy", "move"):
            with self.subTest(action=action):
                output = self.jobs / "AdaRun" / "output"
                output.mkdir(exist_ok=True)
                filenames = ["AdaRun-step100.safetensors", "AdaRun.safetensors"]
                merged = "AdaRun_sigma_rel_NoOverfit_100-200.safetensors"
                for filename in [*filenames, merged]:
                    (output / filename).write_bytes(b"source")
                comfy = Path(self._tmp.name) / action / "models"
                dest = comfy / "loras/training/AdaRun"
                dest.mkdir(parents=True)
                (dest / merged).write_bytes(b"existing-merge")
                result = self.queue.send_to_comfy("AdaRun", action, str(comfy))
                self.assertCountEqual(result["files"], filenames)
                self.assertEqual(result["skipped"], [merged])
                self.assertEqual((dest / merged).read_bytes(), b"existing-merge")
                self.assertEqual((output / merged).read_bytes(), b"source")
                for filename in filenames:
                    self.assertEqual((dest / filename).read_bytes(), b"source")
                    self.assertEqual((output / filename).exists(), action == "copy")

    def test_merge_to_comfy_uses_unique_destination_without_local_copy(self) -> None:
        from unittest import mock
        from src.lora_merge_utils import next_merged_output_path

        output = self.jobs / "AdaRun/output"
        output.mkdir()
        files = ["AdaRun-step100.safetensors", "AdaRun-step200.safetensors"]
        for filename in files:
            (output / filename).touch()
        comfy = Path(self._tmp.name) / "Comfy/models"
        dest = comfy / "loras/training/AdaRun"
        dest.mkdir(parents=True)
        existing = next_merged_output_path("AdaRun", dest, "beta", "balanced", files)
        existing.write_bytes(b"existing")

        def write_output(command, **kwargs):
            Path(command[command.index("--output_file") + 1]).write_bytes(b"new")

        with mock.patch("src.runtime_config.runtime_config_for_model", return_value=self.merge_runtime()), mock.patch(
            "src.train_utils.run_command", side_effect=write_output
        ):
            result = self.queue.merge_loras("AdaRun", None, "balanced", "beta",
                                            send_to_comfy=True, comfy_path=str(comfy))
            self.assertEqual(Path(result["comfy"]).parent, dest)
            self.assertEqual(Path(result["comfy"]).read_bytes(), b"new")
            self.assertNotEqual(result["file"], existing.name)
            self.assertEqual(existing.read_bytes(), b"existing")
            self.assertFalse((output / result["file"]).exists())
            local = self.queue.merge_loras("AdaRun", None, "balanced", "beta")
            self.assertTrue((output / local["file"]).is_file())
            self.assertNotIn("comfy", local)

    def test_ema_uses_moved_comfy_checkpoints_and_prefers_local_duplicates(self) -> None:
        from unittest import mock

        comfy = Path(self._tmp.name) / "Comfy/models"
        dest = comfy / "loras/training/AdaRun"
        dest.mkdir(parents=True)
        first = "AdaRun-step100.safetensors"
        second = "AdaRun-step200.safetensors"
        for filename in (first, second, "AdaRun.safetensors", "AdaRun_beta_100-200.safetensors"):
            (dest / filename).write_bytes(b"comfy")
        self.assertEqual(self.queue.ema_checkpoint_files("AdaRun", str(comfy)), [first, second])
        self.assertEqual(self.queue.ema_comfy_checkpoint_files("AdaRun", str(comfy)), [first, second])
        output = self.jobs / "AdaRun/output"
        self.assertFalse(output.exists())

        def write_output(command, **kwargs):
            Path(command[command.index("--output_file") + 1]).write_bytes(b"merged")

        with mock.patch("src.runtime_config.runtime_config_for_model", return_value=self.merge_runtime()), mock.patch(
            "src.train_utils.run_command", side_effect=write_output
        ) as run:
            result = self.queue.merge_loras("AdaRun", None, "balanced", "beta", comfy_path=str(comfy))
            command = run.call_args.args[0]
            self.assertEqual(command[4:command.index("--output_file")], [str(dest / first), str(dest / second)])
            self.assertTrue((output / result["file"]).is_file())
            (output / first).write_bytes(b"local")
            self.assertEqual(self.queue.ema_comfy_checkpoint_files("AdaRun", str(comfy)), [second])
            self.queue.merge_loras("AdaRun", [second, first], "balanced", "beta",
                                   send_to_comfy=True, comfy_path=str(comfy))
            command = run.call_args.args[0]
            self.assertEqual(command[4:command.index("--output_file")], [str(output / first), str(dest / second)])
            self.assertEqual((dest / first).read_bytes(), b"comfy")
            self.assertEqual((output / first).read_bytes(), b"local")
            with self.assertRaisesRegex(DatasetError, "not in this job"):
                self.queue.merge_loras("AdaRun", ["../other.safetensors", first], "balanced", "beta",
                                       comfy_path=str(comfy))

    def test_ema_discovery_does_not_create_comfy_folders(self) -> None:
        comfy = Path(self._tmp.name) / "Unconfigured/models"
        self.assertEqual(self.queue.ema_checkpoint_files("AdaRun", str(comfy)), [])
        self.assertFalse(comfy.exists())

    def test_comfy_transfer_and_merge_do_not_overwrite_dangling_symlinks(self) -> None:
        from src.lora_merge_utils import next_merged_output_path

        output = self.jobs / "AdaRun/output"
        output.mkdir()
        filename = "AdaRun.safetensors"
        (output / filename).write_bytes(b"source")
        comfy = Path(self._tmp.name) / "Comfy/models"
        dest = comfy / "loras/training/AdaRun"
        dest.mkdir(parents=True)
        target = dest / filename
        target.symlink_to(dest / "missing")
        result = self.queue.send_to_comfy("AdaRun", "move", str(comfy))
        self.assertEqual(result["files"], [])
        self.assertEqual(result["skipped"], [filename])
        self.assertTrue((output / filename).exists())
        self.assertTrue(target.is_symlink())
        merge_path = next_merged_output_path("AdaRun", dest, "beta", "balanced", ["step100", "step200"])
        merge_path.symlink_to(dest / "missing-merge")
        self.assertNotEqual(next_merged_output_path("AdaRun", dest, "beta", "balanced",
                                                   ["step100", "step200"]), merge_path)

    def test_send_to_comfy_validates_configuration_action_and_running_jobs(self) -> None:
        output = self.jobs / "AdaRun" / "output"
        output.mkdir()
        (output / "AdaRun.safetensors").touch()
        for action, path, message in (
            ("delete", "", "Copy or Move"),
            ("copy", "", "Settings"),
        ):
            with self.subTest(action=action), self.assertRaisesRegex(DatasetError, message):
                self.queue.send_to_comfy("AdaRun", action, path)
        stored = self.queue._read("AdaRun")
        stored["status"] = "running"
        self.queue._write(stored)
        with self.assertRaisesRegex(DatasetError, "Stop the job"):
            self.queue.send_to_comfy("AdaRun", "move", str(Path(self._tmp.name) / "Comfy"))

    def test_http_send_to_comfy_uses_settings_destination(self) -> None:
        from unittest import mock
        from src.web.server import App, TrainerServer

        output = self.jobs / "AdaRun" / "output"
        output.mkdir()
        (output / "AdaRun.safetensors").write_bytes(b"final")
        comfy = Path(self._tmp.name) / "Comfy" / "models"
        server = TrainerServer(("127.0.0.1", 0), App(self.datasets, self.archives))
        threading.Thread(target=server.serve_forever, daemon=True).start()
        self.addCleanup(server.server_close)
        self.addCleanup(server.shutdown)
        request = urllib.request.Request(
            f"http://127.0.0.1:{server.server_address[1]}/api/jobs/send-to-comfy",
            data=json.dumps({"name": "AdaRun", "action": "copy"}).encode(),
            headers={"Content-Type": "application/json"},
        )
        with mock.patch("src.web.server.read_model_settings", return_value={"comfy_path": str(comfy)}):
            with urllib.request.urlopen(request) as response:
                self.assertEqual(json.load(response)["files"], ["AdaRun.safetensors"])
        self.assertEqual((comfy / "loras" / "training" / "AdaRun" / "AdaRun.safetensors").read_bytes(), b"final")

    def test_merge_passes_all_desktop_profile_arguments_unchanged(self) -> None:
        from unittest import mock
        from src.lora_merge_utils import post_hoc_ema_mode_args_for_preset

        output = self.jobs / "AdaRun" / "output"
        output.mkdir()
        for step in (100, 200):
            (output / f"step{step}.safetensors").touch()

        def write_output(command, **_kwargs):
            Path(command[command.index("--output_file") + 1]).touch()

        with mock.patch("src.runtime_config.runtime_config_for_model", return_value=self.merge_runtime()), mock.patch(
            "src.train_utils.run_command", side_effect=write_output
        ) as merge:
            for preset in ("balanced", "smooth", "anti-overfit"):
                for mode, expected in post_hoc_ema_mode_args_for_preset(preset).items():
                    with self.subTest(preset=preset, mode=mode):
                        self.queue.merge_loras("AdaRun", None, preset, mode)
                        command = merge.call_args.args[0]
                        start = command.index("--output_file") + 2
                        self.assertEqual(command[start:-1], expected)
                        self.assertEqual(command[-1], "--no_sort")

    def test_selected_ema_subset_is_numeric_order_and_rejects_empty_or_duplicates(self) -> None:
        from unittest import mock

        output = self.jobs / "AdaRun" / "output"
        output.mkdir()
        for step in (100, 200, 300):
            (output / f"AdaRun-step{step}.safetensors").touch()
        (output / "AdaRun.safetensors").touch()

        def write_output(command, **_kwargs):
            Path(command[command.index("--output_file") + 1]).touch()

        with mock.patch("src.runtime_config.runtime_config_for_model", return_value=self.merge_runtime()), mock.patch(
            "src.train_utils.run_command", side_effect=write_output
        ) as merge:
            self.queue.merge_loras("AdaRun", ["AdaRun-step300.safetensors", "AdaRun-step100.safetensors"], "balanced", "beta")
            command = merge.call_args.args[0]
            self.assertEqual(
                [Path(path).name for path in command[4:command.index("--output_file")]],
                ["AdaRun-step100.safetensors", "AdaRun-step300.safetensors"],
            )
            self.assertIn("--no_sort", command)
            for selection in ([], ["AdaRun-step100.safetensors"], ["AdaRun-step100.safetensors"] * 2):
                with self.subTest(selection=selection), self.assertRaises(DatasetError):
                    self.queue.merge_loras("AdaRun", selection, "balanced", "beta")

    def test_http_ema_checkpoint_list_excludes_finished_and_merged_files(self) -> None:
        from src.web.server import App, TrainerServer

        output = self.jobs / "AdaRun" / "output"
        output.mkdir()
        for filename in ("AdaRun.safetensors", "AdaRun-step200.safetensors", "AdaRun-step100.safetensors", "AdaRun_beta_Balance_100-200.safetensors"):
            (output / filename).touch()
        server = TrainerServer(("127.0.0.1", 0), App(self.datasets, self.archives))
        threading.Thread(target=server.serve_forever, daemon=True).start()
        self.addCleanup(server.server_close)
        self.addCleanup(server.shutdown)
        with urllib.request.urlopen(f"http://127.0.0.1:{server.server_address[1]}/api/jobs/ema-checkpoints?name=AdaRun") as response:
            self.assertEqual(json.load(response)["files"], ["AdaRun-step100.safetensors", "AdaRun-step200.safetensors"])

    def test_archive_moves_only_named_jobs(self) -> None:
        self.queue.create_jobs([
            {"name": "BeaRun", "datasets": ["Ada"], "model": "sdxl"},
            {"name": "CaraRun", "datasets": ["Ada"], "model": "sdxl"},
        ])
        self.queue.hold("BeaRun", True)
        with self.assertRaises(DatasetError) as empty:
            self.queue.archive_finished(self.archives, [])
        self.assertIn("Select", str(empty.exception))
        self.assertEqual([job["name"] for job in self.queue.list_jobs()], ["AdaRun", "BeaRun", "CaraRun"])
        self.assertEqual(self.queue.list_archived(self.archives), [])

        moved = self.queue.archive_finished(self.archives, ["BeaRun", "BeaRun"])
        self.assertEqual(moved, ["BeaRun"])
        self.assertEqual([job["name"] for job in self.queue.list_jobs()], ["AdaRun", "CaraRun"])
        self.assertEqual(self.queue.list_archived(self.archives), ["BeaRun"])
        self.assertTrue((self.archives / "Jobs" / "BeaRun" / "settings.json").is_file())
        self.assertFalse((self.jobs / "BeaRun").exists())

        with self.assertRaises(DatasetError):
            self.queue.archive_finished(self.archives, ["Missing"])
        self.assertEqual([job["name"] for job in self.queue.list_jobs()], ["AdaRun", "CaraRun"])

        self.queue._state = "running"
        self.queue._name = "AdaRun"
        with self.assertRaises(DatasetError):
            self.queue.archive_finished(self.archives, ["AdaRun", "CaraRun"])
        self.assertEqual([job["name"] for job in self.queue.list_jobs()], ["AdaRun", "CaraRun"])
        self.assertEqual(self.queue.list_archived(self.archives), ["BeaRun"])

    def test_archive_keeps_jobs_and_datasets_apart(self) -> None:
        from src.web.datasets import archive_datasets, list_archives, restore_datasets

        datasets = self.datasets
        (datasets / "Bea").mkdir()
        archive_datasets(datasets, self.archives / "Datasets", ["Bea"])
        self.queue.archive_finished(self.archives, ["AdaRun"])
        legacy = self.archives / "Datasets" / "Jobs" / "OldRun"
        legacy.mkdir(parents=True)
        (legacy / "settings.json").write_text("{}\n", encoding="utf-8")

        self.assertTrue((self.archives / "Datasets" / "Bea").is_dir())
        self.assertTrue((self.archives / "Jobs" / "AdaRun" / "settings.json").is_file())
        self.assertEqual([item["name"] for item in list_archives(self.archives / "Datasets")], ["Bea"])
        self.assertEqual(self.queue.list_archived(self.archives), ["AdaRun", "OldRun"])
        self.assertEqual(restore_datasets(datasets, self.archives / "Datasets", ["Bea"]), ["Bea"])
        self.assertTrue((datasets / "Bea").is_dir())
        self.assertFalse((datasets / "Jobs").exists())
        with self.assertRaises(DatasetError):
            restore_datasets(datasets, self.archives / "Datasets", ["Jobs"])

    def test_http_archive_routes_do_not_mix(self) -> None:
        import json
        import threading
        import urllib.request

        from src.web.server import App, TrainerServer, default_archives_root

        self.assertEqual(default_archives_root(Path("/data/Datasets")), Path("/data/Archives"))
        server = TrainerServer(("127.0.0.1", 0), App(self.datasets, self.archives))
        thread = threading.Thread(target=server.serve_forever, daemon=True)
        thread.start()
        self.addCleanup(server.shutdown)
        self.addCleanup(server.server_close)
        base = f"http://127.0.0.1:{server.server_address[1]}"

        def post(path: str, body: dict) -> dict:
            request = urllib.request.Request(
                base + path,
                data=json.dumps(body).encode("utf-8"),
                headers={"Content-Type": "application/json"},
                method="POST",
            )
            with urllib.request.urlopen(request) as response:
                return json.loads(response.read().decode("utf-8"))

        def get(path: str) -> dict:
            with urllib.request.urlopen(base + path) as response:
                return json.loads(response.read().decode("utf-8"))

        archived = post("/api/datasets/archive", {"names": ["Ada"]})
        self.assertEqual(archived["archived"], ["Ada"])
        import urllib.error
        try:
            post("/api/jobs/archive", {})
        except urllib.error.HTTPError as exc:
            self.assertEqual(exc.code, 400)
            self.assertIn("Select", json.loads(exc.read().decode("utf-8"))["error"])
        else:
            self.fail("archiving with no selection should not succeed")
        self.assertEqual([job["name"] for job in self.queue.list_jobs()], ["AdaRun"])
        self.assertEqual(self.queue.list_archived(self.archives), [])
        jobs = post("/api/jobs/archive", {"names": ["AdaRun"]})
        self.assertEqual(jobs["archived"], ["AdaRun"])
        self.assertEqual([item["name"] for item in get("/api/archives")["datasets"]], ["Ada"])
        self.assertEqual(get("/api/job-archives")["jobs"], ["AdaRun"])
        self.assertTrue((self.archives / "Datasets" / "Ada").is_dir())
        self.assertTrue((self.archives / "Jobs" / "AdaRun" / "settings.json").is_file())
        self.assertFalse((self.archives / "Datasets" / "Jobs").exists())
