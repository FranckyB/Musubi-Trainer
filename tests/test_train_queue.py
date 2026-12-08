from __future__ import annotations

import json
import sys
import tempfile
import threading
import time
import unittest
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
if str(REPO) not in sys.path:
    sys.path.insert(0, str(REPO))

from PIL import Image

from src.dataset_masks import masked_choice, reset_masked_choice, set_masked_choice
from src.train_sdxl import _sd_scripts_dataset_config
from src.web.train_queue import TrainQueue, prepare_job_folder


def _rgb(path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    Image.new("RGB", (8, 8), (20, 40, 80)).save(path)


class TrainQueueTests(unittest.TestCase):
    def test_queue_releases_caption_models_before_prep_and_runner(self) -> None:
        from unittest.mock import patch
        from src.captioners import caption_image
        self.queue.create_jobs([{"name": "Run", "datasets": ["Ada"], "model": "sdxl"}])
        order = []

        def prepare(*_args):
            order.append("prep")
            return self.jobs / "Run/output"

        def run(*_args):
            order.append("run")
            with self.assertRaisesRegex(RuntimeError, "while training"):
                caption_image("joycaption", "Descriptive", self.datasets / "Ada/0001.png")
            return 0

        self.queue._runner = run
        with patch("src.captioners.unload_captioner", side_effect=lambda: order.append("unload")), \
             patch("src.web.train_queue.prepare_job_folder", side_effect=prepare):
            self.assertEqual(self.queue._run_current("Run"), "done")
        self.assertEqual(order, ["unload", "prep", "run"])

    def setUp(self) -> None:
        self._tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self._tmp.cleanup)
        self.root = Path(self._tmp.name)
        self.datasets = self.root / "Datasets"
        self.jobs = self.root / "Jobs"
        self.datasets.mkdir()
        _rgb(self.datasets / "Ada" / "0001.png")
        _rgb(self.datasets / "Bea" / "0001.png")
        self.queue = TrainQueue(self.jobs, self.datasets, runner=self._runner)
        self.ran: list[str] = []

    def _runner(self, job, logger, cancel) -> int:
        self.ran.append(job["training_name"])
        logger("steps:  10%| | 1/10 [00:01<00:09, 1.00it/s, avr_loss=0.420]")
        self.assertEqual(masked_choice(), job.get("masked_loss") == "1")
        return 0

    def test_one_job_can_combine_datasets(self) -> None:
        created = self.queue.create_jobs([{
            "name": "Ada_Bea_SDXL",
            "model": "sdxl",
            "datasets": ["Ada", "Bea"],
            "repeats": 3,
            "masked": True,
            "optimizer": "adamw8bit",
            "lr": "2e-4",
            "steps": 1000,
        }])
        self.assertEqual(created[0]["datasets"], ["Ada", "Bea"])
        self.assertTrue(created[0]["masked"])
        stored = json.loads((self.jobs / "Ada_Bea_SDXL" / "settings.json").read_text(encoding="utf-8"))
        self.assertEqual(json.loads(stored["datasets_json"])[1]["num_repeats"], 3)
        mixed = self.queue.create_jobs([{
            "name": "Ada_Bea_mixed",
            "model": "sdxl",
            "datasets": [{"name": "Ada", "repeats": 2}, {"name": "Bea", "repeats": 5}],
        }])
        self.assertEqual(mixed[0]["datasets"], ["Ada", "Bea"])
        mixed_stored = json.loads((self.jobs / "Ada_Bea_mixed" / "settings.json").read_text(encoding="utf-8"))
        repeats = [item["num_repeats"] for item in json.loads(mixed_stored["datasets_json"])]
        self.assertEqual(repeats, [2, 5])
        prepare_job_folder(self.jobs, self.datasets, mixed_stored)
        mixed_toml = (self.jobs / "Ada_Bea_mixed" / "dataset.toml").read_text(encoding="utf-8")
        self.assertIn("num_repeats = 2", mixed_toml)
        self.assertIn("num_repeats = 5", mixed_toml)
        output = prepare_job_folder(self.jobs, self.datasets, stored)
        text = (self.jobs / "Ada_Bea_SDXL" / "dataset.toml").read_text(encoding="utf-8")
        self.assertIn(str((self.datasets / "Ada").resolve()), text)
        self.assertIn(str((self.datasets / "Bea").resolve()), text)
        self.assertEqual(text.count("[[datasets]]"), 2)
        self.assertTrue(output.is_dir())

    def test_krea2_balanced_dataset_repeats_are_written_individually(self) -> None:
        self.queue.create_jobs([{
            "name": "Krea_Likeness",
            "model": "krea2",
            "datasets": [{"name": "Ada", "repeats": 1}, {"name": "Bea", "repeats": 4}],
        }])
        job = json.loads((self.jobs / "Krea_Likeness" / "settings.json").read_text(encoding="utf-8"))
        prepare_job_folder(self.jobs, self.datasets, job)
        config = (self.jobs / "Krea_Likeness" / "dataset.toml").read_text(encoding="utf-8")
        self.assertIn("num_repeats = 1", config)
        self.assertIn("num_repeats = 4", config)

    def test_prodigy_forces_learning_rate_and_duplicate_names(self) -> None:
        first = self.queue.create_jobs([{"name": "Ada_SDXL", "model": "sdxl", "datasets": ["Ada"], "optimizer": "prodigy", "lr": "2e-4"}])
        second = self.queue.create_jobs([{"name": "Ada_SDXL", "model": "sdxl", "datasets": ["Ada"], "optimizer": "adamw8bit"}])
        self.assertEqual(first[0]["name"], "Ada_SDXL")
        self.assertEqual(second[0]["name"], "Ada_SDXL_2")
        stored = json.loads((self.jobs / "Ada_SDXL" / "settings.json").read_text(encoding="utf-8"))
        self.assertEqual(stored["learning_rate"], "1")
        self.assertIn("weight_decay=0.01", stored["optimizer_args"])

    def test_start_records_the_loss_line(self) -> None:
        self.queue.create_jobs([{"name": "Ada_SDXL", "model": "sdxl", "datasets": ["Ada"], "masked": False}])
        self.queue.start()
        self.queue._thread.join(timeout=5)
        snap = self.queue.run_snapshot(0)
        self.assertEqual(snap["state"], "done")
        self.assertEqual(self.ran, ["Ada_SDXL"])
        self.assertEqual(snap["progress"]["step"], 1)
        self.assertEqual(snap["loss"], [0.42])
        self.assertEqual(self.queue.list_jobs()[0]["status"], "done")

    def test_queue_runs_enabled_jobs_and_skips_paused(self) -> None:
        self.queue.create_jobs([
            {"name": "Ada_SDXL", "model": "sdxl", "datasets": ["Ada"], "masked": False},
            {"name": "Bea_SDXL", "model": "sdxl", "datasets": ["Bea"], "masked": False},
            {"name": "Cara_SDXL", "model": "sdxl", "datasets": ["Ada"], "masked": False},
        ])
        self.queue.hold("Bea_SDXL", True)
        self.queue.start()
        self.assertTrue(self.queue._thread is not None)
        self.queue._thread.join(timeout=5)
        jobs = {job["name"]: job for job in self.queue.list_jobs()}
        self.assertEqual(self.ran, ["Ada_SDXL", "Cara_SDXL"])
        self.assertEqual(jobs["Ada_SDXL"]["status"], "done")
        self.assertEqual(jobs["Bea_SDXL"]["status"], "paused")
        self.assertEqual(jobs["Cara_SDXL"]["status"], "done")
        self.assertEqual(self.queue.run_snapshot(0)["state"], "done")

    def test_stop_running_job_pauses_it_and_advances(self) -> None:
        started = threading.Event()
        second = threading.Event()
        release_second = threading.Event()

        def runner(job, logger, cancel) -> int:
            name = job["training_name"]
            self.ran.append(name)
            if name == "Ada_SDXL":
                started.set()
                while not cancel():
                    time.sleep(0.01)
                return 0
            logger("steps:  10%| | 1/10 [00:01<00:09, 1.00it/s, avr_loss=0.420]")
            second.set()
            self.assertTrue(release_second.wait(3))
            return 0

        queue = TrainQueue(self.jobs, self.datasets, runner=runner)
        queue.create_jobs([
            {"name": "Ada_SDXL", "model": "sdxl", "datasets": ["Ada"]},
            {"name": "Bea_SDXL", "model": "sdxl", "datasets": ["Bea"]},
            {"name": "Cara_SDXL", "model": "sdxl", "datasets": ["Ada"]},
        ])
        queue.hold("Bea_SDXL", True)
        queue.start()
        self.assertTrue(started.wait(3))
        self.assertEqual(queue.list_jobs()[0]["status"], "running")
        queue.stop_one("Ada_SDXL")
        self.assertTrue(second.wait(3))
        jobs = {job["name"]: job for job in queue.list_jobs()}
        self.assertEqual(jobs["Ada_SDXL"]["status"], "paused")
        self.assertTrue(jobs["Ada_SDXL"]["hold"])
        self.assertEqual(jobs["Bea_SDXL"]["status"], "paused")
        self.assertEqual(jobs["Cara_SDXL"]["status"], "running")
        self.assertEqual(self.ran, ["Ada_SDXL", "Cara_SDXL"])
        release_second.set()
        queue._thread.join(timeout=5)
        jobs = {job["name"]: job for job in queue.list_jobs()}
        self.assertEqual(jobs["Cara_SDXL"]["status"], "done")
        self.assertEqual(jobs["Ada_SDXL"]["status"], "paused")

    def test_toolbar_stop_does_not_start_the_next_job(self) -> None:
        started = threading.Event()

        def runner(job, logger, cancel) -> int:
            self.ran.append(job["training_name"])
            started.set()
            while not cancel():
                time.sleep(0.01)
            return 0

        queue = TrainQueue(self.jobs, self.datasets, runner=runner)
        queue.create_jobs([
            {"name": "Ada_SDXL", "model": "sdxl", "datasets": ["Ada"]},
            {"name": "Cara_SDXL", "model": "sdxl", "datasets": ["Ada"]},
        ])
        queue.start()
        self.assertTrue(started.wait(3))
        queue.stop()
        queue._thread.join(timeout=5)
        jobs = {job["name"]: job for job in queue.list_jobs()}
        self.assertEqual(self.ran, ["Ada_SDXL"])
        self.assertEqual(jobs["Ada_SDXL"]["status"], "cancelled")
        self.assertFalse(jobs["Ada_SDXL"]["hold"])
        self.assertEqual(jobs["Cara_SDXL"]["status"], "queued")

    def test_failed_job_is_paused_and_queue_continues(self) -> None:
        def runner(job, logger, cancel) -> int:
            self.ran.append(job["training_name"])
            return 0 if job["training_name"] == "Cara_SDXL" else 1

        queue = TrainQueue(self.jobs, self.datasets, runner=runner)
        queue.create_jobs([
            {"name": "Ada_SDXL", "model": "sdxl", "datasets": ["Ada"]},
            {"name": "Cara_SDXL", "model": "sdxl", "datasets": ["Ada"]},
        ])
        queue.start()
        queue._thread.join(timeout=5)
        jobs = {job["name"]: job for job in queue.list_jobs()}
        self.assertEqual(self.ran, ["Ada_SDXL", "Cara_SDXL"])
        self.assertEqual(jobs["Ada_SDXL"]["status"], "paused")
        self.assertTrue(jobs["Ada_SDXL"]["hold"])
        self.assertEqual(jobs["Cara_SDXL"]["status"], "done")

    def test_masked_choice_can_turn_loss_off(self) -> None:
        dataset = self.datasets / "Ada"
        Image.new("L", (8, 8), 255).save(dataset / "0001-masklabel.png")
        config = self.root / "dataset.toml"
        config.write_text(f'[[datasets]]\nimage_directory = "{dataset}"\nnum_repeats = 1\n', encoding="utf-8")
        token = set_masked_choice(False)
        try:
            _out, masked = _sd_scripts_dataset_config(config, lambda _line: None)
        finally:
            reset_masked_choice(token)
        self.assertFalse(masked)
        self.assertNotIn("conditioning_data_dir", _out.read_text(encoding="utf-8"))
