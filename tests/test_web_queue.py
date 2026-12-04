from __future__ import annotations

import sys
import tempfile
import unittest
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
if str(REPO) not in sys.path:
    sys.path.insert(0, str(REPO))

from src.web.datasets import DatasetError
from src.web.train_queue import TrainQueue


class QueueActionTests(unittest.TestCase):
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

    def test_hold_delete_restore_and_stop_one(self) -> None:
        held = self.queue.hold("AdaRun", True)
        self.assertEqual(held["status"], "paused")
        self.assertTrue(held["hold"])
        self.assertIsNone(next((job for job in self.queue.list_jobs() if job["status"] == "queued"), None))
        released = self.queue.hold("AdaRun", False)
        self.assertEqual(released["status"], "queued")
        self.assertFalse(released["hold"])

        self.queue.archive_finished(self.archives)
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

    def test_reorder_persists_queue_order(self) -> None:
        self.queue.create_jobs([{"name": "BeaRun", "datasets": ["Ada"], "model": "moss-image"}])
        names = [job["name"] for job in self.queue.list_jobs()]
        self.assertEqual(names, ["AdaRun", "BeaRun"])
        reordered = self.queue.reorder(["BeaRun", "AdaRun"])
        self.assertEqual([job["name"] for job in reordered], ["BeaRun", "AdaRun"])
        self.assertEqual([job["name"] for job in self.queue.list_jobs()], ["BeaRun", "AdaRun"])
        with self.assertRaises(DatasetError):
            self.queue.reorder(["AdaRun"])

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
        with mock.patch("src.post_hoc_ema_compat.merge_lora_weights_with_post_hoc_ema") as merge:
            result = self.queue.merge_loras("AdaRun", ["step000100.safetensors", "step000200.safetensors"], "balanced", "beta")
        self.assertTrue(result["file"].endswith(".safetensors"))
        paths, no_sort, beta1, beta2, sigma, written = merge.call_args.args
        self.assertEqual(len(paths), 2)
        self.assertFalse(no_sort)
        self.assertEqual(beta1, 0.9)
        self.assertIsNone(sigma)
        self.assertTrue(str(written).startswith(str(output)))
