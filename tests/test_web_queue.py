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


def _stub_merge_imports() -> None:
    """The merge helper imports torch at load time. Tests only need the call shape."""
    import sys
    import types

    for name in ("torch", "safetensors", "safetensors.torch"):
        if name in sys.modules:
            continue
        try:
            __import__(name)
        except ModuleNotFoundError:
            sys.modules[name] = types.ModuleType(name)
    saver = sys.modules["safetensors.torch"]
    if not hasattr(saver, "save_file"):
        saver.save_file = lambda *_args, **_kwargs: None


class QueueActionTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        _stub_merge_imports()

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

        def write_output(*args: object) -> None:
            Path(str(args[5])).write_bytes(b"merged")

        comfy = Path(self._tmp.name) / "Comfy" / "models"
        with mock.patch("src.post_hoc_ema_compat.merge_lora_weights_with_post_hoc_ema", side_effect=write_output) as merge:
            result = self.queue.merge_loras(
                "AdaRun",
                None,
                "smooth",
                "sigma_rel",
                send_to_comfy=True,
                comfy_path=str(comfy),
            )
        paths, no_sort, _beta1, _beta2, sigma, written = merge.call_args.args
        self.assertEqual([Path(path).name for path in paths], expected)
        self.assertTrue(no_sort)
        self.assertEqual(sigma, 0.25)
        self.assertTrue((comfy / "loras" / result["file"]).is_file())
        self.assertEqual(Path(str(written)).name, result["file"])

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
