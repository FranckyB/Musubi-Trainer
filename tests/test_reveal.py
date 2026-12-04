from __future__ import annotations

import json
import sys
import tempfile
import threading
import unittest
import urllib.error
import urllib.request
from pathlib import Path
from unittest.mock import patch

REPO = Path(__file__).resolve().parents[1]
if str(REPO) not in sys.path:
    sys.path.insert(0, str(REPO))

from PIL import Image

from src.web.reveal import RevealUnavailable, open_in_file_manager
from src.web.server import App, TrainerServer
from src.web.train_queue import TrainQueue


def _rgb(path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    Image.new("RGB", (8, 8), (20, 40, 80)).save(path)


def _post(url: str, body: dict | None = None) -> dict:
    payload = json.dumps(body or {}).encode("utf-8")
    request = urllib.request.Request(
        url,
        data=payload,
        headers={"Content-Type": "application/json"},
        method="POST",
    )
    with urllib.request.urlopen(request) as response:
        return json.loads(response.read().decode("utf-8"))


class RevealTests(unittest.TestCase):
    def test_linux_uses_xdg_open(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            folder = Path(tmp)
            with patch("src.web.reveal.platform.system", return_value="Linux"), patch(
                "src.web.reveal.subprocess.Popen"
            ) as popen:
                result = open_in_file_manager(folder)
            self.assertTrue(result["ok"])
            self.assertEqual(Path(str(result["path"])), folder.resolve())
            popen.assert_called_once()
            self.assertEqual(popen.call_args.args[0][:2], ["xdg-open", str(folder.resolve())])

    def test_macos_uses_open(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            folder = Path(tmp)
            with patch("src.web.reveal.platform.system", return_value="Darwin"), patch(
                "src.web.reveal.subprocess.Popen"
            ) as popen:
                open_in_file_manager(folder)
            self.assertEqual(popen.call_args.args[0][:2], ["open", str(folder.resolve())])

    def test_windows_uses_startfile(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            folder = Path(tmp)
            with patch("src.web.reveal.platform.system", return_value="Windows"), patch(
                "src.web.reveal.os.startfile", create=True
            ) as startfile:
                open_in_file_manager(folder)
            startfile.assert_called_once_with(str(folder.resolve()))

    def test_missing_folder_raises(self) -> None:
        with self.assertRaises(FileNotFoundError):
            open_in_file_manager(Path("/tmp/musubi-missing-folder-xyz"))

    def test_os_error_is_unavailable(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            with patch("src.web.reveal.platform.system", return_value="Linux"), patch(
                "src.web.reveal.subprocess.Popen", side_effect=OSError("no xdg")
            ):
                with self.assertRaises(RevealUnavailable):
                    open_in_file_manager(Path(tmp))


class RevealApiTests(unittest.TestCase):
    def setUp(self) -> None:
        self._tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self._tmp.cleanup)
        self.root = Path(self._tmp.name) / "Datasets"
        self.archives = Path(self._tmp.name) / "Archives" / "Datasets"
        self.root.mkdir()
        _rgb(self.root / "Ada" / "0001.png")
        self.server = TrainerServer(("127.0.0.1", 0), App(self.root, self.archives))
        thread = threading.Thread(target=self.server.serve_forever, daemon=True)
        thread.start()
        self.addCleanup(self.server.shutdown)
        self.addCleanup(self.server.server_close)
        self.port = self.server.server_address[1]
        self.base = f"http://127.0.0.1:{self.port}"

    def test_open_dataset_endpoint(self) -> None:
        with patch("src.web.server.open_in_file_manager", return_value={"ok": True, "path": str((self.root / "Ada").resolve())}) as reveal:
            payload = _post(f"{self.base}/api/datasets/Ada/open")
        reveal.assert_called_once()
        self.assertEqual(payload["ok"], True)
        self.assertEqual(Path(payload["path"]), (self.root / "Ada").resolve())

    def test_open_missing_dataset_is_404(self) -> None:
        with self.assertRaises(urllib.error.HTTPError) as raised:
            _post(f"{self.base}/api/datasets/Missing/open")
        self.assertEqual(raised.exception.code, 404)

    def test_open_job_output_endpoint(self) -> None:
        queue = self.server.app.queue
        queue.create_jobs([{"name": "Ada_SDXL", "model": "sdxl", "datasets": ["Ada"]}])
        expected = queue.output_folder("Ada_SDXL")
        with patch("src.web.server.open_in_file_manager", return_value={"ok": True, "path": str(expected)}) as reveal:
            payload = _post(f"{self.base}/api/jobs/open-output", {"name": "Ada_SDXL"})
        reveal.assert_called_once()
        self.assertEqual(payload["path"], str(expected))
        self.assertTrue(expected.is_dir())

    def test_output_folder_creates_missing_dir(self) -> None:
        jobs = Path(self._tmp.name) / "JobsExtra"
        datasets = self.root
        queue = TrainQueue(jobs, datasets)
        queue.create_jobs([{"name": "Bea_SDXL", "model": "sdxl", "datasets": ["Ada"]}])
        output = jobs / "Bea_SDXL" / "output"
        self.assertFalse(output.exists())
        opened = queue.output_folder("Bea_SDXL")
        self.assertEqual(opened, output.resolve())
        self.assertTrue(output.is_dir())


if __name__ == "__main__":
    unittest.main()
