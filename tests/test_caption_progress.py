"""Caption jobs must report progress after each picture is written."""
from __future__ import annotations

import sys
import tempfile
import time
import unittest
from pathlib import Path
from unittest import mock

from PIL import Image

REPO = Path(__file__).resolve().parents[1]
if str(REPO) not in sys.path:
    sys.path.insert(0, str(REPO))

from src.web.server import ToolJobs


def _rgb(path: Path, size: tuple[int, int] = (8, 4)) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    Image.new("RGB", size, (20, 40, 80)).save(path)


class CaptionProgressTests(unittest.TestCase):
    def setUp(self) -> None:
        self._tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self._tmp.cleanup)
        self.root = Path(self._tmp.name) / "Datasets"
        self.root.mkdir()
        for index in range(1, 4):
            _rgb(self.root / "Batch" / f"{index:04d}.png")

    def test_progress_sees_each_caption_as_it_is_written(self) -> None:
        jobs = ToolJobs(self.root)
        seen: list[tuple[int, str, str]] = []
        real_progress = jobs._progress

        def track(kind: str, done: int, message: str) -> None:
            caption = (self.root / "Batch" / f"{done:04d}.txt").read_text(encoding="utf-8")
            seen.append((done, message, caption))
            real_progress(kind, done, message)

        with mock.patch.object(jobs, "_progress", side_effect=track):
            jobs.start_captions(
                "Batch",
                "",
                "Caption",
                only_missing=False,
                stems=None,
                trigger="bella",
                static=True,
            )
            for _ in range(100):
                if jobs.snapshot("caption")["state"] != "running":
                    break
                time.sleep(0.02)

        snap = jobs.snapshot("caption")
        self.assertEqual(snap["state"], "done")
        self.assertEqual([item[0] for item in seen], [1, 2, 3])
        self.assertTrue(all(item[2] == "bella" for item in seen))
        self.assertIn("0001.png", seen[0][1])
        self.assertIn("0003.png", seen[2][1])


if __name__ == "__main__":
    unittest.main()
