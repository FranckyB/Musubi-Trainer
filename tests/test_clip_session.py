from __future__ import annotations

import shutil
import subprocess
import tempfile
import unittest
from pathlib import Path
from unittest import mock

from src.web.clip_session import (
    commit_clip_session,
    discard_clip_session,
    edit_clip_session,
    open_clip_session,
)


def _tone(path: Path, seconds: float) -> None:
    subprocess.run(
        [
            "ffmpeg", "-y", "-hide_banner", "-loglevel", "error",
            "-f", "lavfi", "-i", f"sine=frequency=440:duration={seconds}",
            "-ac", "1", "-ar", "44100", str(path),
        ],
        check=True,
    )


class ClipSessionTests(unittest.TestCase):
    def setUp(self) -> None:
        self._tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self._tmp.cleanup)
        self.root = Path(self._tmp.name)
        self.dataset = self.root / "Datasets" / "Voice"
        self.dataset.mkdir(parents=True)
        _tone(self.dataset / "take.wav", 3)
        self._patch = mock.patch("src.dataset_audio.workspace_root", return_value=self.root)
        self._patch.start()
        self.addCleanup(self._patch.stop)
        self.session_id = ""

    def tearDown(self) -> None:
        if self.session_id:
            discard_clip_session(self.session_id)

    def test_trim_stays_on_the_copy_until_ok(self) -> None:
        opened = open_clip_session(self.dataset, "take")
        self.session_id = str(opened["id"])
        self.assertGreater(float(opened["duration"]), 2.5)
        original = (self.dataset / "take.wav").read_bytes()

        trimmed = edit_clip_session(self.session_id, "trim", 0.4, 1.2)
        self.assertLess(float(trimmed["duration"]), 1.2)
        self.assertEqual((self.dataset / "take.wav").read_bytes(), original)

        committed = commit_clip_session(self.session_id)
        self.session_id = ""
        self.assertEqual(committed["file"], "take.wav")
        self.assertNotEqual((self.dataset / "take.wav").read_bytes(), original)
        self.assertTrue((self.root / "Temp" / "dataset_audio_backups" / "Voice" / "take.wav" / "original.wav").is_file())

    def test_cancel_leaves_the_dataset_clip(self) -> None:
        opened = open_clip_session(self.dataset, "take")
        self.session_id = str(opened["id"])
        original = (self.dataset / "take.wav").read_bytes()
        edit_clip_session(self.session_id, "trim", 0, 0.5)
        discard_clip_session(self.session_id)
        self.session_id = ""
        self.assertEqual((self.dataset / "take.wav").read_bytes(), original)
        self.assertFalse((self.root / "Temp" / "clip_sessions").exists() and any((self.root / "Temp" / "clip_sessions").iterdir()))

    def test_normalize_replaces_the_working_copy(self) -> None:
        opened = open_clip_session(self.dataset, "take")
        self.session_id = str(opened["id"])
        working = self.root / "Temp" / "clip_sessions" / self.session_id / "working.wav"
        before = working.read_bytes()

        def normalize(source: Path, dest: Path, _probe: dict[str, object]) -> None:
            shutil.copyfile(source, dest)
            dest.write_bytes(dest.read_bytes() + b"norm")

        with mock.patch("src.web.clip_session.normalize_clip", side_effect=normalize), \
             mock.patch("src.web.clip_session.probe_audio", return_value={}):
            edited = edit_clip_session(self.session_id, "normalize")
        self.assertTrue(edited["dirty"])
        self.assertNotEqual(working.read_bytes(), before)
        self.assertTrue(working.read_bytes().endswith(b"norm"))

    def test_fix_uses_shared_cleanup_without_changing_dataset_until_commit(self) -> None:
        opened = open_clip_session(self.dataset, "take")
        self.session_id = str(opened["id"])
        original = (self.dataset / "take.wav").read_bytes()
        def clean(source, folder, stop):
            produced = folder / "step-normalize.wav"
            produced.write_bytes(source.read_bytes() + b"fixed")
            return produced, ["normalize"]
        with mock.patch("src.web.clip_session.dataset_audio.clean_audio", side_effect=clean):
            result = edit_clip_session(self.session_id, "fix")
        self.assertTrue(result["dirty"])
        self.assertEqual((self.dataset / "take.wav").read_bytes(), original)
        folder = self.root / "Temp/clip_sessions" / self.session_id
        self.assertFalse((folder / "step-normalize.wav").exists())
        self.assertTrue((folder / "working.wav").read_bytes().endswith(b"fixed"))


if __name__ == "__main__":
    unittest.main()
