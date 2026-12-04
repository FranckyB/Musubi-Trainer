from __future__ import annotations

import shutil
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path
from unittest import mock

REPO = Path(__file__).resolve().parents[1]
if str(REPO) not in sys.path:
    sys.path.insert(0, str(REPO))

from src import dataset_audio
from src.dataset_audio import (
    apply_tool,
    denoise_limit_db,
    fix_dataset,
    has_backup,
    can_revert,
    phrase_segments,
    plan_for,
    probe_audio,
    revert_clip,
    revert_dataset,
    transcribe_clip,
    waveform_peaks,
)


def _probe(**overrides: object) -> dict[str, object]:
    base: dict[str, object] = {
        "duration": 30.0,
        "lufs": -16.0,
        "true_peak": -3.0,
        "loudnorm": {},
        "silence_ratio": 0.2,
        "flatness": 0.08,
        "rms_quiet_db": -60.0,
        "rms_loud_db": -14.0,
    }
    base.update(overrides)
    return base


class PlanTests(unittest.TestCase):
    def test_clean_speech_needs_nothing(self) -> None:
        self.assertEqual(plan_for(_probe()), [])

    def test_music_bed_is_separated_before_anything_else(self) -> None:
        self.assertEqual(plan_for(_probe(silence_ratio=0.01, flatness=0.4, rms_quiet_db=-12.0, rms_loud_db=-10.0)), ["separate"])

    def test_short_or_tonal_audio_is_not_treated_as_music(self) -> None:
        self.assertNotIn("separate", plan_for(_probe(duration=2, silence_ratio=0.0, flatness=0.5)))
        self.assertNotIn("separate", plan_for(_probe(silence_ratio=0.0, flatness=0.05)))

    def test_noisy_pauses_are_denoised_and_a_loud_file_is_normalized(self) -> None:
        self.assertEqual(plan_for(_probe(rms_quiet_db=-30.0, rms_loud_db=-10.0)), ["denoise"])
        self.assertIsNone(denoise_limit_db(_probe(rms_quiet_db=-30.0)))
        self.assertEqual(denoise_limit_db(_probe(rms_quiet_db=-42.0)), 12)
        self.assertEqual(plan_for(_probe(lufs=-24.0)), ["normalize"])
        self.assertIn("normalize", plan_for(_probe(true_peak=-0.4)))


class RevertTests(unittest.TestCase):
    def test_short_roformer_input_is_padded_then_output_trimmed(self) -> None:
        import types
        import soundfile as sf
        import numpy as np

        source = self.dataset / "short.wav"
        sf.write(source, np.zeros(193158), 44100)
        dest = self.dataset / "clean.wav"
        config = types.SimpleNamespace(audio=types.SimpleNamespace(hop_length=512, sample_rate=44100),
                                       inference=types.SimpleNamespace(dim_t=690))
        runner = types.SimpleNamespace(is_roformer=True, override_model_segment_size=False, model_data_cfgdict=config)
        def separate(path):
            self.assertGreaterEqual(sf.info(path).frames, 352768)
            output = Path(path).parent / "dry.wav"
            shutil.copy2(path, output)
            return [str(output)]
        fake = mock.Mock(model_instance=runner)
        fake.separate.side_effect = separate
        module = types.ModuleType("audio_separator.separator")
        module.Separator = mock.Mock(return_value=fake)
        with mock.patch.dict(sys.modules, {"audio_separator.separator": module}):
            dataset_audio.denoise_clip(source, dest, 12)
        self.assertAlmostEqual(sf.info(dest).duration, sf.info(source).duration, places=4)

    def test_extract_wav_specifies_muxer_for_partial_filename(self) -> None:
        if not shutil.which("ffmpeg"):
            self.skipTest("ffmpeg is not installed")
        with tempfile.TemporaryDirectory() as folder:
            source = Path(folder) / "video audio [1].mkv"
            dest = Path(folder) / "extracted.wav"
            subprocess.run(["ffmpeg", "-y", "-loglevel", "error", "-f", "lavfi", "-i",
                            "sine=frequency=440:duration=0.2", str(source)], check=True, capture_output=True)
            dataset_audio.extract_wav(source, dest)
            self.assertEqual(dest.read_bytes()[:4], b"RIFF")
            self.assertFalse(dest.with_name(dest.name + ".partial").exists())

    def test_split_moves_sources_and_short_pieces_with_captions(self) -> None:
        source = self.dataset / "take.wav"
        source.write_bytes(b"ORIGINAL")
        source.with_suffix(".txt").write_text("original caption", encoding="utf-8")
        def ffmpeg(arguments):
            Path(arguments[-1]).write_bytes(b"CHUNK")
        with mock.patch("src.dataset_audio._word_rows", return_value=[]), \
             mock.patch("src.dataset_audio.phrase_segments", return_value=[(0, 5, "long"), (5, 5.5, "short")]), \
             mock.patch("src.dataset_audio._ffmpeg", side_effect=ffmpeg):
            result = dataset_audio.split_dataset(self.dataset, lambda line: None, lambda: False, archive_sources=True)
        self.assertEqual(result["chunks"], 1)
        self.assertEqual(result["errors"], 0)
        self.assertFalse(source.exists())
        self.assertTrue((self.dataset / "take_chunk_001.wav").exists())
        self.assertEqual((self.dataset / "processed/take.txt").read_text(), "original caption")
        self.assertEqual((self.dataset / "processed/take_chunk_002.txt").read_text(), "short")

    def test_extract_moves_source_and_caption_to_processed(self) -> None:
        video = self.dataset / "source.mp4"
        video.write_bytes(b"video")
        video.with_suffix(".txt").write_text("caption", encoding="utf-8")
        def extract(source, dest):
            dest.write_bytes(b"audio")
        with mock.patch("src.dataset_audio.extract_wav", side_effect=extract):
            result = apply_tool(self.dataset, lambda line: None, lambda: False, tool="extract")
        self.assertEqual(result["errors"], 0)
        self.assertFalse(video.exists())
        self.assertEqual((self.dataset / "processed/source.mp4").read_bytes(), b"video")
        self.assertEqual((self.dataset / "processed/source.txt").read_text(), "caption")
        self.assertEqual((self.dataset / "source_audio.txt").read_text(), "caption")
        self.assertTrue((self.dataset / "source_audio.wav").exists())

    def test_fix_audio_can_leave_captions_unchanged(self) -> None:
        clip = self.dataset / "clean.wav"
        clip.write_bytes(b"audio")
        with mock.patch("src.dataset_audio.probe_audio", return_value=_probe()), \
             mock.patch("src.dataset_audio.transcribe_clip") as transcribe:
            result = fix_dataset(self.dataset, lambda line: None, lambda: False, transcribe=False)
        transcribe.assert_not_called()
        self.assertEqual(result["errors"], 0)

    def setUp(self) -> None:
        self._tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self._tmp.cleanup)
        self.root = Path(self._tmp.name)
        self.dataset = self.root / "Datasets" / "Voice"
        self.dataset.mkdir(parents=True)
        self._patch = mock.patch("src.dataset_audio.workspace_root", return_value=self.root)
        self._patch.start()
        self.addCleanup(self._patch.stop)

    def test_fix_keeps_the_original_and_revert_can_run_twice(self) -> None:
        clip = self.dataset / "take.mp3"
        clip.write_bytes(b"ORIGINAL")
        seen: list[bytes] = []

        def separate(source: Path, dest: Path) -> None:
            seen.append(source.read_bytes())
            dest.write_bytes(b"VOCAL")

        def transcribe(path: Path, _language: str) -> None:
            path.with_suffix(".txt").write_text("said", encoding="utf-8")

        with mock.patch("src.dataset_audio.probe_audio", return_value=_probe(silence_ratio=0.01, flatness=0.4, rms_quiet_db=-12.0, rms_loud_db=-10.0)), \
             mock.patch("src.dataset_audio.separate_vocals", side_effect=separate), \
             mock.patch("src.dataset_audio.denoise_clip") as denoise, \
             mock.patch("src.dataset_audio.normalize_clip") as normalize, \
             mock.patch("src.dataset_audio.transcribe_clip", side_effect=transcribe):
            outcome = fix_dataset(self.dataset, lambda _line: None, lambda: False)
        self.assertEqual(outcome["fixed"], 1)
        self.assertEqual(outcome["transcribed"], 1)
        self.assertEqual(seen, [b"ORIGINAL"])
        denoise.assert_not_called()
        normalize.assert_not_called()
        self.assertFalse(clip.exists())
        self.assertEqual((self.dataset / "take.wav").read_bytes(), b"VOCAL")
        self.assertEqual((self.dataset / "take.txt").read_text(encoding="utf-8"), "said")
        self.assertTrue(has_backup(self.dataset, self.dataset / "take.wav"))

        with mock.patch("src.dataset_audio.probe_audio", return_value=_probe(silence_ratio=0.01, flatness=0.4, rms_quiet_db=-12.0, rms_loud_db=-10.0)), \
             mock.patch("src.dataset_audio.separate_vocals", side_effect=separate), \
             mock.patch("src.dataset_audio.transcribe_clip", side_effect=transcribe):
            fix_dataset(self.dataset, lambda _line: None, lambda: False)
        self.assertEqual(seen, [b"ORIGINAL", b"ORIGINAL"])

        restored = revert_clip(self.dataset, self.dataset / "take.wav")
        self.assertEqual(restored, "take.mp3")
        self.assertEqual(clip.read_bytes(), b"ORIGINAL")
        self.assertFalse((self.dataset / "take.wav").exists())
        self.assertFalse((self.dataset / "take.txt").exists())
        self.assertTrue(has_backup(self.dataset, clip))
        revert_dataset(self.dataset, lambda _line: None, lambda: False)
        self.assertEqual(clip.read_bytes(), b"ORIGINAL")

    def test_revert_requires_different_bytes_not_just_a_backup(self) -> None:
        clip = self.dataset / "take.wav"
        clip.write_bytes(b"ORIGINAL")
        self.assertFalse(can_revert(self.dataset, clip))
        dataset_audio.ensure_backup(self.dataset, clip)
        self.assertTrue(has_backup(self.dataset, clip))
        self.assertFalse(can_revert(self.dataset, clip))
        clip.write_bytes(b"MODIFIED")
        self.assertTrue(can_revert(self.dataset, clip))
        revert_clip(self.dataset, clip)
        self.assertTrue(has_backup(self.dataset, clip))
        self.assertFalse(can_revert(self.dataset, clip))
        clip.write_bytes(b"longer modified audio")
        self.assertTrue(can_revert(self.dataset, clip))

    def test_a_failed_step_leaves_the_file_untouched(self) -> None:
        clip = self.dataset / "take.wav"
        clip.write_bytes(b"ORIGINAL")

        def separate(_source: Path, _dest: Path) -> None:
            raise RuntimeError("model missing")

        with mock.patch("src.dataset_audio.probe_audio", return_value=_probe(silence_ratio=0.01, flatness=0.4, rms_quiet_db=-12.0, rms_loud_db=-10.0)), \
             mock.patch("src.dataset_audio.separate_vocals", side_effect=separate):
            outcome = fix_dataset(self.dataset, lambda _line: None, lambda: False)
        self.assertEqual(outcome["errors"], 1)
        self.assertEqual(clip.read_bytes(), b"ORIGINAL")
        self.assertTrue(has_backup(self.dataset, clip))
        revert_clip(self.dataset, clip)
        self.assertEqual(clip.read_bytes(), b"ORIGINAL")

    def test_transcribe_reports_before_it_writes_the_caption(self) -> None:
        clip = self.dataset / "audio_input_chunk_003_chunk_001.wav"
        clip.write_bytes(b"ORIGINAL")
        notes: list[str] = []

        def transcribe(path: Path, language: str) -> None:
            self.assertEqual(language, "Auto-detect")
            self.assertIn("Transcribing", notes[-1])
            path.with_suffix(".txt").write_text("hello there", encoding="utf-8")

        with mock.patch("src.dataset_audio.transcribe_clip", side_effect=transcribe):
            outcome = apply_tool(
                self.dataset, lambda _line: None, lambda: False,
                tool="transcribe", language="Auto-detect",
                progress=lambda _done, _total, line: notes.append(line),
            )
        self.assertEqual(outcome["changed"], 1)
        self.assertEqual(outcome["skipped"], 0)
        self.assertEqual(outcome["errors"], 0)
        self.assertEqual((self.dataset / "audio_input_chunk_003_chunk_001.txt").read_text(encoding="utf-8"), "hello there")

    def test_transcribe_skips_existing_captions_unless_overwrite(self) -> None:
        clip = self.dataset / "take.wav"
        clip.write_bytes(b"ORIGINAL")
        clip.with_suffix(".txt").write_text("keep me", encoding="utf-8")
        called: list[str] = []

        def transcribe(path: Path, language: str) -> None:
            called.append(language)
            path.with_suffix(".txt").write_text("new text", encoding="utf-8")

        with mock.patch("src.dataset_audio.transcribe_clip", side_effect=transcribe):
            skipped = apply_tool(
                self.dataset, lambda _line: None, lambda: False,
                tool="transcribe", language="English", overwrite=False,
            )
        self.assertEqual(skipped["changed"], 0)
        self.assertEqual(skipped["skipped"], 1)
        self.assertEqual(called, [])
        self.assertEqual(clip.with_suffix(".txt").read_text(encoding="utf-8"), "keep me")

        with mock.patch("src.dataset_audio.transcribe_clip", side_effect=transcribe):
            replaced = apply_tool(
                self.dataset, lambda _line: None, lambda: False,
                tool="transcribe", language="English", overwrite=True,
            )
        self.assertEqual(replaced["changed"], 1)
        self.assertEqual(replaced["skipped"], 0)
        self.assertEqual(called, ["English"])
        self.assertEqual(clip.with_suffix(".txt").read_text(encoding="utf-8"), "new text")


class ProbeTests(unittest.TestCase):
    def test_a_sine_wave_is_normalized_and_not_split_apart(self) -> None:
        if shutil.which("ffmpeg") is None or shutil.which("ffprobe") is None:
            self.skipTest("ffmpeg is not installed")
        folder = Path(tempfile.mkdtemp())
        self.addCleanup(lambda: shutil.rmtree(folder, ignore_errors=True))
        wav = folder / "sine.wav"
        subprocess.run(
            ["ffmpeg", "-y", "-hide_banner", "-loglevel", "error", "-f", "lavfi", "-i", "sine=frequency=440:duration=1:sample_rate=44100", "-ac", "1", str(wav)],
            check=True,
        )
        probe = probe_audio(wav)
        self.assertGreater(float(probe["duration"]), 0.5)
        self.assertLess(float(probe["flatness"]), 0.2)
        steps = plan_for(probe)
        self.assertIn("normalize", steps)
        self.assertNotIn("separate", steps)
        self.assertNotIn("denoise", steps)

    def test_normalize_keeps_a_backup_and_the_waveform_is_readable(self) -> None:
        if shutil.which("ffmpeg") is None:
            self.skipTest("ffmpeg is not installed")
        folder = Path(tempfile.mkdtemp())
        self.addCleanup(lambda: shutil.rmtree(folder, ignore_errors=True))
        dataset = folder / "Voice"
        dataset.mkdir()
        wav = dataset / "tone.wav"
        subprocess.run(
            ["ffmpeg", "-y", "-hide_banner", "-loglevel", "error", "-f", "lavfi", "-i", "sine=frequency=440:duration=1:sample_rate=44100", "-ac", "1", str(wav)],
            check=True,
        )
        with mock.patch("src.dataset_audio.workspace_root", return_value=folder):
            wave = waveform_peaks(wav, bins=16)
            outcome = apply_tool(dataset, lambda _line: None, lambda: False, tool="normalize")
            self.assertTrue(has_backup(dataset, wav))
        self.assertEqual(len(wave["peaks"]), 16)
        self.assertGreater(float(wave["duration"]), 0.5)
        self.assertEqual(outcome["changed"], 1)
        self.assertEqual(outcome["errors"], 0)


class PhraseSplitTests(unittest.TestCase):
    def test_silence_starts_a_new_clip_and_short_ones_are_dropped(self) -> None:
        words = [
            {"word": "one", "start": 0.0, "end": 8.0},
            {"word": "two", "start": 8.2, "end": 16.0},
            {"word": "gap", "start": 20.0, "end": 20.4},
        ]
        segments = phrase_segments(words, min_duration=10, max_duration=20, silence_trim=1, discard_under=1)
        self.assertEqual(len(segments), 1)
        self.assertEqual(segments[0][2], "one two")
        self.assertGreater(segments[0][1] - segments[0][0], 10)


class WhisperDeviceTests(unittest.TestCase):
    def tearDown(self) -> None:
        dataset_audio._WHISPER = None
        dataset_audio._WHISPER_DEVICE = ""
        dataset_audio._WHISPER_CPU = False

    def _clip(self) -> Path:
        folder = Path(tempfile.mkdtemp())
        self.addCleanup(lambda: shutil.rmtree(folder, ignore_errors=True))
        wav = folder / "take.wav"
        wav.write_bytes(b"RIFF")
        return wav

    def _model(self, devices: list[str], fail_cuda: BaseException | None):
        class FakeModel:
            def __init__(self, *_args, **kwargs):
                devices.append(str(kwargs.get("device")))
                if kwargs.get("device") == "cuda" and fail_cuda is not None:
                    raise fail_cuda

            def transcribe(self, *_args, **_kwargs):
                return [mock.Mock(text="hello there")], None

        return mock.Mock(WhisperModel=FakeModel)

    def test_missing_cublas_uses_the_cpu(self) -> None:
        wav = self._clip()
        devices: list[str] = []
        fake = self._model(devices, RuntimeError("Library libcublas.so.12 is not found or cannot be loaded"))
        with mock.patch.object(dataset_audio, "_cuda", return_value=True), \
             mock.patch.object(dataset_audio, "workspace_root", return_value=wav.parent), \
             mock.patch.dict(sys.modules, {"faster_whisper": fake}):
            transcribe_clip(wav, "English")
        self.assertEqual(devices, ["cuda", "cpu"])
        self.assertEqual(wav.with_suffix(".txt").read_text(encoding="utf-8"), "hello there")
        self.assertEqual(dataset_audio._WHISPER_DEVICE, "cpu")

    def test_a_real_cuda_error_is_not_retried_on_cpu(self) -> None:
        wav = self._clip()
        devices: list[str] = []
        fake = self._model(devices, RuntimeError("CUDA out of memory"))
        with mock.patch.object(dataset_audio, "_cuda", return_value=True), \
             mock.patch.object(dataset_audio, "workspace_root", return_value=wav.parent), \
             mock.patch.dict(sys.modules, {"faster_whisper": fake}):
            with self.assertRaises(RuntimeError):
                transcribe_clip(wav, "English")
        self.assertEqual(devices, ["cuda"])
