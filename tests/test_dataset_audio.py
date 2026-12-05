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

    @unittest.skipUnless(shutil.which("ffmpeg") and shutil.which("ffprobe"), "ffmpeg and ffprobe required")
    def test_minimax_split_outputs_word_aligned_clips_and_pads_after_cut(self) -> None:
        import wave
        import array
        from src.web.train_queue import prepare_job_folder
        import json

        source = self.dataset / "take.wav"
        with wave.open(str(source), "wb") as file:
            file.setnchannels(1)
            file.setsampwidth(2)
            file.setframerate(8000)
            file.writeframes(b"\0\x20" * (8000 * 11))
        words = [
            {"word": "first", "start": 0.1, "end": 0.5},
            {"word": "middle", "start": 5.4, "end": 5.8},
            {"word": "last", "start": 10.5, "end": 10.8},
        ]
        with mock.patch("src.dataset_audio._word_rows", return_value=words):
            result = dataset_audio.split_dataset(self.dataset, lambda _: None, lambda: False, minimax=True, archive_sources=True)
        self.assertEqual(result["errors"], 0)
        self.assertEqual(result["chunks"], 3)
        self.assertTrue((self.dataset / "processed/take.wav").exists())
        chunks = sorted(self.dataset.glob("take_chunk_*.wav"))
        self.assertEqual([path.with_suffix(".txt").read_text() for path in chunks], ["first", "middle", "last"])
        for path in chunks:
            with wave.open(str(path), "rb") as file:
                self.assertEqual(file.getnframes(), 229320)
                self.assertEqual(file.getframerate(), 44100)
                samples = array.array("h", file.readframes(file.getnframes()))
            self.assertGreater(max(samples[:4410]), 1000)
            self.assertEqual(max(abs(value) for value in samples[44100:]), 0)
        job = {"training_name": "MiniMax", "model": "minimax-h3", "datasets_json": json.dumps([{"name": "Voice"}])}
        prepare_job_folder(self.root / "Jobs", self.root / "Datasets", job)

    @unittest.skipUnless(shutil.which("ffmpeg") and shutil.which("ffprobe"), "ffmpeg and ffprobe required")
    def test_minimax_split_skips_no_speech_and_keeps_source(self) -> None:
        import wave
        source = self.dataset / "short.wav"
        with wave.open(str(source), "wb") as file:
            file.setnchannels(1)
            file.setsampwidth(2)
            file.setframerate(8000)
            file.writeframes(b"\0\x20" * 8000)
        with mock.patch("src.dataset_audio._word_rows", return_value=[]):
            result = dataset_audio.split_dataset(self.dataset, lambda _: None, lambda: False, minimax=True, archive_sources=True)
        self.assertEqual(result["chunks"], 0)
        self.assertEqual(result["skipped"], 1)
        self.assertEqual(result["errors"], 0)
        self.assertTrue(source.exists())
        self.assertEqual(list(self.dataset.glob("short_chunk_*")), [])

    @unittest.skipUnless(shutil.which("ffmpeg") and shutil.which("ffprobe"), "ffmpeg and ffprobe required")
    def test_minimax_preserves_audio_of_word_crossing_old_window_boundary(self) -> None:
        import array
        import wave

        rate = 44100
        samples = array.array("h", [0]) * (rate * 7)
        for start, end, level in ((0.1, 0.5, 8192), (4.8, 5.2, 8192), (5.3, 5.8, -8192)):
            left, right = round(start * rate), round(end * rate)
            samples[left:right] = array.array("h", [level]) * (right - left)
        source = self.dataset / "boundary.wav"
        with wave.open(str(source), "wb") as file:
            file.setnchannels(1)
            file.setsampwidth(2)
            file.setframerate(rate)
            file.writeframes(samples.tobytes())
        words = [
            {"word": "First", "start": 0.1, "end": 0.5},
            {"word": "complete", "start": 4.8, "end": 5.2},
            {"word": "not", "start": 5.3, "end": 5.3},
            {"word": "Next.", "start": 5.3, "end": 5.8},
        ]
        with mock.patch("src.dataset_audio._word_rows", return_value=words), \
             self.assertLogs("src.dataset_audio", level="WARNING"):
            result = dataset_audio.split_dataset(
                self.dataset, lambda _: None, lambda: False, minimax=True, silence_trim=0)
        self.assertEqual(result["errors"], 0)
        self.assertEqual(result["chunks"], 2)
        chunks = sorted(self.dataset.glob("boundary_chunk_*.wav"))
        self.assertEqual([path.with_suffix(".txt").read_text() for path in chunks], ["First complete", "not Next."])
        output = []
        for path in chunks:
            with wave.open(str(path), "rb") as file:
                self.assertEqual(file.getnframes(), 229320)
                output.append(array.array("h", file.readframes(file.getnframes())))
        self.assertTrue(all(value == 8192 for value in output[0][round(4.71 * rate):round(5.09 * rate)]))
        self.assertTrue(all(value == 0 for value in output[0][round(5.11 * rate):]))
        self.assertTrue(all(value == -8192 for value in output[1][round(0.01 * rate):round(0.49 * rate)]))
        self.assertTrue(all(value == 0 for value in output[1][rate:]))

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
    @unittest.skipUnless(shutil.which("ffmpeg") and shutil.which("ffprobe"), "ffmpeg and ffprobe required")
    def test_normalization_targets_gentler_loudness(self) -> None:
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            source = root / "quiet.wav"
            output = root / "normalized.wav"
            subprocess.run(
                ["ffmpeg", "-y", "-loglevel", "error", "-f", "lavfi", "-i",
                 "sine=frequency=440:duration=5:sample_rate=44100", "-af", "volume=0.25", str(source)],
                check=True, capture_output=True,
            )
            measured = probe_audio(source)
            self.assertIn("normalize", plan_for(measured))
            dataset_audio.normalize_clip(source, output, measured)
            result = probe_audio(output)
            self.assertAlmostEqual(float(result["lufs"]), -18.0, delta=0.5)
            self.assertLessEqual(float(result["true_peak"]), -1.4)
            self.assertNotIn("normalize", plan_for(result))

    @unittest.skipUnless(shutil.which("ffmpeg") and shutil.which("ffprobe"), "ffmpeg and ffprobe required")
    def test_normalization_limits_peaks_for_loud_and_transient_audio(self) -> None:
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            for name, expression in (
                ("loud", "0.9*sin(2*PI*440*t)"),
                ("transient", "if(lt(mod(t,2),0.02),0.95,0.015)*sin(2*PI*440*t)"),
            ):
                with self.subTest(source=name):
                    source = root / f"{name}.wav"
                    output = root / f"{name}-normalized.wav"
                    subprocess.run(
                        ["ffmpeg", "-y", "-loglevel", "error", "-f", "lavfi", "-i",
                         f"aevalsrc='{expression}':s=44100:d=6", str(source)],
                        check=True, capture_output=True,
                    )
                    measured = probe_audio(source)
                    self.assertIn("normalize", plan_for(measured))
                    dataset_audio.normalize_clip(source, output, measured)
                    result = probe_audio(output)
                    self.assertLess(float(result["true_peak"]), 0.0)
                    if name == "loud":
                        self.assertNotIn("normalize", plan_for(result))

    def test_fix_normalization_thresholds_remain_unchanged(self) -> None:
        for lufs, expected in ((-20.1, True), (-20.0, False), (-18.0, False),
                               (-12.0, False), (-11.9, True)):
            with self.subTest(lufs=lufs):
                self.assertEqual("normalize" in plan_for(_probe(lufs=lufs)), expected)
        self.assertIn("normalize", plan_for(_probe(lufs=-18.0, true_peak=-0.9)))

    def test_normalization_target_with_and_without_measurements(self) -> None:
        for measured in ({}, {"input_i": "-24", "input_tp": "-5", "input_lra": "3",
                               "input_thresh": "-34", "target_offset": "0", "normalization_type": "linear"}):
            with self.subTest(measured=measured), mock.patch("src.dataset_audio._ffmpeg") as run:
                dataset_audio.normalize_clip(Path("input.wav"), Path("output.wav"), {"loudnorm": measured})
                audio_filter = run.call_args.args[0][run.call_args.args[0].index("-af") + 1]
                self.assertTrue(audio_filter.startswith("loudnorm=I=-18:TP=-1.5:LRA=11"))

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
    def test_minimax_keeps_zero_duration_words_with_neighboring_speech(self) -> None:
        words = [
            {"word": "I", "start": 503.4, "end": 503.76},
            {"word": "not", "start": 503.76, "end": 503.76},
            {"word": "really", "start": 503.76, "end": 503.76},
            {"word": "sure.", "start": 503.8, "end": 504.2},
            {"word": "End", "start": 505, "end": 505.5},
            {"word": "now.", "start": 505.5, "end": 505.5},
        ]
        original = [dict(word) for word in words]
        with self.assertLogs("src.dataset_audio", level="WARNING") as logs:
            segments = dataset_audio.minimax_segments(words, 506, silence_trim=1)
        self.assertEqual([text for _, _, text in segments], ["I not really sure.", "End now."])
        self.assertEqual([start for start, _, _ in segments], [503.4, 505])
        self.assertEqual(words, original)
        self.assertIn("zero-duration", logs.output[0])

    def test_minimax_zero_duration_word_at_limit_stays_with_following_word(self) -> None:
        words = [
            {"word": "First.", "start": 0, "end": 5.16},
            {"word": "not", "start": 5.16, "end": 5.16},
            {"word": "cut.", "start": 5.17, "end": 5.6},
        ]
        with self.assertLogs("src.dataset_audio", level="WARNING"):
            segments = dataset_audio.minimax_segments(words, 7, silence_trim=1)
        self.assertEqual([text for _, _, text in segments], ["First.", "not cut."])
        self.assertEqual(segments[1][0], 5.16)
        self.assertLessEqual(segments[0][1], segments[1][0])

    def test_minimax_keeps_boundary_words_and_original_timestamps(self) -> None:
        words = [
            {"word": "First", "start": 0.0, "end": 1.0},
            {"word": "boundary", "start": 4.8, "end": 5.16},
            {"word": "next", "start": 5.17, "end": 5.5},
            {"word": "last.", "start": 9.8, "end": 10.0},
        ]
        segments = dataset_audio.minimax_segments(words, 12, silence_trim=0)
        self.assertEqual([text for _, _, text in segments], ["First boundary", "next last."])
        self.assertEqual([start for start, _, _ in segments], [0.0, 5.17])
        self.assertGreaterEqual(segments[0][1], 5.16)
        self.assertLessEqual(segments[0][1], dataset_audio.MINIMAX_TRAIN_SECONDS)
        self.assertLessEqual(segments[0][1], segments[1][0])
        self.assertEqual(words[1]["start"], 4.8)

    def test_minimax_prefers_sentence_and_pause_boundaries_without_short_clip_merging(self) -> None:
        words = [
            {"word": "Hello.", "start": 2.0, "end": 2.5},
            {"word": "Next", "start": 2.6, "end": 3.0},
            {"word": "phrase", "start": 3.1, "end": 3.5},
            {"word": "After", "start": 5.0, "end": 5.5},
            {"word": "pause.", "start": 5.6, "end": 6.0},
        ]
        segments = dataset_audio.minimax_segments(words, 8, silence_trim=1)
        self.assertEqual(segments, [(2.0, 2.6, "Hello."), (2.6, 3.85, "Next phrase"),
                                    (5.0, 6.35, "After pause.")])

    def test_minimax_rejects_unusable_word_timestamps_instead_of_cutting_words(self) -> None:
        for words in (
            [{"word": "long", "start": 0, "end": 6}],
            [{"word": "invalid", "start": float("nan"), "end": 1}],
            [{"word": "outside", "start": 9, "end": 11}],
            [{"word": "reversed", "start": 2, "end": 1}],
            [{"word": "untimed", "start": 1, "end": 1}],
            [{"word": "zero", "start": 0, "end": 0},
             {"word": "distant", "start": 6, "end": 6.5}],
            [{"word": "one", "start": 0, "end": 5},
             {"word": "overlap", "start": 4.9, "end": 6}],
        ):
            with self.subTest(words=words), self.assertRaises(RuntimeError):
                dataset_audio.minimax_segments(words, 10, silence_trim=1)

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

    def test_lazy_cuda_library_failure_retries_captions_and_split_words_on_cpu(self) -> None:
        wav = self._clip()
        for words in (False, True):
            with self.subTest(word_timestamps=words):
                dataset_audio._WHISPER = None
                dataset_audio._WHISPER_DEVICE = ""
                dataset_audio._WHISPER_CPU = False
                devices: list[str] = []
                calls: list[dict[str, object]] = []

                class FakeModel:
                    def __init__(self, *_args, **kwargs):
                        self.device = kwargs["device"]
                        devices.append(self.device)

                    def transcribe(self, *_args, **kwargs):
                        calls.append(kwargs)

                        def segments():
                            if self.device == "cuda":
                                yield mock.Mock(text="partial GPU result", words=[
                                    mock.Mock(word="partial", start=0, end=1)])
                                raise RuntimeError("Library libcublas.so.12 is not found or cannot be loaded")
                            yield mock.Mock(text="hello there", words=[
                                mock.Mock(word="hello", start=0.2, end=0.6)])

                        return segments(), None

                with mock.patch.object(dataset_audio, "_cuda", return_value=True), \
                     mock.patch.object(dataset_audio, "_preload_cuda_libs"), \
                     mock.patch.object(dataset_audio, "workspace_root", return_value=wav.parent), \
                     mock.patch.dict(sys.modules, {"faster_whisper": mock.Mock(WhisperModel=FakeModel)}), \
                     self.assertLogs("src.dataset_audio", level="WARNING") as logs:
                    if words:
                        self.assertEqual(dataset_audio._word_rows(wav, "English"),
                                         [{"word": "hello", "start": 0.2, "end": 0.6}])
                    else:
                        transcribe_clip(wav, "English")
                        self.assertEqual(wav.with_suffix(".txt").read_text(), "hello there")
                self.assertIn("retrying on CPU", logs.output[0])
                self.assertEqual(devices, ["cuda", "cpu"])
                self.assertEqual(calls[0], calls[1])
                self.assertEqual(calls[0].get("word_timestamps", False), words)
                self.assertEqual(dataset_audio._WHISPER_DEVICE, "cpu")

    def test_lazy_non_library_error_is_not_retried_and_keeps_caption(self) -> None:
        wav = self._clip()
        wav.with_suffix(".txt").write_text("original")

        def segments():
            yield mock.Mock(text="partial")
            raise RuntimeError("CUDA out of memory")

        model = mock.Mock()
        model.transcribe.return_value = (segments(), None)
        with mock.patch.object(dataset_audio, "_WHISPER", model), \
             mock.patch.object(dataset_audio, "_WHISPER_DEVICE", "cuda"):
            with self.assertRaisesRegex(RuntimeError, "CUDA out of memory"):
                transcribe_clip(wav, "English")
        model.transcribe.assert_called_once()
        self.assertEqual(wav.with_suffix(".txt").read_text(), "original")
