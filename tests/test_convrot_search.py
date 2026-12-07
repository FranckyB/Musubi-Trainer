from __future__ import annotations

import sys
import tempfile
import unittest
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
if str(REPO) not in sys.path:
    sys.path.insert(0, str(REPO))

from src.download_models import MODELS, _candidate_filenames, find_in_extra_paths, find_in_models_folder
from src.train_krea2 import _validate_krea2_text_encoder


class ConvRotSearchTests(unittest.TestCase):
    def test_every_model_file_also_searches_its_convrot_name(self) -> None:
        klein = _candidate_filenames({
            "filename": "flux-2-klein-9b.safetensors",
        })
        self.assertIn("flux-2-klein-9b_int8_convrot.safetensors", klein)
        self.assertIn("flux-2-klein-9b-int8-convrot.safetensors", klein)

        encoder = _candidate_filenames({
            "filename": "text_encoders/qwen3vl_4b_bf16.safetensors",
        })
        self.assertIn("text_encoders/qwen3vl_4b_int8_convrot.safetensors", encoder)

    def test_shard_files_do_not_grow_a_convrot_twin(self) -> None:
        names = _candidate_filenames({"filename": "model-00001-of-00004.safetensors"})
        self.assertEqual(names, ["model-00001-of-00004.safetensors"])

    def test_scan_finds_a_convrot_variation_and_prefers_the_official_file(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            variation = root / "diffusion" / "flux-2-klein-9b-kv_int8_convrot.safetensors"
            variation.parent.mkdir()
            variation.write_bytes(b"x")
            unrelated = root / "notes_int8_convrot.safetensors"
            unrelated.write_bytes(b"x")
            info_name = "klein-9b"
            found = find_in_extra_paths(info_name, "dit", [root])
            self.assertEqual(found, variation)

            official = root / "flux-2-klein-9b.safetensors"
            official.write_bytes(b"y")
            self.assertEqual(find_in_extra_paths(info_name, "dit", [root]), official)

            vae = find_in_extra_paths("klein-9b", "vae", [root])
            self.assertIsNone(vae)

    def test_krea2_text_encoder_scan_excludes_convrot_but_not_raw_dit(self) -> None:
        encoder_info = MODELS["krea2"]["text_encoder"]
        self.assertNotIn("text_encoders/qwen3vl_4b_int8_convrot.safetensors", _candidate_filenames(encoder_info))
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            models_encoder = root / "Models" / "qwen3-vl-4b"
            models_encoder.mkdir(parents=True)
            (models_encoder / "qwen3vl_4b_int8_convrot.safetensors").write_bytes(b"x")
            (models_encoder / "qwen3vl_4b_variant_int8_convrot.safetensors").write_bytes(b"x")
            self.assertIsNone(find_in_models_folder("krea2", "text_encoder", root))
            self.assertIsNone(find_in_extra_paths("krea2", "text_encoder", [root]))
            encoder = models_encoder / "qwen3vl_4b_bf16.safetensors"
            encoder.write_bytes(b"x")
            self.assertEqual(find_in_models_folder("krea2", "text_encoder", root), encoder)
            self.assertEqual(find_in_extra_paths("krea2", "text_encoder", [root]), encoder)
            dit = root / "krea2_raw_int8_convrot.safetensors"
            dit.write_bytes(b"x")
            self.assertEqual(find_in_extra_paths("krea2", "dit", [root]), dit)

    def test_krea2_named_convrot_text_encoder_has_actionable_error(self) -> None:
        with self.assertRaisesRegex(RuntimeError, "Qwen3-VL-4B bf16"):
            _validate_krea2_text_encoder(Path("qwen3vl_4b_INT8_CONVROT.safetensors"))
        _validate_krea2_text_encoder(Path("qwen3vl_4b_bf16.safetensors"))
