from __future__ import annotations

import sys
import tempfile
import unittest
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
if str(REPO) not in sys.path:
    sys.path.insert(0, str(REPO))

from src.download_models import _candidate_filenames, find_in_extra_paths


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
