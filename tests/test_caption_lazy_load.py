"""Opening Captions must not download or init a caption model."""
from __future__ import annotations

import importlib
import json
import sys
import unittest
from pathlib import Path
from unittest import mock

REPO = Path(__file__).resolve().parents[1]
if str(REPO) not in sys.path:
    sys.path.insert(0, str(REPO))

from src.captioners import caption_image, list_captioners
from src.web import caption_prefs


class CaptionLazyLoadTests(unittest.TestCase):
    def test_default_model_does_not_imply_qwen(self) -> None:
        self.assertEqual(caption_prefs.default_model(), "")

    def test_read_choices_leaves_model_empty(self) -> None:
        choices = caption_prefs.read_choices({})
        self.assertEqual(choices["model"], "")
        self.assertEqual(choices["task"], "")

    def test_store_choices_keeps_explicit_empty_model(self) -> None:
        settings: dict[str, str] = {}
        stored = caption_prefs.store_choices(settings, {"model": "", "task": "", "max_tokens": 128})
        self.assertEqual(stored["model"], "")
        self.assertEqual(json.loads(settings[caption_prefs.CHOICES_KEY])["model"], "")

    def test_list_captioners_never_downloads_or_loads_qwen(self) -> None:
        calls: list[str] = []

        def boom(name: str):
            def _(*_a, **_k):
                calls.append(name)
                raise AssertionError(name)
            return _

        hub = mock.Mock()
        hub.snapshot_download = boom("snapshot_download")
        transformers = mock.Mock()
        transformers.AutoProcessor.from_pretrained = boom("AutoProcessor")
        transformers.Qwen3VLForConditionalGeneration.from_pretrained = boom("Qwen3VL")
        with mock.patch.dict(
            "sys.modules",
            {"huggingface_hub": hub, "transformers": transformers, "torch": mock.Mock()},
        ):
            with mock.patch("src.captioners.common.model_ref", side_effect=boom("model_ref")):
                rows = list_captioners()
        self.assertFalse(calls)
        self.assertTrue(any(row["id"] == "qwen3-vl-8b" for row in rows))
        qwen_rows = [row for row in rows if str(row["id"]).startswith("qwen3-vl")]
        self.assertTrue(qwen_rows)
        for row in qwen_rows:
            detail = str(row.get("detail", "")).lower()
            self.assertTrue("text encoder" in detail or "downloads the first time you caption" in detail)
            labels = [item["label"] for item in row["profiles"]]
            self.assertEqual(labels[0], "Training caption (person or character)")
            self.assertEqual(labels[-1], "Style — contents only (trigger word names the style)")
            self.assertNotIn("Custom…", labels)
            self.assertIn("single sentence", row["profiles"][0]["instruction"])

    def test_qwen_files_import_does_not_load_torch_at_module_level(self) -> None:
        sys.modules.pop("src.captioners.qwen_files", None)
        module = importlib.import_module("src.captioners.qwen_files")
        preamble = Path(module.__file__).read_text(encoding="utf-8").split("def load_state_dict", 1)[0]
        self.assertNotRegex(preamble, r"(?m)^import torch$")
        with mock.patch.object(module, "_configured_encoder", return_value=None), mock.patch.object(
            module, "_search_roots", return_value=[]
        ):
            self.assertIsNone(module.find_text_encoder("qwen3-vl-8b"))

    def test_saved_qwen_short_and_detailed_map_onto_profiles(self) -> None:
        detailed = caption_prefs.normalize_choices({"model": "qwen3-vl-4b", "task": "Detailed"})
        short = caption_prefs.normalize_choices({"model": "qwen3-vl-4b", "task": "Short"})
        self.assertEqual(detailed["task"], "Detailed description (person or character)")
        self.assertEqual(short["task"], "Short caption (person or character)")
        empty = caption_prefs.read_choices({})
        self.assertEqual(empty["model"], "")
        self.assertEqual(empty["task"], "")

    def test_converted_encoder_is_its_own_choice_beside_bf16(self) -> None:
        import tempfile

        from src.captioners import qwen_files

        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            encoders = root / "text_encoders" / "Krea2"
            encoders.mkdir(parents=True)
            bf16 = encoders / "qwen3vl_4b_bf16.safetensors"
            converted = encoders / "qwen3vl_4b_int8_convrot.safetensors"
            bf16.write_bytes(b"")
            converted.write_bytes(b"")
            with mock.patch.object(qwen_files, "_search_roots", return_value=[root]), mock.patch.object(
                qwen_files, "_configured_encoder", return_value=None
            ):
                self.assertEqual(qwen_files.find_text_encoder("qwen3-vl-4b"), bf16)
                self.assertEqual(qwen_files.find_text_encoder("qwen3-vl-4b-convrot"), converted)
                only = root / "text_encoders" / "qwen3vl_8b_int8_convrot.safetensors"
                only.write_bytes(b"")
                self.assertEqual(qwen_files.find_text_encoder("qwen3-vl-8b"), only)
                self.assertEqual(qwen_files.find_text_encoder("qwen3-vl-8b-convrot"), only)

    def test_qwen_profile_module_does_not_import_torch(self) -> None:
        import src.captioners.qwen_profiles as profiles

        source = Path(profiles.__file__).read_text(encoding="utf-8")
        self.assertNotIn("import torch", source)

    def test_caption_image_rejects_empty_model(self) -> None:
        with self.assertRaises(ValueError):
            caption_image("", "Caption", Path("0001.png"))


if __name__ == "__main__":
    unittest.main()
