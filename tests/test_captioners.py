from __future__ import annotations

import sys
import unittest
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
if str(REPO) not in sys.path:
    sys.path.insert(0, str(REPO))

from src.captioners import CAPTIONERS, caption_image
from src.captioners.joycaption import prompt_for
from src.captioners.qwen_profiles import (
    CAPTION_INSTRUCTION,
    CUSTOM_LABEL,
    PROFILE_LABELS,
    resolve_instruction,
)
from src.captioners.wd_tagger import CHARACTER, GENERAL_MIN, RATING, select_tags


class CaptionerTests(unittest.TestCase):
    def test_every_listed_model_has_a_runner(self) -> None:
        self.assertTrue(CAPTIONERS)
        self.assertTrue(all(item["available"] for item in CAPTIONERS))
        self.assertNotIn("soon", " ".join(str(item["label"]) for item in CAPTIONERS).lower())

    def test_dispatch_reaches_each_runner(self) -> None:
        calls: list[str] = []

        def record(name):
            def _run(*_args, **_kwargs):
                calls.append(name)
                return "ada"
            return _run

        modules = {
            "src.captioners.florence_promptgen": "florence-promptgen",
            "src.captioners.florence_large": "florence-large",
            "src.captioners.qwen3vl": "qwen3-vl-4b",
            "src.captioners.joycaption": "joycaption",
            "src.captioners.wd_tagger": "wd-eva02",
        }
        originals = {}
        for module_name in modules:
            module = __import__(module_name, fromlist=["caption_file"])
            originals[module_name] = module.caption_file
            module.caption_file = record(modules[module_name])
        try:
            for model_id in modules.values():
                self.assertEqual(caption_image(model_id, self._task(model_id), Path("0001.png"), "ada"), "ada")
            self.assertEqual(caption_image("qwen3-vl-8b", "Short", Path("0001.png")), "ada")
        finally:
            for module_name, original in originals.items():
                __import__(module_name, fromlist=["caption_file"]).caption_file = original
        self.assertEqual(calls, ["florence-promptgen", "florence-large", "qwen3-vl-4b", "joycaption", "wd-eva02", "qwen3-vl-4b"])

    def test_tag_thresholds(self) -> None:
        names = ["smile", "1girl", "sensitive"]
        categories = [0, CHARACTER, RATING]
        scores = [GENERAL_MIN, 0.5, 0.99]
        self.assertEqual(select_tags(names, categories, scores), ["smile"])

    def test_joycaption_prompt(self) -> None:
        self.assertIn("straightforward", prompt_for("Straightforward").lower())

    def test_qwen_profiles_use_fizgig_instructions(self) -> None:
        labels = [item["tasks"] for item in CAPTIONERS if item["id"] == "qwen3-vl-4b"][0]
        self.assertEqual(labels, list(PROFILE_LABELS))
        self.assertEqual(labels[0], "Training caption (person or character)")
        self.assertEqual(labels[-1], CUSTOM_LABEL)
        self.assertIn("Style — contents only (trigger word names the style)", labels)
        self.assertIn("single sentence", resolve_instruction(labels[0]))
        self.assertEqual(resolve_instruction(labels[0]), CAPTION_INSTRUCTION)
        concept = resolve_instruction("concept", concept="a backflip")
        self.assertIn("a backflip", concept)
        self.assertNotIn("{concept}", concept)
        edited = "Name only the hats."
        self.assertEqual(resolve_instruction(CUSTOM_LABEL, edited), edited)
        self.assertEqual(resolve_instruction("custom", ""), CAPTION_INSTRUCTION)
        self.assertIn("2-3 factual sentences", resolve_instruction("Detailed"))
        with self.assertRaises(ValueError):
            resolve_instruction("Not a profile")

    def test_qwen_caption_downscales_before_the_processor(self) -> None:
        import sys
        import tempfile
        from unittest import mock

        from PIL import Image

        from src.captioners import qwen3vl

        seen: dict[str, object] = {}

        class Ids:
            shape = (1, 4)

        class Inputs(dict):
            def to(self, device):
                return self

        class Processor:
            def __init__(self) -> None:
                self.image_processor = mock.Mock()
                self.image_processor.size = {"shortest_edge": 65536, "longest_edge": 16_777_216}

            def apply_chat_template(self, messages, **kwargs):
                image = messages[0]["content"][0]["image"]
                seen["size"] = image.size
                seen["text"] = messages[0]["content"][1]["text"]
                seen["longest"] = self.image_processor.size["longest_edge"]
                return Inputs(input_ids=Ids())

            def batch_decode(self, tokens, **kwargs):
                return ["This image shows a woman in a red coat."]

        processor = Processor()
        model = mock.MagicMock()
        model.device = "cpu"
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "big.png"
            Image.new("RGB", (2000, 2000), "white").save(path)
            with mock.patch.dict(sys.modules, {"torch": mock.MagicMock()}), mock.patch.object(
                qwen3vl, "_load", return_value=(model, processor)
            ) as load:
                text = qwen3vl.caption_file("qwen3-vl-4b", path, PROFILE_LABELS[0], "ada", 120)
                load.assert_called_once()
        self.assertEqual(seen["size"], (1024, 1024))
        self.assertEqual(seen["longest"], 1024 * 1024)
        self.assertEqual(seen["text"], CAPTION_INSTRUCTION)
        self.assertEqual(text, "ada, a woman in a red coat.")
        model.generate.assert_called_once()
        self.assertFalse(model.generate.call_args.kwargs["do_sample"])

    def test_unknown_qwen_profile_does_not_load_the_model(self) -> None:
        from unittest import mock

        from src.captioners import qwen3vl

        with mock.patch.object(qwen3vl, "_load", side_effect=AssertionError("loaded")):
            with self.assertRaises(ValueError):
                qwen3vl.caption_file("qwen3-vl-4b", Path("missing.png"), "Not a profile")

    def _task(self, model_id: str) -> str:
        for item in CAPTIONERS:
            if item["id"] == model_id:
                return item["tasks"][0]
        return "Caption"
