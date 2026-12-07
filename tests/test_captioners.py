from __future__ import annotations

import sys
import tempfile
import unittest
from pathlib import Path
from unittest import mock

REPO = Path(__file__).resolve().parents[1]
if str(REPO) not in sys.path:
    sys.path.insert(0, str(REPO))

from src.captioners import CAPTIONERS, caption_image
from src.captioners.joycaption import prompt_for
from src.captioners.qwen_profiles import CAPTION_INSTRUCTION, PROFILE_LABELS, resolve_instruction
from src.captioners.wd_tagger import CHARACTER, GENERAL_MIN, RATING, select_tags


class CaptionerTests(unittest.TestCase):
    def test_florence_large_loads_native_converted_checkpoint_and_caches(self) -> None:
        from src.captioners import florence_large

        model = mock.MagicMock()
        model.to.return_value = model
        model.eval.return_value = model
        processor = mock.MagicMock()
        with mock.patch.dict(florence_large._loaded, {"ref": "", "model": None, "processor": None,
                                                     "device": "", "dtype": None}), \
             mock.patch.object(florence_large, "torch_device", return_value=("cpu", "float32")), \
             mock.patch("transformers.Florence2ForConditionalGeneration.from_pretrained", return_value=model) as load, \
             mock.patch("transformers.AutoProcessor.from_pretrained", return_value=processor) as load_processor:
            result = florence_large._load("converted")
            self.assertEqual(result, (model, processor, "cpu", "float32"))
            self.assertEqual(florence_large._load("converted"), result)
            load.assert_called_once_with("converted", dtype="float32")
            load_processor.assert_called_once_with("converted")
        self.assertEqual(florence_large.MODEL_ID, "florence-community/Florence-2-large")
        self.assertEqual(florence_large.FOLDER_NAME, "Florence-2-large-native")

    def test_florence_large_captions_use_native_processor_for_each_task(self) -> None:
        from PIL import Image
        from src.captioners import florence_large

        class Inputs(dict):
            def to(self, device):
                self.device = device
                return self

        pixels = mock.Mock()
        pixels.to.return_value = pixels
        processor = mock.Mock()
        processor.return_value = Inputs(input_ids="ids", pixel_values=pixels)
        processor.batch_decode.return_value = ["decoded"]
        processor.post_process_generation.side_effect = lambda text, task, image_size: {task: "a picture"}
        model = mock.Mock()
        model.generate.return_value = "output"
        with tempfile.TemporaryDirectory() as folder:
            image = Path(folder) / "image.png"
            Image.new("RGB", (4, 3)).save(image)
            with mock.patch.object(florence_large, "model_ref", return_value="native") as ref, \
                 mock.patch.object(florence_large, "_load", return_value=(model, processor, "cpu", "dtype")):
                for task, prompt in florence_large.TASKS.items():
                    self.assertEqual(florence_large.caption_file(image, task, "subject", 120), "subject, a picture")
                    processor.assert_called_with(text=prompt, images=mock.ANY, return_tensors="pt")
                    processor.post_process_generation.assert_called_with("decoded", task=prompt, image_size=(4, 3))
                ref.assert_called_with(florence_large.MODEL_ID, florence_large.FOLDER_NAME)
                self.assertEqual(model.generate.call_count, len(florence_large.TASKS))
                model.generate.assert_called_with(
                    input_ids="ids", pixel_values=pixels, max_new_tokens=120,
                    do_sample=False, num_beams=3, use_cache=False,
                )
                pixels.to.assert_called_with("dtype")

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
            "src.captioners.qwen3vl": "qwen3-vl-4b",
            "src.captioners.qwen35": "qwen3.5-9b",
            "src.captioners.joycaption": "joycaption",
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
            from src.captioners import _resident
            _resident["id"] = ""
        self.assertEqual(calls, ["florence-promptgen", "qwen3-vl-4b", "qwen3.5-9b", "joycaption", "qwen3-vl-4b"])

    def test_tag_thresholds(self) -> None:
        names = ["smile", "1girl", "sensitive"]
        categories = [0, CHARACTER, RATING]
        scores = [GENERAL_MIN, 0.5, 0.99]
        self.assertEqual(select_tags(names, categories, scores), ["smile"])

    def test_joycaption_prompt(self) -> None:
        self.assertIn("straightforward", prompt_for("Straightforward").lower())

    def test_qwen_profiles_use_fizgig_instructions(self) -> None:
        labels = list(PROFILE_LABELS)
        self.assertNotIn("florence-large", [item["id"] for item in CAPTIONERS])
        self.assertNotIn("wd-eva02", [item["id"] for item in CAPTIONERS])
        self.assertEqual(labels[0], "Training caption (person or character)")
        self.assertEqual(labels[-1], "Style — contents only (trigger word names the style)")
        self.assertNotIn("Custom…", labels)
        self.assertIn("single sentence", resolve_instruction(labels[0]))
        self.assertEqual(resolve_instruction(labels[0]), CAPTION_INSTRUCTION)
        concept = resolve_instruction("concept", concept="a backflip")
        self.assertIn("a backflip", concept)
        self.assertNotIn("{concept}", concept)
        self.assertIn("2-3 factual sentences", resolve_instruction("Detailed"))
        with self.assertRaises(ValueError):
            resolve_instruction("Custom…")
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
        if model_id.startswith("qwen"):
            return PROFILE_LABELS[0]
        return "Caption"
