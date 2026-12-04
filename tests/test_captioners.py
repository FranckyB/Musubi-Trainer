from __future__ import annotations

import sys
import unittest
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
if str(REPO) not in sys.path:
    sys.path.insert(0, str(REPO))

from src.captioners import CAPTIONERS, caption_image
from src.captioners.joycaption import prompt_for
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

    def _task(self, model_id: str) -> str:
        for item in CAPTIONERS:
            if item["id"] == model_id:
                return item["tasks"][0]
        return "Caption"
