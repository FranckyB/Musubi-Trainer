"""Opening Captions must not download or init a caption model."""
from __future__ import annotations

import importlib
import json
import sys
import unittest
import threading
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
            with mock.patch("src.captioners.common.model_ref", side_effect=boom("model_ref")), \
                 mock.patch("src.captioners.encoder_choices.configured_encoders", return_value=[]):
                rows = list_captioners()
        self.assertFalse(calls)
        ids = [row["id"] for row in rows]
        self.assertIn("florence-promptgen", ids)
        self.assertIn("joycaption", ids)
        self.assertNotIn("florence-large", ids)
        self.assertNotIn("wd-eva02", ids)
        self.assertNotIn("qwen3-vl-8b", ids)
        self.assertNotIn("qwen3-vl-4b", ids)
        for row in rows:
            self.assertNotIn("converted", str(row["label"]).lower())

    def test_qwen_files_import_does_not_load_torch_at_module_level(self) -> None:
        sys.modules.pop("src.captioners.qwen_files", None)
        module = importlib.import_module("src.captioners.qwen_files")
        preamble = Path(module.__file__).read_text(encoding="utf-8").split("def load_state_dict", 1)[0]
        self.assertNotRegex(preamble, r"(?m)^import torch$")
        with mock.patch("src.captioners.encoder_choices.configured_encoders", return_value=[]):
            self.assertIsNone(module.find_text_encoder("qwen3-vl-8b"))

    def test_saved_qwen_short_and_detailed_map_onto_profiles(self) -> None:
        detailed = caption_prefs.normalize_choices({"model": "qwen3-vl-4b", "task": "Detailed"})
        short = caption_prefs.normalize_choices({"model": "qwen3-vl-4b", "task": "Short"})
        self.assertEqual(detailed["task"], "Detailed description (person or character)")
        self.assertEqual(short["task"], "Short caption (person or character)")
        empty = caption_prefs.read_choices({})
        self.assertEqual(empty["model"], "")
        self.assertEqual(empty["task"], "")

    def test_configured_encoder_is_one_choice_and_unconfigured_sizes_stay_hidden(self) -> None:
        import tempfile

        from src.captioners.encoder_choices import identify

        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            encoders = root / "text_encoders"
            encoders.mkdir()
            bf16 = encoders / "qwen3vl_4b_bf16.safetensors"
            converted = encoders / "qwen3vl_4b_int8_convrot.safetensors"
            eight = encoders / "qwen3vl_8b_bf16.safetensors"
            moss = encoders / "qwen3.5_9b_bf16.safetensors"
            for path in (bf16, converted, eight, moss):
                path.write_bytes(b"")
            self.assertEqual(identify(converted), ("qwen3-vl-4b", "Qwen3-VL 4B"))
            self.assertNotIn("converted", identify(converted)[1].lower())
            settings = {
                "model_paths": json.dumps({
                    "krea2": {"text_encoder": str(converted)},
                    "moss-image": {"text_encoder": str(moss)},
                })
            }
            with mock.patch("src.captioners.encoder_choices.app_settings.load_settings", return_value=settings):
                rows = list_captioners()
            ids = [row["id"] for row in rows]
            labels = [str(row["label"]) for row in rows]
            self.assertIn("qwen3-vl-4b", ids)
            self.assertIn("qwen3.5-9b", ids)
            self.assertNotIn("qwen3-vl-8b", ids)
            self.assertEqual(labels.count("Qwen3-VL 4B"), 1)
            self.assertIn("Qwen3.5 9B", labels)
            self.assertTrue(all("converted" not in label.lower() for label in labels))
            qwen = next(row for row in rows if row["id"] == "qwen3-vl-4b")
            profiles = [item["label"] for item in qwen["profiles"]]
            self.assertEqual(profiles[0], "Training caption (person or character)")
            self.assertNotIn("Custom…", profiles)
            from src.captioners import qwen_files
            with mock.patch("src.captioners.encoder_choices.app_settings.load_settings", return_value=settings):
                self.assertEqual(qwen_files.find_text_encoder("qwen3-vl-4b"), converted)
                self.assertEqual(qwen_files.find_text_encoder("qwen3-vl-4b-convrot"), converted)
                self.assertIsNone(qwen_files.find_text_encoder("qwen3-vl-8b"))
                self.assertEqual(qwen_files.find_text_encoder("qwen3.5-9b"), moss)

    def test_qwen_profile_module_does_not_import_torch(self) -> None:
        import src.captioners.qwen_profiles as profiles

        source = Path(profiles.__file__).read_text(encoding="utf-8")
        self.assertNotIn("import torch", source)

    def test_caption_image_rejects_empty_model(self) -> None:
        with self.assertRaises(ValueError):
            caption_image("", "Caption", Path("0001.png"))

    def test_saved_convrot_choice_uses_the_base_model(self) -> None:
        stored = caption_prefs.normalize_choices({"model": "qwen3-vl-4b-convrot", "task": "Short"})
        self.assertEqual(stored["model"], "qwen3-vl-4b")
        self.assertEqual(stored["task"], "Short caption (person or character)")

    def test_release_loaded_clears_the_slot_before_emptying_the_cache(self) -> None:
        from src.captioners.common import release_loaded

        slot = {"model": mock.Mock(), "processor": mock.Mock(), "ref": "old"}
        order: list[tuple[str, bool]] = []
        slot["model"].to.side_effect = lambda *_a, **_k: order.append(("cpu", slot["model"] is None))

        def cache() -> None:
            order.append(("cache", slot["model"] is None))

        with mock.patch("src.captioners.common.empty_cuda_cache", side_effect=cache):
            release_loaded(slot, "model", "processor")
        self.assertIsNone(slot["model"])
        self.assertIsNone(slot["processor"])
        self.assertEqual(order, [("cpu", True), ("cache", True)])

    def test_switching_models_unloads_before_the_next_load(self) -> None:
        from src.captioners import _resident

        order: list[str] = []
        _resident["id"] = "qwen3-vl-4b"

        def unload() -> None:
            order.append("unload")

        def load(*_args, **_kwargs) -> str:
            order.append("load")
            return "ada"

        with mock.patch("src.captioners.qwen3vl.unload_model", side_effect=unload), \
             mock.patch("src.captioners.qwen35.unload_model"), \
             mock.patch("src.captioners.florence_promptgen.unload_model"), \
             mock.patch("src.captioners.florence_large.unload_model"), \
             mock.patch("src.captioners.joycaption.unload_model"), \
             mock.patch("src.captioners.wd_tagger.unload_model"), \
             mock.patch("src.captioners.qwen3vl.caption_file", side_effect=load):
            self.assertEqual(caption_image("qwen3-vl-8b", "Short", Path("0001.png")), "ada")
        self.assertEqual(order, ["unload", "load"])
        _resident["id"] = ""

    def test_the_same_model_stays_loaded(self) -> None:
        from src.captioners import _resident

        _resident["id"] = "joycaption"
        unloaded: list[str] = []
        with mock.patch("src.captioners.joycaption.unload_model", side_effect=lambda: unloaded.append("unload")), \
             mock.patch("src.captioners.joycaption.caption_file", return_value="ada"):
            self.assertEqual(caption_image("joycaption", "Descriptive", Path("0001.png")), "ada")
        self.assertEqual(unloaded, [])
        _resident["id"] = ""

    def test_training_guard_unloads_every_captioner_and_blocks_new_caption_calls(self) -> None:
        from contextlib import ExitStack
        from src.captioners import _resident, training_captioner_guard

        modules = ("florence_promptgen", "florence_large", "joycaption", "qwen35", "qwen3vl", "wd_tagger")
        with ExitStack() as stack:
            unloads = [stack.enter_context(mock.patch(f"src.captioners.{name}.unload_model")) for name in modules]
            _resident["id"] = "qwen3-vl-4b"
            with training_captioner_guard():
                self.assertEqual(_resident["id"], "")
                for unload in unloads:
                    unload.assert_called_once()
                with self.assertRaisesRegex(RuntimeError, "while training"):
                    caption_image("qwen3-vl-4b", "Short", Path("image.png"))
            with mock.patch("src.captioners._caption_image", return_value="caption"):
                self.assertEqual(caption_image("joycaption", "Descriptive", Path("image.png")), "caption")

    def test_training_waits_for_active_caption_before_unloading(self) -> None:
        from src.captioners import training_captioner_guard
        caption_started = threading.Event()
        caption_finish = threading.Event()
        training_entered = threading.Event()
        training_started = threading.Event()
        order = []

        def caption(*_args):
            caption_started.set()
            self.assertTrue(caption_finish.wait(3))
            order.append("caption finished")
            return "caption"

        def train():
            training_started.set()
            with training_captioner_guard():
                order.append("training")
                training_entered.set()

        with mock.patch("src.captioners._caption_image", side_effect=caption), \
             mock.patch("src.captioners.unload_captioner", side_effect=lambda: order.append("unload")):
            caption_thread = threading.Thread(target=lambda: caption_image("test", "", Path("image.png")))
            train_thread = threading.Thread(target=train)
            caption_thread.start()
            self.assertTrue(caption_started.wait(3))
            train_thread.start()
            self.assertTrue(training_started.wait(3))
            self.assertFalse(training_entered.wait(0.05))
            caption_finish.set()
            caption_thread.join(3); train_thread.join(3)
            self.assertFalse(caption_thread.is_alive())
            self.assertFalse(train_thread.is_alive())
        self.assertEqual(order, ["caption finished", "unload", "training"])

    def test_training_failure_releases_captioning_guard(self) -> None:
        from src.captioners import training_captioner_guard
        with mock.patch("src.captioners.unload_captioner"):
            with self.assertRaisesRegex(RuntimeError, "trainer failed"):
                with training_captioner_guard():
                    raise RuntimeError("trainer failed")
        with mock.patch("src.captioners._caption_image", return_value="caption"):
            self.assertEqual(caption_image("test", "", Path("image.png")), "caption")

    def test_qwen_load_drops_the_previous_checkpoint_before_allocating(self) -> None:
        from src.captioners import qwen3vl

        order: list[str] = []
        qwen3vl._loaded.update(id="qwen3-vl-4b", ref="/old", model=mock.Mock(), processor=mock.Mock())

        def unload() -> None:
            order.append("unload")
            qwen3vl._loaded.update(id="", ref="", model=None, processor=None)

        def alloc(model_id: str, path: Path) -> mock.Mock:
            del model_id, path
            order.append("alloc")
            self.assertIsNone(qwen3vl._loaded["model"])
            created = mock.Mock()
            created.device = "cpu"
            created.hf_device_map = None
            return created

        transformers = mock.Mock()
        try:
            with mock.patch.object(qwen3vl, "unload_model", side_effect=unload), \
                 mock.patch.object(qwen3vl, "find_text_encoder", return_value=Path("/new.safetensors")), \
                 mock.patch.object(qwen3vl, "_load_local", side_effect=alloc), \
                 mock.patch.object(qwen3vl, "_processor_source", return_value="repo"), \
                 mock.patch.dict(sys.modules, {"transformers": transformers}):
                qwen3vl._load("qwen3-vl-8b")
        finally:
            qwen3vl._loaded.update(id="", ref="", model=None, processor=None)
        self.assertEqual(order, ["unload", "alloc"])


if __name__ == "__main__":
    unittest.main()
