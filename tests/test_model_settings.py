from __future__ import annotations

import json
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

REPO = Path(__file__).resolve().parents[1]
if str(REPO) not in sys.path:
    sys.path.insert(0, str(REPO))

from src.web.model_settings import browse_directory, catalog, path_exists, validate_model_paths, write_model_settings
from src.app_settings import load_settings
from src.download_models import MODELS, download_component, find_in_extra_paths, find_in_hf_cache, find_in_models_folder
from src.runtime_config import runtime_config_for_model
from src.app import _missing_model_components_for_launch


class ModelSettingsTests(unittest.TestCase):
    def setUp(self) -> None:
        self._tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self._tmp.cleanup)
        self.file = Path(self._tmp.name) / "settings.json"
        self.file.write_text(json.dumps({
            "hf_token": "keep-me",
            "model_paths": "{}",
            "extra_search_paths": "[]",
            "klein_model_version": "klein-9b",
            "train_enable_logging": "1",
            "train_auto_start_tensorboard": "1",
            "default_caption_keyword": "legacy keyword",
            "train_log_tracker_name": "legacy tracker",
            "train_stream_to_logger": "0",
        }), encoding="utf-8")
        self._patch = patch("src.app_settings.SETTINGS_FILE", self.file)
        self._patch.start()
        self.addCleanup(self._patch.stop)

    def test_catalog_names_each_file(self) -> None:
        rows = catalog()["sdxl"]
        self.assertEqual(rows[0]["key"], "dit")
        self.assertIn("SDXL", rows[0]["label"])
        klein = {row["key"] for row in catalog()["klein-9b"]}
        self.assertEqual(klein, {"dit", "vae", "text_encoder"})

    def test_component_labels_are_compact_and_identify_each_weight(self) -> None:
        models = catalog()
        wan = {row["key"]: row["label"] for row in models["wan2.1-i2v-720p-14b"]}
        self.assertEqual(wan, {
            "dit": "Model - Wan 2.1 I2V 720p",
            "vae": "VAE - Wan VAE",
            "text_encoder": "Text Encoder - UMT5-XXL",
            "clip": "CLIP - ViT-H",
        })
        zimage = {row["key"]: row["label"] for row in models["zimage-de-turbo"]}
        self.assertEqual(zimage["text_encoder"], "Text Encoder - Qwen3 4B")
        minimax = {row["key"]: row["label"] for row in models["minimax-h3"]}
        self.assertEqual(minimax["video_vae"], "Video VAE - MiniMax-H3")
        self.assertEqual(minimax["audio_vae"], "Audio VAE - MiniMax-H3")
        self.assertEqual(minimax["text_encoder"], "Text Encoder - Qwen3-VL 32B MiniMax-H3")
        self.assertIn("Model low noise - Wan 2.2 T2V", [row["label"] for row in models["wan2.2-t2v-14b"]])
        self.assertIn("Model turbo - Krea 2 Turbo", [row["label"] for row in models["krea2"]])
        for rows in models.values():
            for row in rows:
                self.assertNotIn("(", row["label"])
                self.assertNotIn(")", row["label"])
                if row["key"] == "text_encoder":
                    self.assertNotIn("Text Encoder - ", row["label"].removeprefix("Text Encoder - "))

    def test_zimage_components_round_trip_into_training_config(self) -> None:
        rows = catalog()["zimage-de-turbo"]
        self.assertEqual([row["key"] for row in rows], ["dit", "vae", "text_encoder"])
        paths = {}
        for component in ("dit", "vae", "text_encoder"):
            target = Path(self._tmp.name) / f"{component}.safetensors"
            target.touch()
            paths[component] = str(target)
        incomplete = {"model_paths": json.dumps({"zimage-de-turbo": {"dit": paths["dit"]}})}
        self.assertEqual(_missing_model_components_for_launch(incomplete, "zimage-de-turbo"), ["VAE", "Text Encoder"])
        saved = write_model_settings("", "Models Folder", {"zimage-de-turbo": paths})
        self.assertEqual(saved["paths"]["zimage-de-turbo"], paths)
        self.assertTrue(all(saved["found"]["zimage-de-turbo"].values()))
        runtime = runtime_config_for_model(load_settings(), "zimage-de-turbo")
        self.assertEqual(_missing_model_components_for_launch(load_settings(), "zimage-de-turbo"), [])
        self.assertIsNotNone(runtime)
        self.assertEqual(runtime.dit, Path(paths["dit"]))
        self.assertEqual(runtime.vae, Path(paths["vae"]))
        self.assertEqual(runtime.text_encoder, Path(paths["text_encoder"]))

    def test_zimage_downloads_and_discovers_registered_components(self) -> None:
        from types import ModuleType

        root = Path(self._tmp.name)
        hub = ModuleType("huggingface_hub")
        downloads = []

        def fake_download(**kwargs):
            downloads.append((kwargs["repo_id"], kwargs["filename"]))
            target = Path(kwargs["local_dir"]) / kwargs["filename"]
            target.parent.mkdir(parents=True, exist_ok=True)
            target.touch()
            return str(target)

        hub.hf_hub_download = fake_download
        with patch.dict(sys.modules, {"huggingface_hub": hub}):
            for component, info in MODELS["zimage-de-turbo"].items():
                result = download_component("zimage-de-turbo", component, ws_root=root)
                self.assertEqual(result, find_in_models_folder("zimage-de-turbo", component, root))
                self.assertIn((info["repo_id"], info["filename"]), downloads)

    def test_zimage_vae_does_not_match_unrelated_ae_by_basename(self) -> None:
        root = Path(self._tmp.name)
        (root / "ae.safetensors").touch()
        self.assertIsNone(find_in_extra_paths("zimage-de-turbo", "vae", [root]))
        with patch("src.download_models._hf_try_load", return_value=None):
            self.assertIsNone(find_in_hf_cache("zimage-de-turbo", "vae"))
        with patch("src.download_models._hf_try_load", return_value=root / "ae.safetensors"):
            self.assertEqual(find_in_hf_cache("zimage-de-turbo", "vae"), root / "ae.safetensors")

    def test_save_keeps_other_settings_and_records_the_path(self) -> None:
        saved = write_model_settings("/data/ComfyUI/models", "Models Folder", {
            "sdxl": {"dit": "/models/sd_xl.safetensors"},
            "not-a-model": {"dit": "/nope"},
            "klein-9b": {"dit": "/models/klein.safetensors", "nope": "/x"},
        })
        self.assertEqual(saved["paths"]["sdxl"]["dit"], "/models/sd_xl.safetensors")
        self.assertNotIn("not-a-model", saved["paths"])
        self.assertEqual(set(saved["paths"]["klein-9b"]), {"dit"})
        self.assertEqual(saved["comfy_path"], "/data/ComfyUI/models")
        disk = json.loads(self.file.read_text(encoding="utf-8"))
        self.assertEqual(disk["hf_token"], "keep-me")
        self.assertEqual(disk["klein_dit"], "/models/klein.safetensors")
        self.assertEqual(json.loads(disk["extra_search_paths"]), ["/data/ComfyUI/models"])

    def test_general_settings_round_trip(self) -> None:
        saved = write_model_settings("", "Models Folder", {}, {
            "trainers_root": "/trainers",
            "musubi_main_dir": "/trainers/musubi-main",
            "sd_scripts_dir": "/trainers/sd-scripts",
            "hf_token": "new-token",
            "save_every": "100",
            "preferred": {"SDXL": "SDXL"},
        })
        general = saved["general"]
        self.assertEqual(general["trainers_root"], "/trainers")
        self.assertEqual(general["musubi_main_dir"], "/trainers/musubi-main")
        self.assertEqual(general["sd_scripts_dir"], "/trainers/sd-scripts")
        self.assertEqual(general["hf_token"], "new-token")
        self.assertEqual(general["save_every"], "100")
        self.assertNotIn("tensorboard", general)
        self.assertNotIn("caption_keyword", general)
        self.assertNotIn("tracker", general)
        self.assertNotIn("stream_log", general)
        self.assertNotIn("tensorboard_background", general)
        self.assertEqual(general["preferred"]["SDXL"], "SDXL")
        disk = json.loads(self.file.read_text(encoding="utf-8"))
        self.assertEqual(disk["hf_token"], "new-token")
        self.assertEqual(disk["train_enable_logging"], "1")
        self.assertEqual(disk["train_auto_start_tensorboard"], "1")
        self.assertEqual(disk["default_caption_keyword"], "legacy keyword")
        self.assertEqual(disk["train_log_tracker_name"], "legacy tracker")
        self.assertEqual(disk["train_stream_to_logger"], "0")
        self.assertNotEqual(disk["hf_token"], "keep-me")

    def test_path_exists_only_for_a_real_file(self) -> None:
        target = Path(self._tmp.name) / "weights.safetensors"
        target.write_bytes(b"x")
        self.assertTrue(path_exists(str(target)))
        self.assertFalse(path_exists(str(target) + ".missing"))

    def test_validate_accepts_custom_filenames_without_saving_or_matching(self) -> None:
        before = self.file.read_bytes()
        paths = {}
        for component in ("dit", "video_vae", "audio_vae", "text_encoder"):
            target = Path(self._tmp.name) / f"my renamed {component}.safetensors"
            target.touch()
            paths[component] = str(target)
        with patch("src.web.model_settings.find_component") as auto_match:
            result = validate_model_paths({"minimax-h3": paths})
            self.assertTrue(all(result["found"]["minimax-h3"].values()))
            self.assertEqual(len(result["found"]["minimax-h3"]), 4)
            auto_match.assert_not_called()
        paths["dit"] = str(Path(self._tmp.name) / "missing.safetensors")
        self.assertFalse(validate_model_paths({"minimax-h3": paths})["found"]["minimax-h3"]["dit"])
        self.assertEqual(self.file.read_bytes(), before)

    def test_http_validate_does_not_save_settings(self) -> None:
        import threading
        import urllib.request

        from src.web.server import App, TrainerServer

        root = Path(self._tmp.name)
        target = root / "user selected model.safetensors"
        target.touch()
        before = self.file.read_bytes()
        server = TrainerServer(("127.0.0.1", 0), App(root / "Datasets", root / "Archives"))
        thread = threading.Thread(target=server.serve_forever, daemon=True)
        thread.start()
        self.addCleanup(server.server_close)
        self.addCleanup(server.shutdown)
        request = urllib.request.Request(
            f"http://127.0.0.1:{server.server_address[1]}/api/model-settings/validate",
            data=json.dumps({"paths": {"sdxl": {"dit": str(target)}}}).encode(),
            headers={"Content-Type": "application/json"},
            method="POST",
        )
        with urllib.request.urlopen(request) as response:
            result = json.loads(response.read())
        self.assertTrue(result["found"]["sdxl"]["dit"])
        from urllib.parse import urlencode

        query = urlencode({"path": str(root / "missing" / "model.safetensors"), "only": "safetensors"})
        with urllib.request.urlopen(f"http://127.0.0.1:{server.server_address[1]}/api/browse?{query}") as response:
            listing = json.loads(response.read())
        self.assertEqual(listing["path"], str(root.resolve()))
        self.assertIn(target.name, listing["files"])
        self.assertTrue(listing["notice"])
        self.assertEqual(self.file.read_bytes(), before)

    def test_browse_lists_a_folder(self) -> None:
        folder = Path(self._tmp.name) / "weights"
        folder.mkdir()
        (folder / "model.safetensors").write_bytes(b"x")
        (folder / "notes.txt").write_text("skip", encoding="utf-8")
        (folder / "preview.webp").write_bytes(b"x")
        (folder / "more").mkdir()
        listed = browse_directory(str(folder / "model.safetensors"), "safetensors")
        self.assertEqual(listed["path"], str(folder.resolve()))
        self.assertEqual(listed["dirs"], ["more"])
        self.assertEqual(listed["files"], ["model.safetensors"])
        self.assertEqual(listed["notice"], "")
        for missing in (folder / "missing.safetensors", folder / "missing" / "nested" / "model.safetensors"):
            with self.subTest(path=missing):
                recovered = browse_directory(str(missing), "safetensors")
                self.assertEqual(recovered["path"], str(folder.resolve()))
                self.assertIn("original path was not found", recovered["notice"])
                self.assertEqual(recovered["files"], ["model.safetensors"])
        quoted = browse_directory(f'"{folder / "missing.safetensors"}"', "safetensors")
        self.assertEqual(quoted["path"], str(folder.resolve()))

    def test_browse_relative_missing_path_uses_workspace(self) -> None:
        root = Path(self._tmp.name)
        with patch("src.web.model_settings.workspace_root", return_value=root):
            recovered = browse_directory("missing/model.safetensors")
        self.assertEqual(recovered["path"], str(root.resolve()))
        self.assertTrue(recovered["notice"])
