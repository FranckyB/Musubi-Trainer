from __future__ import annotations

import json
import sys
import tempfile
import threading
import unittest
import urllib.request
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
if str(REPO) not in sys.path:
    sys.path.insert(0, str(REPO))

from PIL import Image

from src.runtime_config import runtime_config_for_model
from src.web.datasets import (
    DatasetError,
    add_files,
    archive_datasets,
    create_dataset,
    dataset_detail,
    edit_captions,
    read_media,
    preview_mask,
    remove_image,
    replace_captions,
    restore_datasets,
    summarize,
    write_caption,
)
from src.web.server import App, TrainerServer


def _rgb(path: Path, size: tuple[int, int] = (8, 4)) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    Image.new("RGB", size, (20, 40, 80)).save(path)


class DatasetApiTests(unittest.TestCase):
    def setUp(self) -> None:
        self._tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self._tmp.cleanup)
        self.root = Path(self._tmp.name) / "Datasets"
        self.archives = Path(self._tmp.name) / "Archives" / "Datasets"
        self.root.mkdir()
        _rgb(self.root / "Ada" / "0001.png", (10, 20))
        _rgb(self.root / "Ada" / "0001-masklabel.png")
        (self.root / "Ada" / "0001.txt").write_text("soft light", encoding="utf-8")

    def test_sidecar_is_moved_into_the_mask_folder(self) -> None:
        summary = summarize(self.root / "Ada")
        self.assertEqual(summary["images"], 1)
        self.assertEqual(summary["masks"], 1)
        self.assertEqual(summary["preview_masks"], 1)
        self.assertFalse((self.root / "Ada" / "0001-masklabel.png").exists())
        self.assertTrue((self.root / "Ada" / "masks" / "0001.png").is_file())
        self.assertIsNotNone(preview_mask(self.root / "Ada", self.root / "Ada" / "0001.png"))

    def test_caption_round_trip_and_replace(self) -> None:
        write_caption(self.root, "Ada", "0001", "soft light, plain wall")
        self.assertEqual((self.root / "Ada" / "0001.txt").read_text(encoding="utf-8"), "soft light, plain wall")
        updated = replace_captions(self.root, "Ada", "plain wall", "studio")
        self.assertEqual(updated, 1)
        detail = dataset_detail(self.root, "Ada")
        self.assertEqual(detail["shots"][0]["caption"], "soft light, studio")
        self.assertEqual(detail["shots"][0]["w"], 10)
        self.assertEqual(detail["shots"][0]["h"], 20)

    def test_remove_drops_the_sidecar(self) -> None:
        remove_image(self.root, "Ada", "0001")
        self.assertFalse((self.root / "Ada" / "0001.png").exists())
        self.assertFalse((self.root / "Ada" / "0001-masklabel.png").exists())
        self.assertEqual(summarize(self.root / "Ada")["images"], 0)

    def test_archive_and_restore(self) -> None:
        create_dataset(self.root, "NewSet")
        archive_datasets(self.root, self.archives, ["Ada"])
        self.assertFalse((self.root / "Ada").exists())
        self.assertTrue((self.archives / "Ada" / "0001.png").is_file())
        restore_datasets(self.root, self.archives, ["Ada"])
        self.assertTrue((self.root / "Ada" / "0001.png").is_file())

    def test_text_edit_previews_before_it_writes(self) -> None:
        preview = edit_captions(self.root, "Ada", find="Soft", replacement="Hard", ignore_case=True, write=False)
        self.assertEqual(preview["changed"], 1)
        self.assertEqual((self.root / "Ada" / "0001.txt").read_text(encoding="utf-8"), "soft light")
        applied = edit_captions(self.root, "Ada", prefix="studio", trigger="soft light", write=True)
        self.assertEqual(applied["changed"], 1)
        self.assertEqual((self.root / "Ada" / "0001.txt").read_text(encoding="utf-8"), "soft light, studio")
        again = edit_captions(self.root, "Ada", prefix="studio", trigger="soft light", write=True)
        self.assertEqual(again["changed"], 0)

    def test_create_remembers_the_media_kind(self) -> None:
        created = create_dataset(self.root, "Voice", "audio")
        self.assertEqual(created["media"], "audio")
        self.assertEqual((self.root / "Voice" / "musubi.kind").read_text(encoding="utf-8").strip(), "audio")
        (self.root / "Voice" / "take.wav").write_bytes(b"RIFF")
        (self.root / "Voice" / "take.txt").write_text("hello", encoding="utf-8")
        edited = edit_captions(self.root, "Voice", find="hello", replacement="there", write=True)
        self.assertEqual(edited["changed"], 1)
        self.assertEqual((self.root / "Voice" / "take.txt").read_text(encoding="utf-8"), "there")
        heard = self.root / "Heard"
        heard.mkdir()
        (heard / "a.wav").write_bytes(b"RIFF")
        self.assertEqual(read_media(heard), "audio")
        reel = self.root / "Reel"
        reel.mkdir()
        (reel / "a.mp4").write_bytes(b"mp4")
        self.assertEqual(read_media(reel), "video")
        self.assertEqual(read_media(self.root / "Ada"), "image")

    def test_audio_card_points_at_the_first_clip(self) -> None:
        voice = self.root / "Voice"
        voice.mkdir()
        (voice / "b.wav").write_bytes(b"RIFF")
        (voice / "a.wav").write_bytes(b"RIFF")
        summary = summarize(voice)
        self.assertEqual(summary["media"], "audio")
        self.assertEqual(summary["preview"], "a")
        self.assertEqual(summary["thumb"], "")

    def test_add_files_keeps_only_the_dataset_type(self) -> None:
        create_dataset(self.root, "Voice", "audio")
        saved = add_files(self.root, "Voice", [("take.wav", b"RIFF"), ("photo.png", b"nope"), ("../escape.wav", b"no")])
        self.assertEqual(saved["saved"], ["take.wav"])
        self.assertIn("photo.png", saved["rejected"])
        self.assertTrue((self.root / "Voice" / "take.wav").is_file())
        self.assertFalse((self.root / "escape.wav").exists())

    def test_rejects_a_path_name(self) -> None:
        with self.assertRaises(DatasetError):
            dataset_detail(self.root, "../Ada")

    def test_ltx_uses_the_musubi_checkout(self) -> None:
        settings = {
            "trainers_root": "/tmp/trainers",
            "musubi_main_dir": "/tmp/trainers/musubi-main",
            "musubi_ltx_dir": "/tmp/trainers/musubi-ltx",
            "sd_scripts_dir": "/tmp/trainers/sd-scripts",
        }
        ltx = runtime_config_for_model(settings, "ltx-2.3")
        sdxl = runtime_config_for_model(settings, "sdxl")
        klein = runtime_config_for_model(settings, "klein-9b")
        self.assertIsNotNone(ltx)
        self.assertEqual(ltx.musubi_dir, Path("/tmp/trainers/musubi-main"))
        self.assertEqual(klein.musubi_dir, Path("/tmp/trainers/musubi-main"))
        self.assertEqual(sdxl.musubi_dir, Path("/tmp/trainers/sd-scripts"))

    def test_http_list_hides_captions(self) -> None:
        server = TrainerServer(("127.0.0.1", 0), App(self.root, self.archives))
        thread = threading.Thread(target=server.serve_forever, daemon=True)
        thread.start()
        self.addCleanup(server.shutdown)
        self.addCleanup(server.server_close)
        port = server.server_address[1]
        with urllib.request.urlopen(f"http://127.0.0.1:{port}/api/datasets") as response:
            payload = json.loads(response.read().decode("utf-8"))
        self.assertEqual(payload["datasets"][0]["name"], "Ada")
        self.assertNotIn("caption", payload["datasets"][0])
        self.assertEqual(payload["datasets"][0]["preview_masks"], 1)
        with urllib.request.urlopen(f"http://127.0.0.1:{port}/api/captioners") as response:
            captioners = json.loads(response.read().decode("utf-8"))["captioners"]
        self.assertTrue(any(item["id"] == "florence-promptgen" and item["available"] for item in captioners))
        self.assertTrue(any(item["id"] == "joycaption" and item["available"] for item in captioners))
        with urllib.request.urlopen(f"http://127.0.0.1:{port}/mask-toggle.png") as response:
            icon = response.read()
        self.assertEqual(response.headers.get("Content-Type"), "image/png")
        self.assertTrue(icon.startswith(b"\x89PNG"))
