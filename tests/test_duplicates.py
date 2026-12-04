from __future__ import annotations

import tempfile
import unittest
from pathlib import Path

from PIL import Image

from src.dataset_masks import training_images
from src.web.duplicates import find_duplicates, move_duplicates


def _bars(path: Path, size: tuple[int, int]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    image = Image.new("RGB", size, (12, 12, 16))
    pixels = image.load()
    width, height = size
    for y in range(height):
        for x in range(width):
            if (x * 4 // width) % 2 == 0:
                pixels[x, y] = (230, 230, 220)
    image.save(path)


class DuplicateTests(unittest.TestCase):
    def setUp(self) -> None:
        self._tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self._tmp.cleanup)
        self.root = Path(self._tmp.name)
        self.dataset = self.root / "Ada"
        _bars(self.dataset / "0001.png", (48, 32))
        with Image.open(self.dataset / "0001.png") as image:
            image.resize((24, 16), Image.Resampling.BILINEAR).save(self.dataset / "0002.png")
        other = Image.new("RGB", (48, 32), (180, 30, 30))
        other.paste(Image.new("RGB", (16, 32), (20, 20, 20)), (0, 0))
        other.save(self.dataset / "0003.png")
        (self.dataset / "0002.txt").write_text("copy", encoding="utf-8")
        (self.dataset / "masks").mkdir()
        Image.new("L", (24, 16), 255).save(self.dataset / "masks" / "0002.png")

    def test_near_copies_keep_the_larger_picture(self) -> None:
        found = find_duplicates(self.root, "Ada")
        self.assertEqual(found["scanned"], 3)
        self.assertEqual(len(found["groups"]), 1)
        self.assertEqual(found["groups"][0]["keep"]["file"], "0001.png")
        self.assertEqual([item["file"] for item in found["groups"][0]["copies"]], ["0002.png"])

    def test_move_puts_the_copy_where_training_cannot_see_it(self) -> None:
        result = move_duplicates(self.root, "Ada", ["0002.png"])
        self.assertEqual(result["folder"], "duplicate")
        self.assertTrue((self.dataset / "duplicate" / "0002.png").is_file())
        self.assertEqual((self.dataset / "duplicate" / "0002.txt").read_text(encoding="utf-8"), "copy")
        self.assertTrue((self.dataset / "duplicate" / "masks" / "0002.png").is_file())
        self.assertFalse((self.dataset / "0002.png").exists())
        names = [path.name for path in training_images(self.dataset)]
        self.assertEqual(names, ["0001.png", "0003.png"])
        again = find_duplicates(self.root, "Ada")
        self.assertEqual(again["groups"], [])


if __name__ == "__main__":
    unittest.main()
