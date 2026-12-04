from __future__ import annotations

import sys
import unittest
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
if str(REPO) not in sys.path:
    sys.path.insert(0, str(REPO))

from src.web.train_view import parse_progress_line


class ProgressLineTests(unittest.TestCase):
    def test_sd_scripts_bar(self) -> None:
        line = "steps:  12%|█ | 120/1000 [01:02<07:30, 1.95it/s, avr_loss=0.184]"
        parsed = parse_progress_line(line)
        self.assertIsNotNone(parsed)
        assert parsed is not None
        self.assertEqual(parsed["step"], 120)
        self.assertEqual(parsed["total_steps"], 1000)
        self.assertEqual(parsed["loss"], "0.184")
        self.assertEqual(parsed["speed"], "1.95 it/s")
        self.assertEqual(parsed["eta"], "07:30")
        self.assertEqual(parsed["percent"], 12.0)

    def test_epoch_and_learning_rate(self) -> None:
        line = "epoch 2/4:  50/200 [00:20<01:00, 2.50s/it, avr_loss=0.21, lr=1e-4]"
        parsed = parse_progress_line(line)
        self.assertIsNotNone(parsed)
        assert parsed is not None
        self.assertEqual(parsed["epoch"], 2)
        self.assertEqual(parsed["total_epochs"], 4)
        self.assertEqual(parsed["lr"], "1e-4")
        self.assertEqual(parsed["speed"], "2.50 s/it")

    def test_sampling_bar_is_not_training(self) -> None:
        self.assertIsNone(parse_progress_line("sampling: 3/8 [00:01<00:02, 2.00it/s]"))

    def test_plain_text_is_ignored(self) -> None:
        self.assertIsNone(parse_progress_line("loading the text encoder"))
