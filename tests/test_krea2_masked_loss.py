from __future__ import annotations

import sys
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import torch
from PIL import Image
from safetensors import safe_open
from safetensors.torch import load_file, save_file

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "Trainers/musubi-main/src"))

from src.krea2_masked_loss import MASK_KEY, latent_mask, mask_sources, masked_mse, masked_trainer_class, prepare_mask_caches
from musubi_tuner.dataset.bucket import BucketBatchManager
from musubi_tuner.dataset.architectures import ARCHITECTURE_KREA2
from musubi_tuner.dataset.media_utils import resize_image_to_bucket


class MaskedLossTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.root = Path(self.tmp.name)
        self.images = self.root / "images"
        self.images.mkdir()
        self.masks = self.root / "masks"
        self.masks.mkdir()
        self.cache = self.root / "cache"
        self.cache.mkdir()
        self.config = self.root / "dataset.toml"
        self.config.write_text(
            f'[general]\nresolution = [64, 64]\nbatch_size = 2\n'
            f'[[datasets]]\nimage_directory = "{self.images.as_posix()}"\n'
            f'cache_directory = "{self.cache.as_posix()}"\nnum_repeats = 4\n'
        )

    def image(self, name="one", value=255, size=(96, 64)):
        Image.new("RGB", size).save(self.images / f"{name}.png")
        Image.new("L", size, value).save(self.masks / f"{name}.png")
        path = self.cache / f"{name}_{size[0]:04d}x{size[1]:04d}_{ARCHITECTURE_KREA2}.safetensors"
        save_file({"latents_1x8x8_float32": torch.ones(16, 1, 8, 8)}, str(path),
                  metadata={"architecture": "krea2", "format_version": "1.0.1"})
        te = self.cache / f"{name}_{ARCHITECTURE_KREA2}_te.safetensors"
        save_file({"text_embeds_float32": torch.zeros(2, 8)}, str(te))
        return path, te

    def test_crop_and_up_downscale_match_trainer(self):
        for size in ((96, 64), (32, 24), (64, 96)):
            with self.subTest(size=size):
                values = np.arange(size[0] * size[1], dtype=np.uint8).reshape(size[1], size[0])
                path = self.masks / "geometry.png"
                Image.fromarray(values).save(path)
                actual = latent_mask(path, (64, 64), (8, 8))
                expected = resize_image_to_bucket(Image.fromarray(values), (64, 64))
                expected = torch.from_numpy(np.asarray(expected, dtype=np.float32).copy()) / 255
                expected = torch.nn.functional.interpolate(expected[None, None], (8, 8), mode="area")[0].unsqueeze(1)
                torch.testing.assert_close(actual, expected)
                self.assertEqual(tuple(actual.shape), (1, 1, 8, 8))

    def test_white_gray_black_and_gradients(self):
        pred = torch.ones(2, 3, 1, 2, 2, requires_grad=True)
        target = torch.zeros_like(pred)
        white = torch.ones(2, 1, 1, 2, 2)
        weighting = torch.tensor([2., 3.]).reshape(2, 1, 1, 1, 1)
        baseline = (torch.nn.functional.mse_loss(pred, target, reduction="none") * weighting).mean()
        torch.testing.assert_close(masked_mse(pred, target, white, weighting), baseline)
        torch.testing.assert_close(masked_mse(pred, target, white * (128 / 255)), torch.tensor(128 / 255))
        self.assertEqual(masked_mse(pred, target, white * 0).item(), 0)
        white[..., 0, 0] = 0
        masked_mse(pred, target, white).backward()
        self.assertTrue(torch.all(pred.grad[..., 0, 0] == 0))
        self.assertTrue(torch.all(pred.grad[..., 1, 1] > 0))
        for invalid in (white[:, :, :, :1], white * float("nan"), white * -1, white + 2):
            with self.assertRaises(RuntimeError):
                masked_mse(pred, target, invalid)

    def test_center_crop_landmarks_have_exact_latent_weights(self):
        values = np.zeros((64, 96), dtype=np.uint8)
        values[:, :32] = 255
        values[:, 32:64] = 128
        path = self.masks / "landmarks.png"
        Image.fromarray(values).save(path)
        weights = latent_mask(path, (64, 64), (8, 8))
        self.assertTrue(torch.all(weights[..., :2] == 1))
        torch.testing.assert_close(weights[..., 2:6], torch.full((1, 1, 8, 4), 128 / 255))
        self.assertTrue(torch.all(weights[..., 6:] == 0))

    def test_normalization_is_per_image_and_preserves_zero_gradients(self):
        pred = torch.stack((torch.ones(2, 1, 2, 2), torch.full((2, 1, 2, 2), 2.))).requires_grad_()
        target = torch.zeros_like(pred)
        mask = torch.ones(2, 1, 1, 2, 2)
        mask[0] = 0
        mask[0, :, :, 0, 0] = 1
        mask[1] = 128 / 255
        normalized = masked_mse(pred, target, mask, normalize=True)
        torch.testing.assert_close(normalized, torch.tensor(2.5))
        torch.testing.assert_close(masked_mse(pred, target, mask),
                                   torch.tensor((0.25 + 4 * 128 / 255) / 2))
        weighting = torch.tensor([2., 3.]).reshape(2, 1, 1, 1, 1)
        torch.testing.assert_close(masked_mse(pred, target, mask, weighting, normalize=True), torch.tensor(7.))
        normalized.backward()
        self.assertEqual(pred.grad[0, :, :, 1, 1].sum().item(), 0)
        self.assertTrue(torch.all(pred.grad[0, :, :, 0, 0] > 0))
        for normalize in (False, True):
            white = torch.ones_like(mask)
            torch.testing.assert_close(masked_mse(pred, target, white, normalize=normalize),
                                       torch.nn.functional.mse_loss(pred, target))
            self.assertEqual(masked_mse(pred, target, mask * 0, normalize=normalize).item(), 0)
        black_loss = masked_mse(pred, target, mask * 0, normalize=True)
        black_grad = torch.autograd.grad(black_loss, pred)[0]
        self.assertTrue(torch.all(black_grad == 0))

    def test_cache_metadata_and_actual_batch_loader_with_repeats(self):
        first, first_te = self.image("one", 255)
        second, second_te = self.image("two", 128)
        self.assertEqual(prepare_mask_caches(self.config), 2)
        with safe_open(str(first), framework="pt") as file:
            self.assertEqual(file.metadata()["format_version"], "1.0.1")
        self.assertTrue(torch.all(load_file(str(first))["latents_1x8x8_float32"] == 1))
        items = [SimpleNamespace(latent_cache_path=str(first), text_encoder_output_cache_path=str(first_te)),
                 SimpleNamespace(latent_cache_path=str(second), text_encoder_output_cache_path=str(second_te))]
        batcher = BucketBatchManager({(64, 64): items * 4}, batch_size=2)
        for index in range(len(batcher)):
            batch = batcher[index]
            self.assertEqual(tuple(batch[MASK_KEY].shape), (2, 1, 1, 8, 8))
        Image.new("L", (96, 64), 0).save(self.masks / "one.png")
        prepare_mask_caches(self.config)
        self.assertEqual(load_file(str(first))[MASK_KEY].sum().item(), 0)

    def test_missing_wrong_size_color_and_orientation_masks_fail(self):
        self.image()
        mask = self.masks / "one.png"
        mask.unlink()
        with self.assertRaisesRegex(RuntimeError, "missing"):
            mask_sources(self.config)
        for mode, size, error in (("RGB", (96, 64), "grayscale"), ("L", (64, 64), "has size.*expected image size")):
            Image.new(mode, size).save(mask)
            with self.assertRaisesRegex(RuntimeError, error):
                mask_sources(self.config)
        Image.new("L", (96, 64)).save(mask)
        photo = Image.new("RGB", (96, 64))
        exif = photo.getexif()
        exif[274] = 6
        photo.save(self.images / "one.png", exif=exif)
        with self.assertRaisesRegex(RuntimeError, "EXIF"):
            mask_sources(self.config)

    def test_missing_stale_and_wrong_bucket_caches_fail(self):
        path, _ = self.image()
        path.unlink()
        with self.assertRaisesRegex(RuntimeError, "Missing.*cache"):
            prepare_mask_caches(self.config)
        self.image()
        stale = self.cache / f"deleted_0096x0064_{ARCHITECTURE_KREA2}.safetensors"
        save_file({"latents_1x8x8_float32": torch.ones(16, 1, 8, 8)}, str(stale))
        with self.assertRaisesRegex(RuntimeError, "stale"):
            prepare_mask_caches(self.config)
        stale.unlink()
        save_file({"latents_1x4x4_float32": torch.ones(16, 1, 4, 4)}, str(path))
        with self.assertRaisesRegex(RuntimeError, "buckets"):
            prepare_mask_caches(self.config)

    def test_multiple_datasets_and_same_stems_in_separate_caches(self):
        self.image()
        other = self.root / "specific"
        (other / "masks").mkdir(parents=True)
        other_cache = self.root / "specific-cache"
        other_cache.mkdir()
        Image.new("RGB", (64, 64)).save(other / "one.png")
        Image.new("L", (64, 64), 128).save(other / "masks/one.png")
        save_file({"latents_1x8x8_float32": torch.ones(16, 1, 8, 8)},
                  str(other_cache / f"one_0064x0064_{ARCHITECTURE_KREA2}.safetensors"))
        with self.config.open("a") as file:
            file.write(f'[[datasets]]\nimage_directory = "{other.as_posix()}"\n'
                       f'cache_directory = "{other_cache.as_posix()}"\nnum_repeats = 4\n')
        self.assertEqual(prepare_mask_caches(self.config), 2)

    def test_changed_image_rejects_previous_masked_cache(self):
        self.image()
        prepare_mask_caches(self.config)
        Image.new("RGB", (96, 64), "red").save(self.images / "one.png")
        with self.assertRaisesRegex(RuntimeError, "Source image changed"):
            prepare_mask_caches(self.config)

    def test_wrapper_signature_matches_installed_trainer(self):
        import ast
        import inspect

        path = REPO / "Trainers/musubi-main/src/musubi_tuner/training/trainer_base.py"
        tree = ast.parse(path.read_text())
        method = next(node for node in ast.walk(tree) if isinstance(node, ast.FunctionDef)
                      and node.name == "process_batch")
        expected = tuple(arg.arg for arg in method.args.args)
        class Base:
            def process_batch(self, args, accelerator, transformer, network, batch, latents, noise,
                              noise_scheduler, dit_dtype, network_dtype, sample_resources, global_step):
                raise NotImplementedError

        subclass = masked_trainer_class(Base)
        self.assertEqual(tuple(inspect.signature(subclass.process_batch).parameters), expected)

    def test_trainer_runtime_signature_and_unmasked_path(self):
        class Base:
            def process_batch(self, args, accelerator, transformer, network, batch, latents, noise,
                              noise_scheduler, dit_dtype, network_dtype, sample_resources, global_step):
                return "unchanged", {}

            def get_noisy_model_input_and_timesteps(self, *args):
                return args[2], torch.ones(1)

            def call_dit(self, *args):
                return SimpleNamespace(pred=args[3], target=torch.zeros_like(args[3]))

        trainer = masked_trainer_class(Base)()
        args = SimpleNamespace(masked_loss=False, weighting_scheme="none", krea2_normalize_mask_loss=False)
        params = (args, SimpleNamespace(device="cpu"), None, None, {"timesteps": None}, torch.ones(1, 2, 1, 8, 8),
                  None, None, torch.float32, torch.float32, None, 0)
        self.assertEqual(trainer.process_batch(*params), ("unchanged", {}))
        args.masked_loss = True
        with self.assertRaisesRegex(RuntimeError, "Missing"):
            trainer.process_batch(*params)
        params[4][MASK_KEY] = torch.ones(1, 1, 1, 8, 8)
        self.assertEqual(trainer.process_batch(*params)[0].item(), 1)
        params[4][MASK_KEY][..., :4, :] = 0
        self.assertEqual(trainer.process_batch(*params)[0].item(), 0.5)
        args.krea2_normalize_mask_loss = True
        self.assertEqual(trainer.process_batch(*params)[0].item(), 1)
        with self.assertRaisesRegex(RuntimeError, "API changed"):
            masked_trainer_class(SimpleNamespace(process_batch=lambda anything: None))


if __name__ == "__main__":
    unittest.main()
