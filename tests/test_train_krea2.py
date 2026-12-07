from __future__ import annotations

import tempfile
import tomllib
import unittest
from pathlib import Path
from unittest.mock import patch

from src.runtime_config import RuntimeConfig
from src.train_krea2 import run_job, run_steps_for_model
from src.dataset_masks import set_masked_choice, reset_masked_choice


class Krea2PipelineTests(unittest.TestCase):
    def setUp(self) -> None:
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        root = Path(self.tmp.name)
        self.job = root / "Jobs" / "test"
        self.job.mkdir(parents=True)
        (self.job / "dataset.toml").write_text("", encoding="utf-8")
        self.dit = root / "krea2_raw_int8_convrot.safetensors"
        self.vae = root / "vae.safetensors"
        self.encoder = root / "qwen3vl_4b_bf16.safetensors"
        for path in (self.dit, self.vae, self.encoder):
            path.touch()
        self.root = root

    def run_pipeline(self, encoder: Path, **overrides: object) -> None:
        config = RuntimeConfig(
            musubi_dir=self.root,
            musubi_python=Path("python"),
            training_dir=self.root / "Jobs",
            model_version="krea2",
            dit=self.dit,
            vae=self.vae,
            text_encoder=encoder,
        )
        options = {
            "default_caption_keyword": "",
            "resolution": 512,
            "network_dim": 32,
            "network_alpha": 32,
            "network_type": "lora",
            "lokr_factor": -1,
            "optimizer_type": "adamw8bit",
            "optimizer_args": "",
            "learning_rate": "1e-4",
            "blocks_to_swap": 0,
            "timestep_sampling": "krea2_shift",
            "weighting_scheme": "none",
            "discrete_flow_shift": "2.5",
            "train_steps": 1500,
            "do_prep_dataset": False,
            "do_cache_latents": False,
            "do_cache_text": False,
            "do_train": True,
            "generate_training_args_only": True,
            "logger": lambda _: None,
        }
        options.update(overrides)
        run_steps_for_model(config, "test", **options)

    def test_convrot_dit_produces_training_config_with_bf16_encoder(self) -> None:
        self.run_pipeline(self.encoder)
        with (self.job / "training_args.toml").open("rb") as file:
            config = tomllib.load(file)
        self.assertTrue(config["convrot_int8"])
        self.assertFalse(config["fp8_base"])
        self.assertEqual(config["network_dim"], 32)
        self.assertEqual(config["timestep_sampling"], "krea2_shift")
        self.assertTrue(config["gradient_checkpointing"])

    def test_checkpointing_can_be_disabled_for_speed(self) -> None:
        self.run_pipeline(self.encoder, enable_gradient_checkpointing=False)
        with (self.job / "training_args.toml").open("rb") as file:
            config = tomllib.load(file)
        self.assertFalse(config["gradient_checkpointing"])
        self.assertFalse(config["gradient_checkpointing_cpu_offload"])

    def test_masked_config_and_wrapper_are_opt_in(self) -> None:
        with patch("src.train_krea2.mask_sources", return_value=[("image", "mask", "cache")]) as validate:
            with patch("src.train_krea2.run_command") as launch:
                token = set_masked_choice(True)
                try:
                    self.run_pipeline(self.encoder, generate_training_args_only=False)
                finally:
                    reset_masked_choice(token)
                validate.assert_called_once_with(self.job / "dataset.toml")
                self.assertTrue(tomllib.loads((self.job / "training_args.toml").read_text())["masked_loss"])
                self.assertTrue(launch.call_args.args[0][1].endswith("krea2_masked_loss.py"))
                self.run_pipeline(self.encoder, generate_training_args_only=False)
                self.assertNotIn("masked_loss", tomllib.loads((self.job / "training_args.toml").read_text()))
                self.assertEqual(launch.call_args.args[0][1], "krea2_train_network.py")

    def test_missing_masks_fail_before_clearing_cache(self) -> None:
        with patch("src.train_krea2.clear_dataset_cache_directories") as clear:
            with self.assertRaisesRegex(RuntimeError, "at least one"):
                self.run_pipeline(self.encoder, masked_loss=True, do_cache_latents=True)
            clear.assert_not_called()

    def test_normalization_config_only_applies_to_masked_training(self) -> None:
        for masked in (False, True):
            for normalize in (False, True):
                with self.subTest(masked=masked, normalize=normalize), patch("src.train_krea2.mask_sources", return_value=[]):
                    self.run_pipeline(self.encoder, masked_loss=masked, krea2_normalize_mask_loss=normalize)
                config = tomllib.loads((self.job / "training_args.toml").read_text())
                if masked:
                    self.assertIs(config["krea2_normalize_mask_loss"], normalize)
                else:
                    self.assertNotIn("krea2_normalize_mask_loss", config)

    def test_offload_requires_checkpointing(self) -> None:
        with self.assertRaisesRegex(RuntimeError, "requires gradient checkpointing"):
            self.run_pipeline(
                self.encoder,
                enable_gradient_checkpointing=False,
                enable_gradient_checkpointing_cpu_offload=True,
            )

    def test_job_forwards_checkpointing_choice(self) -> None:
        config = RuntimeConfig(self.root, Path("python"), self.root / "Jobs", "krea2", self.dit, self.vae, self.encoder)
        with patch("src.train_krea2.run_steps_for_model") as pipeline:
            result = run_job(
                config, dataset_name="test", output_name="test", output_dir=self.job / "output",
                default_caption_keyword="", resolution=768, network_dim=32, network_alpha=32,
                network_type="lora", lokr_factor=-1, optimizer_type="adamw8bit", optimizer_args="",
                learning_rate="1e-4", train_steps=4000, blocks_to_swap=0,
                enable_compile_optimizations=False, enable_cuda_allow_tf32=False,
                enable_cuda_cudnn_benchmark=False, enable_fp8_dit=False,
                enable_gradient_checkpointing=False, enable_gradient_checkpointing_cpu_offload=False,
                krea2_normalize_mask_loss=True,
                enable_training_logging=False, training_log_backend="tensorboard",
                training_log_tracker_name="", stream_training_output=False, auto_cleanup_states=False,
                logger=lambda _: None, do_prep_dataset=False, do_cache_latents=False,
                do_cache_text=False, do_train=False, generate_training_args_only=True,
            )
        self.assertEqual(result, 0)
        self.assertIs(pipeline.call_args.kwargs["enable_gradient_checkpointing"], False)
        self.assertIs(pipeline.call_args.kwargs["krea2_normalize_mask_loss"], True)

    def test_convrot_encoder_fails_before_caches_are_cleared(self) -> None:
        encoder = self.root / "qwen3vl_4b_int8_convrot.safetensors"
        encoder.touch()
        with patch("src.train_krea2.clear_dataset_cache_directories") as clear:
            with self.assertRaisesRegex(RuntimeError, "Qwen3-VL-4B bf16"):
                self.run_pipeline(encoder, do_cache_latents=True, do_cache_text=True)
            clear.assert_not_called()

    def test_convrot_encoder_rejected_for_sampling_but_not_unused_encoder(self) -> None:
        encoder = self.root / "qwen3vl_4b_int8_convrot.safetensors"
        encoder.touch()
        self.run_pipeline(encoder)
        prompts = self.root / "prompts.txt"
        prompts.touch()
        with self.assertRaisesRegex(RuntimeError, "Qwen3-VL-4B bf16"):
            self.run_pipeline(encoder, sample_prompts_path=prompts)


if __name__ == "__main__":
    unittest.main()
