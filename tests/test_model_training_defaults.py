from __future__ import annotations

import inspect
import sys
import tempfile
import tomllib
import unittest
from pathlib import Path
from unittest.mock import patch

from src import train_flux2, train_minimax, train_moss, train_qwen, train_sdxl, train_wan, train_zimage
from src.runtime_config import RuntimeConfig


class ModelTrainingDefaultsTests(unittest.TestCase):
    def test_minimax_guidance_and_memory_options_reach_musubi(self) -> None:
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            job = root / "job"
            job.mkdir()
            (job / "dataset.toml").write_text('[[datasets]]\nvideo_directory = "."\n', encoding="utf-8")
            weights = root / "weights.safetensors"
            weights.touch()
            runtime = RuntimeConfig(root, Path(sys.executable), root, "minimax-h3", weights, weights, weights)
            options = dict(
                network_dim=16, network_alpha=16, network_type="lora", lokr_factor=-1,
                optimizer_type="adamw8bit", optimizer_args="weight_decay=0.02", learning_rate="1e-4", train_steps=10,
                video_vae_path=weights, audio_vae_path=weights, logger=lambda _: None,
                do_cache_latents=False, do_cache_text=True, generate_training_args_only=True,
                minimax_guidance_loss=True, minimax_text_encoder_blocks_to_swap=50,
                minimax_block_swap_ring_size=1, minimax_convrot_int8=True, minimax_prune_adaln=True,
                enable_compile_optimizations=True,
            )
            with patch.object(train_minimax, "run_command") as launch:
                train_minimax.run_steps_for_model(runtime, "job", **options)
            args = launch.call_args.args[0]
            self.assertEqual(args[args.index("--text_encoder_blocks_to_swap") + 1], "50")
            self.assertEqual(args[args.index("--uncond_output") + 1], str(job / "minimax_uncond.safetensors"))
            config = tomllib.loads((job / "training_args.toml").read_text(encoding="utf-8"))
            self.assertEqual(config["blocks_to_swap"], 48)
            self.assertEqual(config["block_swap_ring_size"], 1)
            self.assertTrue(config["convrot_int8"])
            self.assertTrue(config["prune_adaln"])
            self.assertTrue(config["compile"])
            self.assertEqual(config["optimizer_args"], ["weight_decay=0.02"])
            self.assertEqual(config["h3_guidance_loss_scale"], 4.0)
            self.assertEqual(config["h3_guidance_loss_sigma_min"], 0.15)
            self.assertEqual(config["h3_guidance_loss_uncond_cache"], str(job / "minimax_uncond.safetensors"))
            with self.assertRaisesRegex(RuntimeError, "requires a text cache run"):
                train_minimax.run_steps_for_model(
                    runtime, "job", **{**options, "do_cache_text": False, "generate_training_args_only": False}
                )
            with self.assertRaisesRegex(ValueError, "between 0 and 50"):
                train_minimax.run_steps_for_model(runtime, "job", **{**options, "minimax_text_encoder_blocks_to_swap": 51})

    def test_minimax_video_and_image_training_use_expected_audio_policy(self) -> None:
        for kind in ("image", "video"):
            with self.subTest(kind=kind), tempfile.TemporaryDirectory() as temporary:
                root = Path(temporary)
                job = root / "job"
                job.mkdir()
                (job / "dataset.toml").write_text(f'[[datasets]]\n{kind}_directory = "."\n', encoding="utf-8")
                weights = root / "weights.safetensors"
                weights.touch()
                runtime = RuntimeConfig(root, Path(sys.executable), root, "minimax-h3", weights, weights, weights)
                with patch.object(train_minimax, "run_command") as launch:
                    train_minimax.run_steps_for_model(
                        runtime, "job", network_dim=8, network_alpha=8, network_type="lora", lokr_factor=-1,
                        optimizer_type="adamw8bit", optimizer_args="", learning_rate="1e-4", train_steps=10,
                        video_vae_path=weights, audio_vae_path=weights, logger=lambda _: None,
                        do_cache_latents=True, do_cache_text=True, do_train=True,
                        generate_training_args_only=True,
                    )
                config = tomllib.loads((job / "training_args.toml").read_text(encoding="utf-8"))
                self.assertEqual(config["one_frame"], kind == "image")
                self.assertEqual(config["video_only"], kind == "image")
                self.assertEqual(len(launch.call_args_list), 2)
                for call in launch.call_args_list:
                    self.assertEqual("--one_frame" in call.args[0], kind == "image")
                self.assertIn("--audio_vae", launch.call_args_list[0].args[0])

    def test_generated_configs_use_model_sampling_and_preserve_advanced_options(self) -> None:
        cases = [
            (train_flux2, "klein-9b", "flux2_shift", None, "none"),
            (train_wan, "wan2.1-t2v-14b", "shift", 3.0, "none"),
            (train_qwen, "qwen-image", "qwen_shift", None, "none"),
            (train_zimage, "zimage-de-turbo", "shift", 2.0, "none"),
            (train_moss, "moss-image", "sigma", None, "logit_normal"),
            (train_sdxl, "sdxl", None, None, None),
            (train_minimax, "minimax-h3", "uniform", 1.0, "none"),
        ]
        for module, model, sampling, shift, weighting in cases:
            with self.subTest(model=model), tempfile.TemporaryDirectory() as temporary:
                root = Path(temporary)
                folder = root / model
                folder.mkdir()
                (folder / "dataset.toml").write_text(
                    '[[datasets]]\nimage_directory = "."\n', encoding="utf-8"
                )
                weights = root / "weights.safetensors"
                weights.touch()
                runtime = RuntimeConfig(root, Path(sys.executable), root, model, weights, weights, weights)
                kwargs = {
                    "default_caption_keyword": "",
                    "resolution": 1024,
                    "network_dim": 8,
                    "network_alpha": 8,
                    "network_type": "lora",
                    "lokr_factor": -1,
                    "optimizer_type": "adamw8bit",
                    "optimizer_args": "",
                    "learning_rate": "1e-4",
                    "train_steps": 1000,
                    "save_every_n_steps": 250,
                    "enable_compile_optimizations": False,
                    "enable_cuda_allow_tf32": True,
                    "enable_cuda_cudnn_benchmark": True,
                    "enable_fp8_dit": False,
                    "enable_gradient_checkpointing": True,
                    "enable_gradient_checkpointing_cpu_offload": False,
                    "enable_training_logging": False,
                    "training_log_backend": "tensorboard",
                    "training_log_tracker_name": "",
                    "stream_training_output": False,
                    "do_prep_dataset": False,
                    "do_cache_latents": False,
                    "do_cache_text": False,
                    "do_train": True,
                    "max_data_loader_n_workers": 2,
                    "resume_state_dir": None,
                    "resume_step_offset": 0,
                    "warmstart_checkpoint": None,
                    "train_steps_override": None,
                    "output_name_override": None,
                    "output_dir_override": None,
                    "generate_training_args_only": True,
                    "logger": lambda _: None,
                    "lr_scheduler": "cosine",
                    "lr_warmup_steps": 100,
                    "gradient_accumulation_steps": 2,
                }
                if module is train_moss:
                    kwargs.pop("resume_step_offset")
                if module is train_minimax:
                    for key in ("default_caption_keyword", "resolution", "do_prep_dataset", "enable_gradient_checkpointing"):
                        kwargs.pop(key)
                    kwargs.update(video_vae_path=weights, audio_vae_path=weights)
                with patch.object(module, "run_command") as launch:
                    module.run_steps_for_model(runtime, model, **kwargs)
                    config = tomllib.loads((folder / "training_args.toml").read_text(encoding="utf-8"))
                    self.assertEqual(config.get("timestep_sampling"), sampling)
                    self.assertEqual(config.get("discrete_flow_shift"), shift)
                    self.assertEqual(config.get("weighting_scheme"), weighting)
                    if module is train_moss:
                        self.assertEqual(config["logit_mean"], -1.09)
                        self.assertEqual(config["logit_std"], 0.95)
                    self.assertEqual(config["network_dim"], 8)
                    self.assertEqual(config["network_alpha"], 8)
                    self.assertEqual(config["lr_scheduler"], "cosine")
                    self.assertEqual(config["lr_warmup_steps"], 100)
                    self.assertEqual(config["gradient_accumulation_steps"], 2)
                    self.assertTrue(config["gradient_checkpointing"])
                    overrides = {
                        "timestep_sampling": "sigmoid", "weighting_scheme": "cosmap",
                        "discrete_flow_shift": "1.5", "enable_gradient_checkpointing": False,
                    }
                    accepted = inspect.signature(module.run_steps_for_model).parameters
                    kwargs.update({key: value for key, value in overrides.items() if key in accepted})
                    module.run_steps_for_model(runtime, model, **kwargs)
                    config = tomllib.loads((folder / "training_args.toml").read_text(encoding="utf-8"))
                    if "timestep_sampling" in accepted:
                        self.assertEqual(config["timestep_sampling"], "sigmoid")
                        self.assertEqual(config["weighting_scheme"], "cosmap")
                        self.assertEqual(config["discrete_flow_shift"], 1.5)
                    if "enable_gradient_checkpointing" in accepted:
                        self.assertFalse(config["gradient_checkpointing"])
                    launch.assert_not_called()

    def test_job_entrypoints_forward_advanced_settings(self) -> None:
        options = {
            "lr_scheduler": "cosine",
            "lr_warmup_steps": 50,
            "gradient_accumulation_steps": 3,
            "timestep_sampling": "sigmoid",
            "weighting_scheme": "none",
            "discrete_flow_shift": "2.5",
            "enable_gradient_checkpointing": False,
        }
        for module in (train_flux2, train_wan, train_qwen, train_zimage, train_minimax):
            with self.subTest(module=module.__name__), tempfile.TemporaryDirectory() as temporary:
                root = Path(temporary)
                runtime = RuntimeConfig(root, Path(sys.executable), root, "test", None, None, None)
                args = {
                    "dataset_name": "test", "output_name": "test", "output_dir": root / "output",
                    "default_caption_keyword": "", "resolution": 1024,
                    "network_dim": 8, "network_alpha": 8, "network_type": "lora",
                    "lokr_factor": -1, "optimizer_type": "adamw8bit", "optimizer_args": "",
                    "learning_rate": "1e-4", "train_steps": 1000,
                    "enable_compile_optimizations": False, "enable_cuda_allow_tf32": False,
                    "enable_cuda_cudnn_benchmark": False, "enable_fp8_dit": False,
                    "enable_gradient_checkpointing_cpu_offload": False,
                    "enable_training_logging": False, "training_log_backend": "tensorboard",
                    "training_log_tracker_name": "", "stream_training_output": False,
                    "auto_cleanup_states": False, "logger": lambda _: None,
                    "do_prep_dataset": False, "do_cache_latents": False,
                    "do_cache_text": False, "do_train": False, "generate_training_args_only": True,
                    **options,
                }
                expected = dict(options)
                if module is train_minimax:
                    for key in ("timestep_sampling", "weighting_scheme", "discrete_flow_shift", "enable_gradient_checkpointing"):
                        args.pop(key)
                        expected.pop(key)
                    args.update(video_vae_path=root / "video.safetensors", audio_vae_path=root / "audio.safetensors")
                self.assertTrue(set(expected).issubset(inspect.signature(module.run_job).parameters))
                with patch.object(module, "run_steps_for_model") as pipeline:
                    self.assertEqual(module.run_job(runtime, **args), 0)
                    for key, value in expected.items():
                        self.assertEqual(pipeline.call_args.kwargs[key], value)


if __name__ == "__main__":
    unittest.main()
