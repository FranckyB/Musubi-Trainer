"""Krea2 training module for Musubi-Trainer.

Supports:
  - krea2

Uses:
  krea2_cache_latents.py
  krea2_cache_text_encoder_outputs.py
  krea2_train_network.py

Notes:
  - Training runs on the RAW DiT checkpoint.
  - Defaults to ``--network_module networks.lora_krea2`` in LoRA mode.
"""

from __future__ import annotations

import os
import shlex
import subprocess
from pathlib import Path
from typing import Callable

from .runtime_config import RuntimeConfig
from .dataset_masks import masked_choice
from .krea2_masked_loss import mask_sources
from .train_utils import (
    build_config_file_command,
    clear_dataset_cache_directories,
    run_command,
    TrainingCancelledError,
    JOB_EXIT_SUCCESS,
    JOB_EXIT_FAILED,
    JOB_EXIT_CANCELLED,
    DEFAULT_NETWORK_DIM,
    DEFAULT_NETWORK_ALPHA,
    DEFAULT_LEARNING_RATE,
    DEFAULT_TRAIN_STEPS,
    DEFAULT_SAVE_EVERY_N_STEPS,
    DEFAULT_RESOLUTION,
    prep_dataset_minimal,
    format_command_for_log,
    latest_checkpoint_for_output,
    latest_resume_state_for_output,
    finished_checkpoint_for_output,
    remap_resume_artifacts_for_output,
    cleanup_step_states_for_completed_output,
    cleanup_step_states_for_cancel_output,
    read_recorded_completed_steps,
    write_recorded_completed_steps,
    next_dataset_log_run_dir,
    require_model_file,
    toml_quote,
    toml_string_list,
    should_disable_compile_with_fp8,
)

LATENT_SUFFIX = "krea2"
NETWORK_MODULE = "networks.lora_krea2"


def _output_name_default(dataset_name: str) -> str:
    return f"{dataset_name}_Krea2"


def _recommended_krea2_dataloader_workers() -> int:
    cpu_count = os.cpu_count() or 8
    return max(2, min(8, cpu_count // 2))


def _network_settings(network_type: str, lora_module: str) -> tuple[str, bool]:
    selected = (network_type or "lora").strip().lower()
    use_lokr = selected == "lokr"
    return ("networks.lokr" if use_lokr else lora_module, use_lokr)


def _validate_krea2_text_encoder(text_encoder_path: Path) -> None:
    if "convrot" in text_encoder_path.name.casefold():
        raise RuntimeError(
            "Krea2 text caching and sampling do not support ConvRot text encoders in the "
            "installed Musubi loader. Select the Qwen3-VL-4B bf16 text encoder in Settings. "
            "A ConvRot RAW DiT can still be used for training."
        )


def _validate_krea2_sampling_options(
    *,
    sample_prompts_path: Path | None,
    sample_every_n_epochs: int | None,
    sample_at_first: bool,
    turbo_dit_path: Path | None,
    turbo_dit_cache: bool,
    turbo_lora_path: Path | None,
    convrot_int8: bool,
    blocks_to_swap: int,
) -> None:
    if turbo_dit_cache and turbo_dit_path is None:
        raise RuntimeError("Krea2 Turbo DiT cache requires a Turbo DiT path.")
    if turbo_dit_path is not None and turbo_lora_path is not None:
        raise RuntimeError("Krea2 Turbo DiT and Turbo LoRA are mutually exclusive for sample generation.")
    if turbo_dit_path is not None and blocks_to_swap > 0:
        raise RuntimeError("Krea2 Turbo DiT sampling cannot be combined with blocks_to_swap.")
    if turbo_dit_path is not None and convrot_int8:
        raise RuntimeError("Krea2 ConvRot int8 is not supported together with Turbo DiT sampling.")

    sampling_enabled = bool(sample_prompts_path is not None or sample_every_n_epochs or sample_at_first)
    turbo_enabled = turbo_dit_path is not None or turbo_lora_path is not None
    if (sampling_enabled or turbo_enabled) and sample_prompts_path is None:
        raise RuntimeError("Krea2 sampling requires a sample prompts file.")


def _validate_krea2_transformers_compatibility(musubi_python: Path, musubi_dir: Path) -> None:
    probe_code = (
        "import json\n"
        "try:\n"
        "    import transformers\n"
        "    payload = {\n"
        "        'ok': bool(hasattr(transformers, 'Qwen3VLConfig')),\n"
        "        'version': str(getattr(transformers, '__version__', 'unknown')),\n"
        "    }\n"
        "except Exception as exc:\n"
        "    payload = {'ok': False, 'version': 'unknown', 'import_error': str(exc)}\n"
        "print(json.dumps(payload))\n"
    )

    try:
        probe = subprocess.run(
            [str(musubi_python), "-c", probe_code],
            cwd=musubi_dir,
            capture_output=True,
            text=True,
            check=False,
        )
    except Exception as exc:
        raise RuntimeError(
            "Failed to validate Krea2 backend dependencies before text caching. "
            f"Could not run dependency probe: {exc}"
        ) from exc

    if probe.returncode != 0:
        details = (probe.stderr or probe.stdout or "").strip()
        raise RuntimeError(
            "Krea2 dependency check failed while probing transformers. "
            f"Details: {details or 'unknown probe error'}"
        )

    raw_stdout = (probe.stdout or "").strip()
    if not raw_stdout:
        raise RuntimeError("Krea2 dependency check failed: empty probe output from transformers validation.")

    try:
        import json

        payload = json.loads(raw_stdout.splitlines()[-1])
    except Exception as exc:
        raise RuntimeError(
            "Krea2 dependency check failed: could not parse transformers probe result. "
            f"Raw output: {raw_stdout[:200]}"
        ) from exc

    transformers_version = str(payload.get("version", "unknown"))
    if bool(payload.get("ok", False)):
        return

    import_error = str(payload.get("import_error", "")).strip()
    error_lines = [
        "Krea2 requires a transformers build that exposes 'Qwen3VLConfig', but it is not available in this backend environment.",
        f"Detected transformers version: {transformers_version}",
    ]
    if import_error:
        error_lines.append(f"Transformers import error: {import_error}")
    error_lines.extend(
        [
            "Fix: update backend dependencies (run Setup.bat from Musubi-Trainer root), then retry the job.",
            "Advanced/manual fix: activate the trainer venv and upgrade transformers to a version with Qwen3VLConfig support.",
        ]
    )
    raise RuntimeError("\n".join(error_lines))


# ---------------------------------------------------------------------------
# Core training pipeline
# ---------------------------------------------------------------------------


def run_steps_for_model(
    runtime_config: RuntimeConfig,
    model_name: str,
    *,
    default_caption_keyword: str,
    resolution: int,
    network_dim: int,
    network_alpha: int,
    network_type: str,
    lokr_factor: int,
    optimizer_type: str,
    optimizer_args: str,
    learning_rate: str,
    blocks_to_swap: int,
    timestep_sampling: str,
    weighting_scheme: str,
    discrete_flow_shift: str,
    sample_prompts_path: Path | None = None,
    sample_every_n_epochs: int | None = None,
    sample_at_first: bool = False,
    guidance_scale: float = 1.0,
    turbo_dit_path: Path | None = None,
    turbo_dit_cache: bool = False,
    turbo_lora_path: Path | None = None,
    turbo_lora_multiplier: float = 1.0,
    train_steps: int,
    save_every_n_steps: int = DEFAULT_SAVE_EVERY_N_STEPS,
    enable_compile_optimizations: bool = False,
    enable_cuda_allow_tf32: bool = False,
    enable_cuda_cudnn_benchmark: bool = False,
    enable_fp8_dit: bool = False,
    enable_gradient_checkpointing: bool = True,
    enable_gradient_checkpointing_cpu_offload: bool = False,
    enable_training_logging: bool = False,
    training_log_backend: str = "tensorboard",
    training_log_tracker_name: str = "",
    stream_training_output: bool = True,
    do_prep_dataset: bool = True,
    do_cache_latents: bool = True,
    do_cache_text: bool = True,
    do_train: bool = True,
    max_data_loader_n_workers: int | None = None,
    resume_state_dir: Path | None = None,
    resume_step_offset: int = 0,
    warmstart_checkpoint: Path | None = None,
    train_steps_override: int | None = None,
    output_name_override: str | None = None,
    output_dir_override: Path | None = None,
    generate_training_args_only: bool = False,
    masked_loss: bool | None = None,
    krea2_normalize_mask_loss: bool = False,
    logger: Callable[[str], None] = print,
    cancel_requested: Callable[[], bool] | None = None,
) -> None:
    musubi_python = runtime_config.musubi_python
    musubi_dir = Path(runtime_config.musubi_dir)
    training_dir = Path(runtime_config.training_dir)

    output_dir = (output_dir_override or training_dir / model_name / "output").resolve()
    output_dir.mkdir(parents=True, exist_ok=True)
    output_name = (output_name_override or "").strip() or _output_name_default(model_name)
    train_steps_for_run = train_steps_override if train_steps_override is not None else train_steps

    dataset_config = training_dir / model_name / "dataset.toml"

    # Step 1: prep dataset
    if do_prep_dataset:
        logger(f"[1/4] Preparing dataset: {model_name}")
        if cancel_requested and cancel_requested():
            raise TrainingCancelledError
        result = prep_dataset_minimal(training_dir, model_name, default_caption_keyword, resolution)
        logger(f"  dataset.toml {'already existed' if result['had_dataset_toml'] else 'created'}")
        logger(f"  captions created: {result['created']}")

    if not dataset_config.is_file():
        raise RuntimeError(
            f"dataset.toml not found for '{model_name}' at {dataset_config}. "
            "Run Step 1 (Prepare Dataset) first."
        )

    use_masks = masked_choice() is True if masked_loss is None else masked_loss
    if use_masks:
        sources = mask_sources(dataset_config)
        logger(f"  experimental Krea2 masked loss: {len(sources)} images; masks will be aligned to cached latents.")

    # Resolve model paths
    dit_path = require_model_file(runtime_config.dit, "Krea2 RAW DiT")
    vae_path = require_model_file(runtime_config.vae, "Krea2 VAE")
    text_encoder_path = require_model_file(runtime_config.text_encoder, "Krea2 Text Encoder")
    turbo_dit_path = require_model_file(turbo_dit_path, "Krea2 Turbo DiT") if turbo_dit_path is not None else None
    turbo_lora_path = require_model_file(turbo_lora_path, "Krea2 Turbo LoRA") if turbo_lora_path is not None else None

    if sample_prompts_path is not None:
        sample_prompts_path = sample_prompts_path.expanduser().resolve()
        if not sample_prompts_path.is_file():
            raise RuntimeError(f"Krea2 sample prompts file not found: {sample_prompts_path}")
    if sample_every_n_epochs is not None and sample_every_n_epochs < 1:
        raise RuntimeError("Krea2 sample_every_n_epochs must be a positive integer.")
    if guidance_scale <= 0:
        raise RuntimeError("Krea2 guidance_scale must be greater than 0.")
    if turbo_lora_path is not None and turbo_lora_multiplier <= 0:
        raise RuntimeError("Krea2 turbo_lora_multiplier must be greater than 0.")
    if enable_gradient_checkpointing_cpu_offload and not enable_gradient_checkpointing:
        raise RuntimeError("Krea2 gradient checkpointing CPU offload requires gradient checkpointing.")
    if do_cache_text or (do_train and sample_prompts_path is not None):
        _validate_krea2_text_encoder(text_encoder_path)
    # Musubi only loads pre-quantized *_int8_convrot checkpoints when --convrot_int8 is set.
    convrot_int8 = "convrot" in dit_path.name.lower()
    logger(f"  precision: DiT {'ConvRot int8' if convrot_int8 else 'bf16'} (from model file name)")
    if convrot_int8 and enable_fp8_dit:
        raise RuntimeError("The ConvRot Krea2 DiT cannot be combined with FP8. Disable FP8.")
    _validate_krea2_sampling_options(
        sample_prompts_path=sample_prompts_path,
        sample_every_n_epochs=sample_every_n_epochs,
        sample_at_first=sample_at_first,
        turbo_dit_path=turbo_dit_path,
        turbo_dit_cache=turbo_dit_cache,
        turbo_lora_path=turbo_lora_path,
        convrot_int8=convrot_int8,
        blocks_to_swap=max(0, int(blocks_to_swap)),
    )

    if do_cache_latents or do_cache_text:
        cleared_cache_dirs = clear_dataset_cache_directories(dataset_config, logger)
        if cleared_cache_dirs > 0:
            plural = "y" if cleared_cache_dirs == 1 else "ies"
            logger(f"  cache reset: cleared {cleared_cache_dirs} cache director{plural}")

    # Step 2: cache latents
    if do_cache_latents:
        logger(f"[2/4] Caching latents: {model_name}")
        if cancel_requested and cancel_requested():
            raise TrainingCancelledError
        cache_latents_args = [
            str(musubi_python),
            "krea2_cache_latents.py",
            "--dataset_config", str(dataset_config),
            "--vae", str(vae_path),
        ]
        logger(f"  command: {format_command_for_log(cache_latents_args)}")
        try:
            run_command(
                cache_latents_args,
                cwd=musubi_dir,
                cancel_requested=cancel_requested,
                logger=logger,
                stream_to_logger=stream_training_output,
                stream_mode="cache_progress",
                inherit_io=not stream_training_output,
            )
        except TrainingCancelledError:
            raise
        except Exception as exc:
            raise RuntimeError(
                f"Latent caching failed for Krea2 ({model_name}).\n"
                "Verify Krea2 VAE path in Settings.\n"
                f"Details: {exc}"
            ) from exc

    # Step 3: cache text encoder outputs
    if do_cache_text:
        logger(f"[3/4] Caching text encoder outputs: {model_name}")
        if cancel_requested and cancel_requested():
            raise TrainingCancelledError
        _validate_krea2_transformers_compatibility(musubi_python, musubi_dir)
        cache_text_args = [
            str(musubi_python),
            "krea2_cache_text_encoder_outputs.py",
            "--dataset_config", str(dataset_config),
            "--text_encoder", str(text_encoder_path),
            "--batch_size", "1",
        ]
        logger(f"  command: {format_command_for_log(cache_text_args)}")
        try:
            run_command(
                cache_text_args,
                cwd=musubi_dir,
                cancel_requested=cancel_requested,
                logger=logger,
                stream_to_logger=stream_training_output,
                stream_mode="cache_progress",
                inherit_io=not stream_training_output,
            )
        except TrainingCancelledError:
            raise
        except Exception as exc:
            raise RuntimeError(
                f"Text caching failed for Krea2 ({model_name}).\n"
                "Verify Krea2 Text Encoder path in Settings.\n"
                f"Details: {exc}"
            ) from exc

    # Step 4: train
    if do_train:
        logger(f"[4/4] Training: {model_name}  output_name={output_name}")
        if cancel_requested and cancel_requested():
            raise TrainingCancelledError

        log_backend = "tensorboard"
        logging_dir: Path | None = None
        tracker_name = ""
        if enable_training_logging:
            log_backend = training_log_backend.strip().lower() or "tensorboard"
            logging_dir, auto_tracker_name = next_dataset_log_run_dir(training_dir, model_name)
            tracker_name = training_log_tracker_name.strip() or auto_tracker_name

        optimizer_key = (optimizer_type or "adamw8bit").strip().lower()
        optimizer_arg = "prodigyopt.Prodigy" if optimizer_key == "prodigy" else (optimizer_type or "adamw8bit").strip()
        learning_rate_for_run = "1" if optimizer_key == "prodigy" else learning_rate
        resolved_workers = max_data_loader_n_workers
        if resolved_workers is None:
            resolved_workers = _recommended_krea2_dataloader_workers()
        else:
            resolved_workers = max(1, int(resolved_workers))

        disable_compile_for_fp8 = (
            enable_compile_optimizations
            and enable_fp8_dit
            and should_disable_compile_with_fp8("Krea2")
        )
        compile_enabled = bool(enable_compile_optimizations and not disable_compile_for_fp8)
        if disable_compile_for_fp8:
            logger("  compile note: ignoring --compile because FP8 is enabled for Krea2 family")

        model_lines = [
            f"dit = {toml_quote(str(dit_path))}",
            f"vae = {toml_quote(str(vae_path))}",
            f"text_encoder = {toml_quote(str(text_encoder_path))}",
        ]
        data_output_lines = [
            f"dataset_config = {toml_quote(str(dataset_config))}",
            f"output_dir = {toml_quote(str(output_dir))}",
            f"output_name = {toml_quote(output_name)}",
        ]
        selected_network_module, is_lokr = _network_settings(network_type, NETWORK_MODULE)
        network_lines = [
            f"network_module = {toml_quote(selected_network_module)}",
            f"network_dim = {network_dim}",
            f"network_alpha = {network_alpha}",
        ]
        if is_lokr and lokr_factor != -1:
            network_lines.append(f"network_args = {toml_string_list([f'factor={lokr_factor}'])}")

        optimizer_args_values: list[str] = []
        if optimizer_key == "prodigy":
            optimizer_args_values = [
                "safeguard_warmup=True",
                "use_bias_correction=True",
                "weight_decay=0.01",
                "betas=(0.9,0.99)",
            ]
            optimizer_args_raw = (optimizer_args or "").strip()
            if optimizer_args_raw:
                optimizer_args_values = [value for value in shlex.split(optimizer_args_raw) if value.strip()]

        optimization_lines = [
            f"optimizer_type = {toml_quote(optimizer_arg)}",
            f"learning_rate = {learning_rate_for_run}",
            f"timestep_sampling = {toml_quote(str(timestep_sampling or 'krea2_shift'))}",
            f"weighting_scheme = {toml_quote(str(weighting_scheme or 'none'))}",
            f"max_train_steps = {train_steps_for_run}",
        ]
        discrete_flow_shift_str = (discrete_flow_shift or "").strip()
        if discrete_flow_shift_str:
            optimization_lines.append(f"discrete_flow_shift = {discrete_flow_shift_str}")
        if optimizer_args_values:
            optimization_lines.append(f"optimizer_args = {toml_string_list(optimizer_args_values)}")

        runtime_lines = [
            'mixed_precision = "bf16"',
            "sdpa = true",
            f"gradient_checkpointing = {'true' if enable_gradient_checkpointing else 'false'}",
            f"gradient_checkpointing_cpu_offload = {'true' if enable_gradient_checkpointing_cpu_offload else 'false'}",
            "persistent_data_loader_workers = true",
            f"max_data_loader_n_workers = {resolved_workers}",
            f"blocks_to_swap = {max(0, int(blocks_to_swap))}",
            f"fp8_base = {'true' if enable_fp8_dit else 'false'}",
            f"fp8_scaled = {'true' if enable_fp8_dit else 'false'}",
            f"convrot_int8 = {'true' if convrot_int8 else 'false'}",
            f"compile = {'true' if compile_enabled else 'false'}",
            f"cuda_allow_tf32 = {'true' if (compile_enabled and enable_cuda_allow_tf32) else 'false'}",
            f"cuda_cudnn_benchmark = {'true' if (compile_enabled and enable_cuda_cudnn_benchmark) else 'false'}",
        ]
        if use_masks:
            runtime_lines.append("masked_loss = true")
            runtime_lines.append(f"krea2_normalize_mask_loss = {'true' if krea2_normalize_mask_loss else 'false'}")
        checkpoint_lines = [
            f"save_every_n_steps = {save_every_n_steps}",
            "save_state = true",
            "save_state_on_train_end = true",
            "seed = 42",
        ]

        restore_lines: list[str] = []
        if warmstart_checkpoint is not None:
            restore_lines.append(f"network_weights = {toml_quote(str(warmstart_checkpoint))}")
        if resume_state_dir is not None:
            restore_lines.append(f"resume = {toml_quote(str(resume_state_dir))}")

        logging_lines: list[str] = []
        if enable_training_logging and logging_dir is not None:
            logging_lines.extend(
                [
                    f"log_with = {toml_quote(log_backend)}",
                    f"logging_dir = {toml_quote(str(logging_dir))}",
                ]
            )
            if tracker_name:
                logging_lines.append(f"log_tracker_name = {toml_quote(tracker_name)}")

        sampling_lines: list[str] = []
        if sample_prompts_path is not None:
            sampling_lines.append(f"sample_prompts = {toml_quote(str(sample_prompts_path))}")
        if sample_every_n_epochs is not None:
            sampling_lines.append(f"sample_every_n_epochs = {sample_every_n_epochs}")
        if sample_at_first:
            sampling_lines.append("sample_at_first = true")
        if sample_prompts_path is not None:
            sampling_lines.append(f"guidance_scale = {guidance_scale}")
        if turbo_dit_path is not None:
            sampling_lines.append(f"turbo_dit = {toml_quote(str(turbo_dit_path))}")
            if turbo_dit_cache:
                sampling_lines.append("turbo_dit_cache = true")
        if turbo_lora_path is not None:
            sampling_lines.append(f"turbo_lora = {toml_quote(str(turbo_lora_path))}")
            sampling_lines.append(f"turbo_lora_multiplier = {turbo_lora_multiplier}")

        config_lines: list[str] = []
        config_sections: list[tuple[str, list[str]]] = [
            ("Model", model_lines),
            ("Data and Output", data_output_lines),
            ("Network", network_lines),
            ("Optimization", optimization_lines),
            ("Runtime", runtime_lines),
            ("Checkpointing", checkpoint_lines),
        ]
        if restore_lines:
            config_sections.append(("Resume and Warmstart", restore_lines))
        if sampling_lines:
            config_sections.append(("Sampling", sampling_lines))
        if logging_lines:
            config_sections.append(("Logging", logging_lines))

        for section_name, section_lines in config_sections:
            if config_lines:
                config_lines.append("")
            config_lines.append(f"# {section_name}")
            config_lines.extend(section_lines)

        train_config_path = output_dir.parent / "training_args.toml"
        train_config_path.write_text("\n".join(config_lines) + "\n", encoding="utf-8")
        logger(f"  training_args: {train_config_path}")

        if generate_training_args_only:
            logger("  training args generated (no training launched)")
        else:
            train_script = str(Path(__file__).with_name("krea2_masked_loss.py")) if use_masks else "krea2_train_network.py"
            launch_args = build_config_file_command(musubi_python, train_script, train_config_path)
            logger(f"  command: {format_command_for_log(launch_args)}")
            try:
                run_command(
                    launch_args,
                    cwd=musubi_dir,
                    cancel_requested=cancel_requested,
                    logger=logger,
                    stream_to_logger=stream_training_output,
                    stream_mode="plain",
                    inherit_io=not stream_training_output,
                )
            except TrainingCancelledError:
                raise
            except Exception as exc:
                raise RuntimeError(
                    f"Training launch failed for Krea2 ({model_name}).\n"
                    "Check the details below for model-path, dataset, or cache errors.\n"
                    f"Details: {exc}"
                ) from exc

    logger("")


# ---------------------------------------------------------------------------
# Public API
# ---------------------------------------------------------------------------


def run_job(
    runtime_config: RuntimeConfig,
    dataset_name: str,
    output_name: str,
    output_dir: Path,
    default_caption_keyword: str,
    resolution: int,
    network_dim: int,
    network_alpha: int,
    network_type: str,
    lokr_factor: int,
    optimizer_type: str,
    optimizer_args: str,
    learning_rate: str,
    train_steps: int,
    blocks_to_swap: int,
    enable_compile_optimizations: bool,
    enable_cuda_allow_tf32: bool,
    enable_cuda_cudnn_benchmark: bool,
    enable_fp8_dit: bool,
    enable_gradient_checkpointing_cpu_offload: bool,
    enable_training_logging: bool,
    training_log_backend: str,
    training_log_tracker_name: str,
    stream_training_output: bool,
    auto_cleanup_states: bool,
    logger: Callable[[str], None],
    do_prep_dataset: bool,
    do_cache_latents: bool,
    do_cache_text: bool,
    do_train: bool,
    max_data_loader_n_workers: int | None = None,
    timestep_sampling: str = "krea2_shift",
    weighting_scheme: str = "none",
    discrete_flow_shift: str = "",
    sample_prompts_path: Path | None = None,
    sample_every_n_epochs: int | None = None,
    sample_at_first: bool = False,
    guidance_scale: float = 1.0,
    turbo_dit_path: Path | None = None,
    turbo_dit_cache: bool = False,
    turbo_lora_path: Path | None = None,
    turbo_lora_multiplier: float = 1.0,
    generate_training_args_only: bool = False,
    save_every_n_steps: int = DEFAULT_SAVE_EVERY_N_STEPS,
    enable_gradient_checkpointing: bool = True,
    cancel_requested: Callable[[], bool] | None = None,
    on_error: Callable[[str], None] | None = None,
    masked_loss: bool | None = None,
    krea2_normalize_mask_loss: bool = False,
) -> int:
    if not dataset_name.strip():
        message = "No dataset selected for job."
        logger(message)
        if on_error:
            on_error(message)
        return JOB_EXIT_FAILED

    if not output_name.strip():
        message = "Output name is required for job."
        logger(message)
        if on_error:
            on_error(message)
        return JOB_EXIT_FAILED

    if not (do_prep_dataset or do_cache_latents or do_cache_text or do_train or generate_training_args_only):
        message = "No steps selected."
        logger(message)
        if on_error:
            on_error(message)
        return JOB_EXIT_FAILED

    output_name_resolved = output_name.strip()
    output_dir_resolved = output_dir.resolve()
    resume_checkpoint, resume_step = latest_checkpoint_for_output(output_dir_resolved, output_name_resolved)
    finished_checkpoint = finished_checkpoint_for_output(output_dir_resolved, output_name_resolved)
    resume_state_dir, resume_state_step = latest_resume_state_for_output(
        output_dir_resolved, output_name_resolved, resume_step
    )
    recorded_completed_step = read_recorded_completed_steps(output_dir_resolved, output_name_resolved)
    progress_step = max(resume_step, resume_state_step, recorded_completed_step)
    effective_resume_state: Path | None = None
    resume_step_offset = 0
    effective_warmstart_checkpoint: Path | None = None
    train_steps_override: int | None = None

    if progress_step >= train_steps and not generate_training_args_only:
        logger(f"Job already complete at step {progress_step}; nothing to run.")
        if auto_cleanup_states:
            cleanup_step_states_for_completed_output(output_dir_resolved, output_name_resolved, logger)
        write_recorded_completed_steps(output_dir_resolved, output_name_resolved, progress_step, train_steps)
        return JOB_EXIT_SUCCESS

    if resume_state_dir is not None and resume_state_step >= resume_step:
        effective_resume_state = resume_state_dir
        if finished_checkpoint is not None:
            effective_warmstart_checkpoint = finished_checkpoint
        known_step = max(progress_step, resume_step, resume_state_step)
        resume_step_offset = known_step
        if known_step > 0:
            train_steps_override = max(1, train_steps - known_step)
        logger(f"  resuming optimizer state from {resume_state_dir.name} (step {resume_state_step})")
    elif resume_checkpoint is not None and resume_step > 0:
        effective_warmstart_checkpoint = resume_checkpoint
        train_steps_override = max(1, train_steps - resume_step)
        logger(f"  warm-starting from {resume_checkpoint.name} (step {resume_step})")
    elif finished_checkpoint is not None and progress_step > 0:
        effective_warmstart_checkpoint = finished_checkpoint
        train_steps_override = max(1, train_steps - progress_step)
        logger(
            f"  warm-starting from finished checkpoint {finished_checkpoint.name} "
            f"(recorded step {progress_step})"
        )
    elif progress_step > 0 and not generate_training_args_only:
        message = (
            f"Progress metadata reports step {progress_step}, but no resume state/checkpoint was found "
            f"for '{output_name_resolved}'. Refusing to start from step 0. "
            "Reset the job for a fresh run or restore resume artifacts."
        )
        logger(message)
        if on_error:
            on_error(message)
        return JOB_EXIT_FAILED

    try:
        run_steps_for_model(
            runtime_config,
            dataset_name,
            default_caption_keyword=default_caption_keyword,
            resolution=resolution,
            network_dim=network_dim,
            network_alpha=network_alpha,
            network_type=network_type,
            lokr_factor=lokr_factor,
            optimizer_type=optimizer_type,
            optimizer_args=optimizer_args,
            learning_rate=learning_rate,
            blocks_to_swap=max(0, int(blocks_to_swap)),
            timestep_sampling=timestep_sampling,
            weighting_scheme=weighting_scheme,
            masked_loss=masked_loss,
            krea2_normalize_mask_loss=krea2_normalize_mask_loss,
            discrete_flow_shift=discrete_flow_shift,
            sample_prompts_path=sample_prompts_path,
            sample_every_n_epochs=sample_every_n_epochs,
            sample_at_first=sample_at_first,
            guidance_scale=guidance_scale,
            turbo_dit_path=turbo_dit_path,
            turbo_dit_cache=turbo_dit_cache,
            turbo_lora_path=turbo_lora_path,
            turbo_lora_multiplier=turbo_lora_multiplier,
            train_steps=train_steps,
            save_every_n_steps=save_every_n_steps,
            enable_compile_optimizations=enable_compile_optimizations,
            enable_cuda_allow_tf32=enable_cuda_allow_tf32,
            enable_cuda_cudnn_benchmark=enable_cuda_cudnn_benchmark,
            enable_fp8_dit=enable_fp8_dit,
            enable_gradient_checkpointing=enable_gradient_checkpointing,
            enable_gradient_checkpointing_cpu_offload=enable_gradient_checkpointing_cpu_offload,
            enable_training_logging=enable_training_logging,
            training_log_backend=training_log_backend,
            training_log_tracker_name=training_log_tracker_name,
            stream_training_output=stream_training_output,
            do_prep_dataset=do_prep_dataset,
            do_cache_latents=do_cache_latents,
            do_cache_text=do_cache_text,
            do_train=(do_train or generate_training_args_only),
            max_data_loader_n_workers=max_data_loader_n_workers,
            generate_training_args_only=generate_training_args_only,
            resume_state_dir=effective_resume_state,
            resume_step_offset=resume_step_offset,
            warmstart_checkpoint=effective_warmstart_checkpoint,
            train_steps_override=train_steps_override,
            output_name_override=output_name,
            output_dir_override=output_dir,
            logger=logger,
            cancel_requested=cancel_requested,
        )
        if generate_training_args_only:
            return JOB_EXIT_SUCCESS
        if effective_resume_state is not None and resume_step_offset > 0:
            remap_resume_artifacts_for_output(output_dir_resolved, output_name_resolved, resume_step_offset, logger)
        if auto_cleanup_states:
            cleanup_step_states_for_completed_output(output_dir_resolved, output_name_resolved, logger)
        write_recorded_completed_steps(output_dir_resolved, output_name_resolved, train_steps, train_steps)
        logger(f"Job completed: {output_name}")
        return JOB_EXIT_SUCCESS
    except TrainingCancelledError:
        if effective_resume_state is not None and resume_step_offset > 0:
            remap_resume_artifacts_for_output(output_dir_resolved, output_name_resolved, resume_step_offset, logger)
        if auto_cleanup_states:
            cleanup_step_states_for_cancel_output(output_dir_resolved, output_name_resolved, logger)
        logger("Job cancelled by user.")
        return JOB_EXIT_CANCELLED
    except Exception as exc:
        message = str(exc)
        logger(f"Job failed for '{output_name}': {message}")
        if on_error:
            on_error(message)
        return JOB_EXIT_FAILED
