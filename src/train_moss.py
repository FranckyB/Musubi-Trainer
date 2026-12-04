"""MOSS-Image LoRA training module using sd-scripts backend.

Uses:
  - tools/cache_latents.py (--moss_image)
  - tools/cache_text_encoder_outputs.py (--moss_image)
  - moss_image_train_network.py
"""

from __future__ import annotations

import json
import os
import shlex
import subprocess
from pathlib import Path
from typing import Callable

from .runtime_config import RuntimeConfig
from .train_sdxl import _sd_scripts_dataset_config, _toml_list, _toml_scalar
from .train_utils import (
    build_config_file_command,
    clear_dataset_cache_directories,
    run_command,
    TrainingCancelledError,
    JOB_EXIT_SUCCESS,
    JOB_EXIT_FAILED,
    JOB_EXIT_CANCELLED,
    DEFAULT_SAVE_EVERY_N_STEPS,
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
)

NETWORK_MODULE = "networks.lora_generic"
MOSS_TIMESTEP_SAMPLING_CHOICES = ("sigma", "uniform", "sigmoid", "shift", "flux_shift")
MOSS_WEIGHTING_SCHEME_CHOICES = ("none", "uniform", "sigma_sqrt", "logit_normal", "mode", "cosmap")
# 42 DiT blocks; sd-scripts requires at least 2 resident blocks.
MOSS_MAX_BLOCKS_TO_SWAP = 40


def _output_name_default(dataset_name: str) -> str:
    return f"{dataset_name}_MOSS"


def _recommended_dataloader_workers() -> int:
    cpu_count = os.cpu_count() or 8
    return max(2, min(8, cpu_count // 2))


def _network_settings(network_type: str) -> tuple[str, bool]:
    use_lokr = (network_type or "lora").strip().lower() == "lokr"
    return ("networks.lokr" if use_lokr else NETWORK_MODULE, use_lokr)


def _is_convrot_checkpoint(path: Path) -> bool:
    return "convrot" in path.name.lower()


def _validate_moss_transformers_compatibility(python_exe: Path, backend_dir: Path) -> None:
    probe_code = (
        "import json\n"
        "try:\n"
        "    import transformers\n"
        "    payload = {\n"
        "        'ok': bool(hasattr(transformers, 'Qwen3_5TextModel')),\n"
        "        'version': str(getattr(transformers, '__version__', 'unknown')),\n"
        "    }\n"
        "except Exception as exc:\n"
        "    payload = {'ok': False, 'version': 'unknown', 'import_error': str(exc)}\n"
        "print(json.dumps(payload))\n"
    )
    try:
        probe = subprocess.run(
            [str(python_exe), "-c", probe_code],
            cwd=backend_dir,
            capture_output=True,
            text=True,
            check=False,
        )
    except Exception as exc:
        raise RuntimeError(f"MOSS-Image dependency check failed: could not run probe: {exc}") from exc

    raw_stdout = (probe.stdout or "").strip()
    if probe.returncode != 0 or not raw_stdout:
        details = (probe.stderr or probe.stdout or "").strip()
        raise RuntimeError(f"MOSS-Image dependency check failed while probing transformers. Details: {details or 'no output'}")

    try:
        payload = json.loads(raw_stdout.splitlines()[-1])
    except Exception as exc:
        raise RuntimeError(f"MOSS-Image dependency check failed: unparseable probe output: {raw_stdout[:200]}") from exc

    if bool(payload.get("ok", False)):
        return

    error_lines = [
        "MOSS-Image requires a transformers build with Qwen3.5 support ('Qwen3_5TextModel'), "
        "but it is not available in this backend environment.",
        f"Detected transformers version: {payload.get('version', 'unknown')}",
    ]
    import_error = str(payload.get("import_error", "")).strip()
    if import_error:
        error_lines.append(f"Transformers import error: {import_error}")
    error_lines.append("Fix: upgrade transformers in the trainer venv to the version pinned by sd-scripts/requirements.txt.")
    raise RuntimeError("\n".join(error_lines))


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
    train_steps: int,
    lr_scheduler: str = "constant",
    lr_warmup_steps: int = 0,
    gradient_accumulation_steps: int = 1,
    unet_lr: str = "",
    blocks_to_swap: int = 0,
    timestep_sampling: str = "sigma",
    weighting_scheme: str = "logit_normal",
    discrete_flow_shift: str = "",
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
    warmstart_checkpoint: Path | None = None,
    train_steps_override: int | None = None,
    output_name_override: str | None = None,
    output_dir_override: Path | None = None,
    generate_training_args_only: bool = False,
    logger: Callable[[str], None] = print,
    cancel_requested: Callable[[], bool] | None = None,
) -> None:
    python_exe = runtime_config.musubi_python
    backend_dir = Path(runtime_config.musubi_dir)
    training_dir = Path(runtime_config.training_dir)

    if python_exe is None or not python_exe.is_file():
        raise RuntimeError("Python executable was not found for the configured backend environment.")

    output_dir = (output_dir_override or training_dir / model_name / "output").resolve()
    output_dir.mkdir(parents=True, exist_ok=True)
    output_name = (output_name_override or "").strip() or _output_name_default(model_name)
    train_steps_for_run = train_steps_override if train_steps_override is not None else train_steps

    dataset_config = training_dir / model_name / "dataset.toml"

    timestep_sampling_value = (timestep_sampling or "sigma").strip().lower()
    if timestep_sampling_value not in MOSS_TIMESTEP_SAMPLING_CHOICES:
        raise RuntimeError(
            f"MOSS-Image timestep sampling must be one of: {', '.join(MOSS_TIMESTEP_SAMPLING_CHOICES)} "
            f"(got '{timestep_sampling_value}')."
        )
    weighting_scheme_value = (weighting_scheme or "none").strip().lower()
    if weighting_scheme_value not in MOSS_WEIGHTING_SCHEME_CHOICES:
        raise RuntimeError(
            f"MOSS-Image weighting scheme must be one of: {', '.join(MOSS_WEIGHTING_SCHEME_CHOICES)} "
            f"(got '{weighting_scheme_value}')."
        )
    blocks_to_swap = max(0, int(blocks_to_swap))
    if blocks_to_swap > MOSS_MAX_BLOCKS_TO_SWAP:
        raise RuntimeError(f"MOSS-Image blocks_to_swap must be at most {MOSS_MAX_BLOCKS_TO_SWAP}.")
    if blocks_to_swap > 0 and enable_gradient_checkpointing_cpu_offload:
        raise RuntimeError("MOSS-Image blocks_to_swap cannot be combined with CPU offload checkpointing.")

    # Step 1: Prepare dataset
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

    if do_cache_latents or do_cache_text:
        cleared_cache_dirs = clear_dataset_cache_directories(dataset_config, logger)
        if cleared_cache_dirs > 0:
            plural = "y" if cleared_cache_dirs == 1 else "ies"
            logger(f"  cache reset: cleared {cleared_cache_dirs} cache director{plural}")

    dataset_config_for_sd, masked_loss = _sd_scripts_dataset_config(dataset_config, logger)

    dit_path = require_model_file(runtime_config.dit, "MOSS-Image DiT")
    vae_path = require_model_file(runtime_config.vae, "MOSS-Image FLUX.2 VAE")
    text_encoder_path = require_model_file(runtime_config.text_encoder, "MOSS-Image Qwen3.5-9B Text Encoder")
    # sd-scripts detects pre-quantized *_int8_convrot checkpoints itself; no flags are passed.
    logger(
        f"  precision: DiT {'ConvRot int8' if _is_convrot_checkpoint(dit_path) else 'bf16'}, "
        f"Text Encoder {'ConvRot int8' if _is_convrot_checkpoint(text_encoder_path) else 'bf16'} (from model file names)"
    )

    if (do_cache_text or do_train) and not generate_training_args_only:
        _validate_moss_transformers_compatibility(python_exe, backend_dir)

    # Step 2: Cache latents
    if do_cache_latents:
        logger(f"[2/4] Caching latents: {model_name}")
        if cancel_requested and cancel_requested():
            raise TrainingCancelledError

        cache_latents_args = [
            str(python_exe),
            "-m",
            "tools.cache_latents",
            "--moss_image",
            "--dataset_config", str(dataset_config_for_sd),
            "--vae", str(vae_path),
        ]
        if masked_loss:
            cache_latents_args.append("--masked_loss")
        logger(f"  command: {format_command_for_log(cache_latents_args)}")
        try:
            run_command(
                cache_latents_args,
                cwd=backend_dir,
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
                "Latent caching failed for MOSS-Image.\n"
                "Verify the FLUX.2 VAE path in Settings.\n"
                f"Details: {exc}"
            ) from exc

    # Step 3: Cache text encoder outputs
    if do_cache_text:
        logger(f"[3/4] Caching text encoder outputs: {model_name}")
        if cancel_requested and cancel_requested():
            raise TrainingCancelledError

        cache_text_args = [
            str(python_exe),
            "-m",
            "tools.cache_text_encoder_outputs",
            "--moss_image",
            "--dataset_config", str(dataset_config_for_sd),
            "--text_encoder", str(text_encoder_path),
        ]
        if masked_loss:
            cache_text_args.append("--masked_loss")
        logger(f"  command: {format_command_for_log(cache_text_args)}")
        try:
            run_command(
                cache_text_args,
                cwd=backend_dir,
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
                "Text encoder caching failed for MOSS-Image.\n"
                "Verify the Qwen3.5-9B Text Encoder path in Settings.\n"
                f"Details: {exc}"
            ) from exc

    # Step 4: Train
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
        optimizer_arg = "Prodigy" if optimizer_key == "prodigy" else (optimizer_type or "adamw8bit").strip()
        learning_rate_for_run = "1" if optimizer_key == "prodigy" else learning_rate
        scheduler_key = str(lr_scheduler or "constant").strip().lower()
        warmup_steps = max(0, int(lr_warmup_steps))
        if scheduler_key == "constant" and warmup_steps > 0:
            logger("  lr_warmup_steps is ignored for constant scheduler; forcing to 0")
            warmup_steps = 0

        if enable_fp8_dit:
            logger("  fp8 note: MOSS-Image does not support FP8 base weights; use ConvRot int8 instead (FP8 ignored)")

        model_lines = [
            f"pretrained_model_name_or_path = {_toml_scalar(str(dit_path))}",
            f"vae = {_toml_scalar(str(vae_path))}",
            f"text_encoder = {_toml_scalar(str(text_encoder_path))}",
        ]
        data_output_lines = [
            f"dataset_config = {_toml_scalar(str(dataset_config_for_sd))}",
            f"output_dir = {_toml_scalar(str(output_dir))}",
            f"output_name = {_toml_scalar(output_name)}",
            "save_model_as = \"safetensors\"",
        ]
        selected_network_module, is_lokr = _network_settings(network_type)
        network_lines = [
            f"network_module = {_toml_scalar(selected_network_module)}",
            f"network_dim = {network_dim}",
            f"network_alpha = {network_alpha}",
            "network_train_unet_only = true",
        ]
        if is_lokr and lokr_factor != -1:
            network_lines.append(f"network_args = {_toml_list([f'factor={lokr_factor}'])}")

        optimization_lines = [
            f"optimizer_type = {_toml_scalar(optimizer_arg)}",
            f"learning_rate = {learning_rate_for_run}",
            f"lr_scheduler = {_toml_scalar(scheduler_key)}",
            f"lr_warmup_steps = {warmup_steps}",
            f"gradient_accumulation_steps = {max(1, int(gradient_accumulation_steps))}",
            f"max_train_steps = {train_steps_for_run}",
            f"timestep_sampling = {_toml_scalar(timestep_sampling_value)}",
            f"weighting_scheme = {_toml_scalar(weighting_scheme_value)}",
        ]
        if timestep_sampling_value == "sigma" and weighting_scheme_value == "logit_normal":
            # Reproduces the MOSS-Image pre-training timestep distribution (sd-scripts docs).
            optimization_lines.extend(["logit_mean = -1.09", "logit_std = 0.95"])
        discrete_flow_shift_str = (discrete_flow_shift or "").strip()
        if discrete_flow_shift_str:
            optimization_lines.append(f"discrete_flow_shift = {float(discrete_flow_shift_str)}")
        if optimizer_args.strip():
            parsed = shlex.split(optimizer_args)
            if parsed:
                optimization_lines.append(f"optimizer_args = {_toml_list(parsed)}")
        if unet_lr.strip():
            optimization_lines.append(f"unet_lr = {float(unet_lr.strip())}")

        resolved_workers = max_data_loader_n_workers
        if resolved_workers is None:
            resolved_workers = _recommended_dataloader_workers()
        else:
            resolved_workers = max(1, int(resolved_workers))

        runtime_lines = [
            'mixed_precision = "bf16"',
            "cache_latents = true",
            "cache_latents_to_disk = true",
            "cache_text_encoder_outputs = true",
            "cache_text_encoder_outputs_to_disk = true",
            f"gradient_checkpointing = {'true' if enable_gradient_checkpointing else 'false'}",
            f"cpu_offload_checkpointing = {'true' if enable_gradient_checkpointing_cpu_offload else 'false'}",
            f"blocks_to_swap = {blocks_to_swap}",
            f"compile = {'true' if enable_compile_optimizations else 'false'}",
            f"cuda_allow_tf32 = {'true' if enable_cuda_allow_tf32 else 'false'}",
            f"cuda_cudnn_benchmark = {'true' if enable_cuda_cudnn_benchmark else 'false'}",
            "persistent_data_loader_workers = true",
            f"max_data_loader_n_workers = {resolved_workers}",
        ]
        if masked_loss:
            runtime_lines.append("masked_loss = true")
        checkpoint_lines = [
            f"save_every_n_steps = {save_every_n_steps}",
            "save_state = true",
            "save_state_on_train_end = true",
            "seed = 42",
        ]

        restore_lines: list[str] = []
        if resume_state_dir is not None:
            restore_lines.append(f"resume = {_toml_scalar(str(resume_state_dir))}")
        if warmstart_checkpoint is not None:
            restore_lines.append(f"network_weights = {_toml_scalar(str(warmstart_checkpoint))}")

        logging_lines: list[str] = []
        if enable_training_logging and logging_dir is not None:
            logging_lines.extend(
                [
                    f"log_with = {_toml_scalar(log_backend)}",
                    f"logging_dir = {_toml_scalar(str(logging_dir))}",
                ]
            )
            if tracker_name:
                logging_lines.append(f"log_tracker_name = {_toml_scalar(tracker_name)}")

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
            launch_args = build_config_file_command(python_exe, "moss_image_train_network.py", train_config_path)
            logger(f"  command: {format_command_for_log(launch_args)}")
            try:
                run_command(
                    launch_args,
                    cwd=backend_dir,
                    cancel_requested=cancel_requested,
                    logger=logger,
                    stream_to_logger=stream_training_output,
                    stream_mode="train_progress",
                    inherit_io=not stream_training_output,
                )
            except TrainingCancelledError:
                raise
            except Exception as exc:
                raise RuntimeError(
                    "Training launch failed for MOSS-Image.\n"
                    "Verify MOSS-Image model paths in Settings.\n"
                    f"Details: {exc}"
                ) from exc

    logger("")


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
    lr_scheduler: str,
    lr_warmup_steps: int,
    gradient_accumulation_steps: int,
    unet_lr: str,
    enable_compile_optimizations: bool,
    enable_cuda_allow_tf32: bool,
    enable_cuda_cudnn_benchmark: bool,
    enable_fp8_dit: bool,
    enable_gradient_checkpointing: bool,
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
    blocks_to_swap: int = 0,
    timestep_sampling: str = "sigma",
    weighting_scheme: str = "logit_normal",
    discrete_flow_shift: str = "",
    max_data_loader_n_workers: int | None = None,
    generate_training_args_only: bool = False,
    save_every_n_steps: int = DEFAULT_SAVE_EVERY_N_STEPS,
    cancel_requested: Callable[[], bool] | None = None,
    on_error: Callable[[str], None] | None = None,
) -> int:
    def _fail(message: str) -> int:
        logger(message)
        if on_error:
            on_error(message)
        return JOB_EXIT_FAILED

    if not dataset_name.strip():
        return _fail("No dataset selected for job.")
    if not output_name.strip():
        return _fail("Output name is required for job.")
    if not (do_prep_dataset or do_cache_latents or do_cache_text or do_train or generate_training_args_only):
        return _fail("No steps selected.")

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
        return _fail(
            f"Progress metadata reports step {progress_step}, but no resume state/checkpoint was found "
            f"for '{output_name_resolved}'. Refusing to start from step 0. "
            "Reset the job for a fresh run or restore resume artifacts."
        )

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
            lr_scheduler=lr_scheduler,
            lr_warmup_steps=lr_warmup_steps,
            gradient_accumulation_steps=gradient_accumulation_steps,
            unet_lr=unet_lr,
            blocks_to_swap=blocks_to_swap,
            timestep_sampling=timestep_sampling,
            weighting_scheme=weighting_scheme,
            discrete_flow_shift=discrete_flow_shift,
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
