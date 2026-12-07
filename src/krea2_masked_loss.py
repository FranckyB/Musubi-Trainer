"""Opt-in Krea2 masked loss without modifying the separately installed trainer."""
from __future__ import annotations

import hashlib
import inspect
import logging
import sys
import tempfile
import tomllib
from pathlib import Path
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    import torch

if __name__ == "__main__":
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.dataset_masks import MASK_DIR_NAME, conditioning_dir_for_images, is_mask_sidecar

MASK_KEY = "krea2_loss_mask"
IMAGE_EXTENSIONS = {".png", ".jpg", ".jpeg", ".webp", ".bmp", ".avif", ".jxl"}
logger = logging.getLogger(__name__)


def mask_sources(dataset_config: Path) -> list[tuple[Path, Path, Path]]:
    """Validate every image/mask pair and return (image, mask, cache directory)."""
    from PIL import Image

    with dataset_config.open("rb") as file:
        config = tomllib.load(file)
    general = config.get("general", {})
    sources: list[tuple[Path, Path, Path]] = []
    seen: set[tuple[Path, str]] = set()
    for entry in config.get("datasets", []):
        settings = {**general, **entry}
        if not settings.get("image_directory") or any(settings.get(key) for key in (
            "video_directory", "image_jsonl_file", "control_directory", "multiple_target",
        )):
            raise RuntimeError("Experimental Krea2 masked loss supports plain image-directory datasets only.")
        directory = Path(settings["image_directory"])
        if not directory.is_absolute():
            directory = Path.cwd() / directory
        cache = Path(settings.get("cache_directory") or directory)
        if not cache.is_absolute():
            cache = Path.cwd() / cache
        root = directory.parent if directory.name == "images" else directory
        conditioning_dir_for_images(directory)
        images = sorted(path for path in directory.iterdir() if path.is_file()
                        and path.suffix.lower() in IMAGE_EXTENSIONS and not is_mask_sidecar(path))
        if not images:
            raise RuntimeError(f"Krea2 masked loss: no images in {directory}.")
        for image in images:
            key = (cache.resolve(), image.stem)
            if key in seen:
                raise RuntimeError(f"Krea2 masked loss: duplicate cache stem {image.stem!r}. Use separate cache directories.")
            seen.add(key)
            mask = root / MASK_DIR_NAME / f"{image.stem}.png"
            if not mask.is_file():
                raise RuntimeError(f"Krea2 masked loss requires a mask for every image: missing {mask}.")
            with Image.open(image) as photo, Image.open(mask) as weights:
                if photo.getexif().get(274, 1) != 1:
                    raise RuntimeError(f"Normalize EXIF orientation of {image} and regenerate its mask before masked training.")
                if weights.mode != "L":
                    raise RuntimeError(f"Krea2 mask {mask} has mode {weights.mode}; expected grayscale (L).")
                if weights.size != photo.size:
                    raise RuntimeError(
                        f"Krea2 mask {mask} has size {weights.size}; expected image size {photo.size}. "
                        "Preserve your edits: back up the mask and align it to the source image, rather than regenerating it."
                    )
            sources.append((image, mask, cache))
    if not sources:
        raise RuntimeError("Krea2 masked loss requires at least one image dataset.")
    return sources


def latent_mask(mask_path: Path, bucket_size: tuple[int, int], latent_size: tuple[int, int]) -> torch.Tensor:
    import numpy as np
    import torch
    import torch.nn.functional as F
    from PIL import Image
    from musubi_tuner.dataset.media_utils import resize_image_to_bucket

    with Image.open(mask_path) as image:
        resized = resize_image_to_bucket(image, bucket_size)
    # Use the trainer's exact resize and center crop before area averaging to the VAE grid.
    values = torch.from_numpy(np.asarray(resized, dtype=np.float32).copy()) / 255.0
    return F.interpolate(values[None, None], size=latent_size, mode="area")[0].unsqueeze(1).contiguous()


def prepare_mask_caches(dataset_config: Path) -> int:
    import torch
    from PIL import Image
    from safetensors import safe_open
    from safetensors.torch import load_file, save_file
    from musubi_tuner.dataset.bucket import BucketSelector
    from musubi_tuner.dataset.architectures import ARCHITECTURE_KREA2

    sources = mask_sources(dataset_config)
    with dataset_config.open("rb") as file:
        config = tomllib.load(file)
    selectors = {}
    general = config.get("general", {})
    for entry in config["datasets"]:
        settings = {**general, **entry}
        directory = Path(settings["image_directory"])
        cache = Path(settings.get("cache_directory") or directory).resolve()
        selectors[cache] = BucketSelector(
            (settings["resolution"], settings["resolution"]) if isinstance(settings.get("resolution"), int)
            else tuple(settings.get("resolution", [960, 544])),
            settings.get("enable_bucket", False), settings.get("bucket_no_upscale", False),
            ARCHITECTURE_KREA2,
        )

    expected: set[Path] = set()
    plans = []
    for image, mask, cache in sources:
        with Image.open(image) as photo:
            width, height = photo.size
        path = cache / f"{image.stem}_{width:04d}x{height:04d}_{ARCHITECTURE_KREA2}.safetensors"
        expected.add(path.resolve())
        if not path.is_file():
            raise RuntimeError(f"Missing Krea2 latent cache {path}. Run Cache latents first.")
        bucket = selectors[cache.resolve()].get_bucket_resolution((width, height))
        with image.open("rb") as file:
            image_digest = hashlib.file_digest(file, "sha256").hexdigest()
        with safe_open(str(path), framework="pt", device="cpu") as file:
            metadata = file.metadata() or {}
            prior_digest = metadata.get("musubi_trainer_mask_image_sha256")
            if (prior_digest is not None and prior_digest != image_digest) or (
                prior_digest is None and image.stat().st_mtime_ns > path.stat().st_mtime_ns
            ):
                raise RuntimeError(f"Source image changed for Krea2 cache {path}. Re-cache latents before masked training.")
            keys = [key for key in file.keys() if key.startswith("latents_") and not key.startswith("latents_control_")]
            if len(keys) != 1:
                raise RuntimeError(f"Unsupported Krea2 latent cache {path}: expected one latent tensor.")
            shape = file.get_slice(keys[0]).get_shape()
        if len(shape) != 4 or shape[1] != 1 or (shape[-1] * 8, shape[-2] * 8) != bucket:
            raise RuntimeError(f"Krea2 cache {path} does not match current buckets. Re-cache latents before masked training.")
        plans.append((path, mask, bucket, (shape[-2], shape[-1]), image_digest))
    for cache in {cache for _, _, cache in sources}:
        stale = {path.resolve() for path in cache.glob(f"*_{ARCHITECTURE_KREA2}.safetensors")} - expected
        if stale:
            raise RuntimeError(f"Unexpected/stale Krea2 caches in {cache}. Re-cache latents before masked training.")

    for path, mask, bucket, size, image_digest in plans:
        weights = latent_mask(mask, bucket, size)
        if not torch.isfinite(weights).all() or weights.min() < 0 or weights.max() > 1:
            raise RuntimeError(f"Invalid latent mask values for {mask}.")
        if weights.max() == 0:
            logger.warning("Krea2 mask %s is all black after cropping; this image contributes zero loss.", mask)
        tensors = load_file(str(path))
        tensors[MASK_KEY] = weights
        with safe_open(str(path), framework="pt", device="cpu") as file:
            metadata = file.metadata() or {}
        metadata["musubi_trainer_mask_image_sha256"] = image_digest
        temporary = None
        try:
            with tempfile.NamedTemporaryFile(dir=path.parent, suffix=".safetensors", delete=False) as file:
                temporary = Path(file.name)
            save_file(tensors, str(temporary), metadata=metadata)
            temporary.replace(path)
        finally:
            if temporary is not None:
                temporary.unlink(missing_ok=True)
    logger.info("Prepared %d aligned Krea2 loss masks; white=1, black=0, grayscale=partial weight.", len(plans))
    return len(plans)


def masked_mse(prediction: torch.Tensor, target: torch.Tensor, mask: torch.Tensor,
               weighting: torch.Tensor | None = None, *, normalize: bool = False) -> torch.Tensor:
    import torch
    import torch.nn.functional as F

    expected = (prediction.shape[0], 1, 1, *prediction.shape[-2:])
    if prediction.ndim != 5 or prediction.shape != target.shape or tuple(mask.shape) != expected:
        raise RuntimeError(f"Krea2 masked loss shape mismatch: pred={prediction.shape}, target={target.shape}, mask={mask.shape}.")
    mask = mask.to(device=prediction.device, dtype=torch.float32)
    if not torch.isfinite(mask).all() or mask.min() < 0 or mask.max() > 1:
        raise RuntimeError("Krea2 loss masks must contain finite weights in [0, 1]. Re-cache masks.")
    if normalize:
        mask = mask / mask.mean(dim=(1, 2, 3, 4), keepdim=True).clamp_min(1e-8)
    loss = F.mse_loss(prediction.float(), target.float(), reduction="none") * mask
    if weighting is not None:
        loss = loss * weighting.float()
    return loss.mean()


def masked_trainer_class(base):
    expected = ("self", "args", "accelerator", "transformer", "network", "batch", "latents",
                "noise", "noise_scheduler", "dit_dtype", "network_dtype", "sample_resources", "global_step")
    if tuple(inspect.signature(base.process_batch).parameters) != expected:
        raise RuntimeError("Installed Musubi process_batch API changed; update Krea2 masked-loss compatibility before training.")

    class MaskedKrea2Trainer(base):
        def process_batch(self, args, accelerator, transformer, network, batch, latents, noise,
                          noise_scheduler, dit_dtype, network_dtype, sample_resources, global_step):
            from musubi_tuner.training.timesteps import compute_loss_weighting_for_sd3

            if not args.masked_loss:
                return super().process_batch(
                    args, accelerator, transformer, network, batch, latents, noise, noise_scheduler,
                    dit_dtype, network_dtype, sample_resources, global_step,
                )
            if MASK_KEY not in batch:
                raise RuntimeError("Missing Krea2 loss mask in batch. Launch masked training through Musubi-Trainer.")
            noisy_input, timesteps = self.get_noisy_model_input_and_timesteps(
                args, noise, latents, batch["timesteps"], noise_scheduler, accelerator.device, dit_dtype,
            )
            output = self.call_dit(args, accelerator, transformer, latents, batch, noise, noisy_input, timesteps, network_dtype)
            weighting = compute_loss_weighting_for_sd3(
                args.weighting_scheme, noise_scheduler, timesteps, timesteps.device, dit_dtype,
            )
            loss = masked_mse(output.pred, output.target, batch[MASK_KEY], weighting,
                              normalize=args.krea2_normalize_mask_loss)
            return loss, {}

    return MaskedKrea2Trainer


def main() -> None:
    from musubi_tuner.krea2_train_network import (
        Krea2NetworkTrainer, krea2_setup_parser, setup_parser_common, read_config_from_file,
    )

    logging.basicConfig(level=logging.INFO)
    parser = krea2_setup_parser(setup_parser_common())
    parser.add_argument("--masked_loss", action="store_true", help="Experimental grayscale Krea2 loss masks.")
    parser.add_argument("--krea2_normalize_mask_loss", action="store_true",
                        help="Normalize mask weights per image so foreground area does not reduce loss strength.")
    args = read_config_from_file(parser.parse_args(), parser)
    trainer_class = masked_trainer_class(Krea2NetworkTrainer)
    if args.masked_loss:
        prepare_mask_caches(Path(args.dataset_config))
        logger.info("Krea2 mask loss normalization: %s", "per-image" if args.krea2_normalize_mask_loss else "off")
    args.dit_dtype = "bfloat16"
    if args.vae_dtype is None:
        args.vae_dtype = "bfloat16"
    trainer_class().train(args)


if __name__ == "__main__":
    main()
