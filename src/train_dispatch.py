"""Pick the trainer function for a saved job. The browser queue is the only caller."""
from __future__ import annotations

from .train_flux2 import run_job as _run_job_flux2
from .train_krea2 import run_job as _run_job_krea2
from .train_ltx import run_job as _run_job_ltx
from .train_minimax import run_job as _run_job_minimax
from .train_moss import run_job as _run_job_moss
from .train_qwen import run_job as _run_job_qwen
from .train_sdxl import run_job as _run_job_sdxl
from .train_wan import run_job as _run_job_wan
from .train_zimage import run_job as _run_job_zimage

_KLEIN_MODELS = {"flux2-dev", "klein-base-9b", "klein-9b", "klein-base-4b", "klein-4b"}
_SDXL_MODELS = {"sdxl", "pony", "illustrious"}
_LTX_MODELS = {"ltx-2.3"}
_WAN_MODELS = {
    "wan2.1-t2v-14b",
    "wan2.1-i2v-720p-14b",
    "wan2.1-i2v-480p-14b",
    "wan2.2-t2v-14b",
    "wan2.2-i2v-720p-14b",
    "wan2.2-i2v-480p-14b",
}
_ZIMAGE_MODELS = {"zimage-de-turbo"}
_QWEN_MODELS = {
    "qwen-image",
    "qwen-image-edit",
    "qwen-image-edit-2509",
    "qwen-image-edit-2511",
    "qwen-image-layered",
}
_KREA2_MODELS = {"krea2"}
_MINIMAX_MODELS = {"minimax-h3"}
_MOSS_MODELS = {"moss-image"}


def run_job_for_model(model_name: str):
    if model_name in _KLEIN_MODELS:
        return _run_job_flux2
    if model_name in _SDXL_MODELS:
        return _run_job_sdxl
    if model_name in _LTX_MODELS:
        return _run_job_ltx
    if model_name in _WAN_MODELS:
        return _run_job_wan
    if model_name in _ZIMAGE_MODELS:
        return _run_job_zimage
    if model_name in _QWEN_MODELS:
        return _run_job_qwen
    if model_name in _KREA2_MODELS:
        return _run_job_krea2
    if model_name in _MINIMAX_MODELS:
        return _run_job_minimax
    if model_name in _MOSS_MODELS:
        return _run_job_moss
    return None


def moss_run_job_kwargs(job: dict[str, str]) -> dict[str, object]:
    return {
        "timestep_sampling": str(job.get("timestep_sampling", "sigma") or "sigma"),
        "weighting_scheme": str(job.get("weighting_scheme", "logit_normal") or "logit_normal"),
        "discrete_flow_shift": str(job.get("discrete_flow_shift", "") or ""),
    }
