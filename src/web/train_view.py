"""What the page shows while a job trains.

The numbers come from the trainer's own console line and from this machine.
No second logger, and no outside app.
"""
from __future__ import annotations

import re
import shutil
import subprocess
from pathlib import Path

_ANSI = re.compile(r"\x1b\[[0-?]*[ -/]*[@-~]")
_BAR = re.compile(
    r"(?P<step>\d+)\s*/\s*(?P<total>\d+)\s+\[[^\]<]*<(?P<eta>[^,\]]+),\s*"
    r"(?P<speed>[0-9]+(?:\.[0-9]+)?)(?P<unit>it/s|s/it)"
)
_LOSS = re.compile(r"(?:avr_loss|loss)=([-+0-9.eE]+)")
_LR = re.compile(r"(?:^|[\s,])lr=([-+0-9.eE]+)")
_EPOCH = re.compile(r"epoch\s+(\d+)\s*/\s*(\d+)", re.I)
_SKIP = re.compile(r"\b(?:sampling|sample|preview)\b", re.I)


def parse_progress_line(line: str) -> dict[str, object] | None:
    """A tqdm training line, or None when the line is not one."""
    clean = _ANSI.sub("", line or "").replace("\r", " ").strip()
    if not clean or _SKIP.search(clean):
        return None
    match = _BAR.search(clean)
    if match is None:
        return None
    total = int(match.group("total"))
    step = int(match.group("step"))
    if total <= 0 or step < 0:
        return None
    loss = _LOSS.search(clean)
    lr = _LR.search(clean)
    epoch = _EPOCH.search(clean)
    percent = min(100.0, 100.0 * step / total)
    result: dict[str, object] = {
        "step": step,
        "total_steps": total,
        "percent": round(percent, 1),
        "eta": match.group("eta").strip(),
        "speed": f"{match.group('speed')} {match.group('unit')}",
        "loss": loss.group(1) if loss else "",
        "lr": lr.group(1) if lr else "",
    }
    if epoch:
        result["epoch"] = int(epoch.group(1))
        result["total_epochs"] = int(epoch.group(2))
    return result


def _meminfo() -> list[int]:
    text = Path("/proc/meminfo").read_text(encoding="utf-8")
    values: dict[str, int] = {}
    for line in text.splitlines():
        key, _, rest = line.partition(":")
        number = rest.strip().split()
        if number and number[0].isdigit():
            values[key] = int(number[0]) * 1024
    total = values.get("MemTotal", 0)
    available = values.get("MemAvailable", 0)
    if not total:
        return [0, 0]
    return [max(0, total - available), total]


def _nvidia() -> dict[str, object] | None:
    binary = shutil.which("nvidia-smi")
    if not binary:
        return None
    try:
        completed = subprocess.run(
            [
                binary,
                "--query-gpu=name,utilization.gpu,temperature.gpu,memory.used,memory.total",
                "--format=csv,noheader,nounits",
            ],
            check=False,
            capture_output=True,
            text=True,
            timeout=2,
        )
    except (OSError, subprocess.TimeoutExpired):
        return None
    if completed.returncode != 0 or not completed.stdout.strip():
        return None
    row = completed.stdout.strip().splitlines()[0].split(",")
    if len(row) < 5:
        return None
    name, util, temp, used, total = (part.strip() for part in row[:5])

    def number(raw: str) -> float | None:
        try:
            return float(raw)
        except ValueError:
            return None

    used_n = number(used)
    total_n = number(total)
    mib = 1024 * 1024
    return {
        "name": name,
        "util": number(util),
        "temp": number(temp),
        "vram": [int(used_n * mib), int(total_n * mib)] if used_n is not None and total_n is not None else [0, 0],
    }


def machine_status() -> dict[str, object]:
    gpu = _nvidia()
    return {"gpu": gpu, "ram": _meminfo()}
