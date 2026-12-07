from __future__ import annotations

import os
import shutil
import subprocess
import tempfile
import unittest
from pathlib import Path

from packaging.requirements import Requirement


ROOT = Path(__file__).resolve().parents[1]


class LinuxSetupTests(unittest.TestCase):
    def setUp(self) -> None:
        self.temporary = tempfile.TemporaryDirectory()
        self.addCleanup(self.temporary.cleanup)
        self.root = Path(self.temporary.name)
        for name in ("Setup.sh", "Launch.sh", "Launch-Desktop.sh", "requirements.txt"):
            shutil.copyfile(ROOT / name, self.root / name)
        self.bin = self.root / "fake-bin"
        self.bin.mkdir()
        python = self.bin / "python3.12"
        python.write_text("""#!/usr/bin/env bash
set -eu
if [[ "${1:-}" == "-m" && "${2:-}" == "venv" ]]; then
    mkdir -p venv/bin
    cp "$0" venv/bin/python
elif [[ "${1:-}" == "-m" && "${2:-}" == "pip" ]]; then
    printf '%s\\n' "$*" >> "$TEST_LOG"
    if [[ "${3:-}" == "install" && "${4:-}" == "-r" ]]; then
        cp "$5" "$TEST_REQUIREMENTS"
    fi
elif [[ "${1:-}" == "-c" ]]; then
    if [[ "$2" == *'sys.version_info.major'* ]]; then
        echo 3.12.0
    elif [[ "$2" == *'import torch, torchvision, torchaudio'* && "${FAIL_TORCH_AFTER_INSTALL:-0}" == 1 && -f "$TEST_REQUIREMENTS" ]]; then
        exit 1
    elif [[ "$2" == *'ctypes.CDLL'* && "${FAIL_CUDA_CHECK:-0}" == 1 ]]; then
        echo "mock missing CUDA library" >&2
        exit 1
    fi
fi
""")
        python.chmod(0o755)
        self.env = {
            **os.environ,
            "PATH": f"{self.bin}:{os.environ['PATH']}",
            "TEST_LOG": str(self.root / "pip.log"),
            "TEST_REQUIREMENTS": str(self.root / "installed-requirements.txt"),
        }

    def run_setup(self, *args: str, **environment: str) -> subprocess.CompletedProcess[str]:
        return subprocess.run(
            ["bash", str(self.root / "Setup.sh"), *args], cwd=self.root,
            env={**self.env, **environment}, text=True, capture_output=True, check=False,
        )

    def test_cuda12_requirement_applies_only_to_supported_linux_architectures(self) -> None:
        line = next(line for line in (ROOT / "requirements.txt").read_text().splitlines()
                    if line.startswith("nvidia-cublas-cu12"))
        requirement = Requirement(line)
        self.assertTrue(requirement.marker.evaluate({"sys_platform": "linux", "platform_machine": "x86_64"}))
        self.assertTrue(requirement.marker.evaluate({"sys_platform": "linux", "platform_machine": "aarch64"}))
        self.assertFalse(requirement.marker.evaluate({"sys_platform": "win32", "platform_machine": "AMD64"}))
        self.assertFalse(requirement.marker.evaluate({"sys_platform": "linux", "platform_machine": "riscv64"}))
        self.assertIn("12.9.3.13", requirement.specifier)
        self.assertNotIn("13.0", requirement.specifier)

    def test_non_executable_setup_installs_filtered_requirements_for_all_profiles(self) -> None:
        self.assertFalse(os.access(self.root / "Setup.sh", os.X_OK))
        for profile in ("cu124", "cu128", "cu130"):
            with self.subTest(profile=profile):
                result = self.run_setup("--cuda", profile)
                self.assertEqual(result.returncode, 0, result.stderr)
                self.assertIn(f"CUDA profile: {profile}", result.stdout)
                installed = (self.root / "installed-requirements.txt").read_text()
                self.assertIn("nvidia-cublas-cu12", installed)
                self.assertNotIn("triton-windows", installed)
                self.assertNotIn("tensorflow>=", installed)
                self.assertIn("Start the web app with: bash Launch.sh", result.stdout)

    def test_missing_whisper_cuda_library_is_reported_as_warning(self) -> None:
        result = self.run_setup("--cuda", "cu130", FAIL_CUDA_CHECK="1")
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertIn("Whisper CUDA libraries could not be loaded", result.stderr)
        self.assertIn("mock missing CUDA library", result.stderr)

    def test_setup_fails_if_requirements_change_the_selected_torch_stack(self) -> None:
        result = self.run_setup("--cuda", "cu128", FAIL_TORCH_AFTER_INSTALL="1")
        self.assertNotEqual(result.returncode, 0)
        self.assertIn("Torch stack no longer matches cu128", result.stderr)
        self.assertNotIn("Setup complete.", result.stdout)

    def test_help_and_invalid_arguments_do_not_create_environment(self) -> None:
        result = self.run_setup("--help")
        self.assertEqual(result.returncode, 0)
        self.assertIn("bash Setup.sh", result.stdout)
        for args in (("--cuda", "bad"), ("--sage-wheel", "missing.whl"), ("--cuda",)):
            with self.subTest(args=args):
                result = self.run_setup(*args)
                self.assertNotEqual(result.returncode, 0)
                self.assertTrue(result.stderr)
                self.assertFalse((self.root / "venv").exists())

    def test_non_executable_launchers_explain_how_to_run_setup(self) -> None:
        for name in ("Launch.sh", "Launch-Desktop.sh"):
            with self.subTest(name=name):
                self.assertFalse(os.access(self.root / name, os.X_OK))
                result = subprocess.run(
                    ["bash", str(self.root / name)], cwd=self.root,
                    env=self.env, text=True, capture_output=True, check=False,
                )
                self.assertNotEqual(result.returncode, 0)
                self.assertIn("bash Setup.sh", result.stderr)


if __name__ == "__main__":
    unittest.main()
