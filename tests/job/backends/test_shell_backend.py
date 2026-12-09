# Copyright (C) 2025 National Institute of Advanced Industrial Science and Technology (AIST)
# SPDX-License-Identifier: MIT

from pathlib import Path
import shlex
import subprocess
import sys

from omegaconf import OmegaConf

import pytest

from aiaccel.job.apps.local import LocalBackend
from aiaccel.job.backends.shell_backend import ShellArguments


def test_format_command() -> None:
    args = ShellArguments(mode="cpu", command=["echo", "hello world", "$HOME"])
    backend = LocalBackend(args, OmegaConf.create({"cpu": {"job": "{command}"}}))

    assert shlex.split(backend._format_command()) == args.command


def test_generate_array_command() -> None:
    args = ShellArguments(mode="cpu-array", n_tasks=5, n_procs=3)
    backend = LocalBackend(args, OmegaConf.create({}))
    command = backend._generate_array_command(
        shlex.join(["bash", "-c", 'echo "$TASK_INDEX:$TASK_STEPSIZE"']), start_index="1", n_tasks_per_proc=2
    )

    result = subprocess.run(["bash", "-c", command], capture_output=True, text=True, check=True)
    assert sorted(result.stdout.splitlines()) == ["1:2", "3:2", "5:2"]


def test_write_job_script(tmp_path: Path) -> None:
    args = ShellArguments(log_filename=tmp_path / "nested" / "test log.log")
    backend = LocalBackend(args, OmegaConf.create({}))
    script = "#! /bin/bash\necho hello\n"

    path = backend._job_script_path()
    backend._write_job_script(script, path)

    assert path == args.log_filename.with_suffix(".sh")
    assert path.read_text() == script


@pytest.mark.parametrize("source", ["argument", "environment"])
def test_config_from_cli(source: str, tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    path = tmp_path / "custom.yaml"
    path.write_text("_base_: ${resolve_pkg_path:aiaccel.job.apps.config}/local.yaml\ncpu-array:\n  n_procs: 7\n")
    monkeypatch.delenv("AIACCEL_JOB_CONFIG", raising=False)
    argv = ["aiaccel-job"]
    if source == "argument":
        argv += ["--config", str(path)]
    else:
        monkeypatch.setenv("AIACCEL_JOB_CONFIG", str(path))
    monkeypatch.setattr(sys, "argv", argv + ["cpu", "--n_tasks=10", "test.log", "true"])

    backend = LocalBackend.from_cli()

    assert backend.args.mode == "cpu-array"
    assert backend.args.n_procs == 7
