# Copyright (C) 2025 National Institute of Advanced Industrial Science and Technology (AIST)
# SPDX-License-Identifier: MIT

from typing_extensions import Self

from argparse import ArgumentParser
import sys
from pathlib import Path

import pytest
from omegaconf import OmegaConf

from aiaccel.job.apps._utils.backend import JobArguments, JobBackend
from aiaccel.job.apps._utils.shell_backend import ShellArguments, ShellBackend
from aiaccel.job.apps.local import LocalBackend
from aiaccel.job.apps.pbs import PBSBackend
from aiaccel.job.apps.slurm import SlurmBackend


def test_parser_defaults(capsys: pytest.CaptureFixture[str], tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    config = OmegaConf.create(
        {
            "walltime": "2:0:0",
            "cpu-array": {"n_tasks_per_proc": 12, "n_procs": 3},
            "gpu-array": {"n_tasks_per_proc": 16, "n_procs": 4},
            "mpi": {"n_nodes": 2},
        }
    )

    config_path = tmp_path / "config.yaml"
    OmegaConf.save(config, config_path)
    monkeypatch.setattr(sys, "argv", ["local", "--config", str(config_path), "gpu", "--n_tasks", "20", "test.log", "echo"])

    backend = LocalBackend.from_cli()
    args = backend.args

    assert args.mode == "gpu-array"
    assert args.n_tasks == 20
    assert args.walltime == "2:0:0"
    assert args.n_tasks_per_proc == 16
    assert args.n_procs == 4

    monkeypatch.setattr(sys, "argv", ["local", "--config", str(config_path), "gpu", "--help"])
    with pytest.raises(SystemExit) as exc_info:
        LocalBackend.from_cli()
    assert exc_info.value.code == 0
    assert "default: 16" in capsys.readouterr().out


@pytest.mark.parametrize(("mode", "extra", "expected"), [
    ("cpu", [], "cpu"),
    ("gpu", [], "gpu"),
    ("cpu", ["--n_tasks", "2"], "cpu-array"),
    ("gpu", ["--n_tasks", "2"], "gpu-array"),
    ("mpi", ["--n_procs", "2"], "mpi"),
    ("train", ["--n_gpus", "2"], "train"),
])
def test_modes(tmp_path: Path, monkeypatch: pytest.MonkeyPatch, mode: str, extra: list[str], expected: str) -> None:
    config = OmegaConf.create(
        {
            "walltime": None,
            "cpu-array": {"n_tasks_per_proc": None, "n_procs": 2},
            "gpu-array": {"n_tasks_per_proc": None, "n_procs": 2},
            "mpi": {"n_nodes": None},
        }
    )

    config_path = tmp_path / "config.yaml"
    OmegaConf.save(config, config_path)

    monkeypatch.setattr(sys, "argv", ["local", "--config", str(config_path), mode, *extra, "test.log", "echo"])
    backend = LocalBackend.from_cli()

    assert backend.args.mode == expected


def test_local_backend(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    config = OmegaConf.create(
        {
            "walltime": None,
            "script_prologue": "",
            "cpu": {"job": "{command}"},
            "cpu-array": {"job": "{command}", "n_tasks_per_proc": None, "n_procs": 2},
            "gpu-array": {"n_tasks_per_proc": None, "n_procs": 2},
            "mpi": {"n_nodes": None},
        }
    )

    config_path = tmp_path / "config.yaml"
    OmegaConf.save(config, config_path)

    log = tmp_path / "single.log"
    monkeypatch.setattr(sys, "argv", ["local", "--config", str(config_path), "cpu", str(log), "echo", "hello"])
    backend = LocalBackend.from_cli()
    backend.run()

    assert "hello" in log.read_text()

    log = tmp_path / "array.log"
    monkeypatch.setattr(
        sys, "argv", ["local", "--config", str(config_path), "cpu", "--n_tasks", "2", str(log), "echo", "hello"]
    )
    backend = LocalBackend.from_cli()
    backend.run()

    assert (tmp_path / "array.1.log").exists()
    assert (tmp_path / "array.2.log").exists()


def test_status_files(tmp_path: Path) -> None:
    status = tmp_path / "test.out"
    backend = PBSBackend(ShellArguments(), OmegaConf.create({"use_scandir": False}))

    status.write_text("0")
    backend._wait_for_status_files([status])
    assert not status.exists()

    status.write_text("3")
    with pytest.raises(RuntimeError, match="Job failed with 3"):
        backend._wait_for_status_files([status])


@pytest.mark.parametrize("backend_cls", [LocalBackend, PBSBackend, SlurmBackend])
@pytest.mark.parametrize("array", [False, True])
def test_prepare_command(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, backend_cls: type[ShellBackend], array: bool
) -> None:
    config = OmegaConf.create(
        {
            "walltime": None,
            "cpu": {"job": "exec {command}"},
            "cpu-array": {"job": "exec {command}", "n_tasks_per_proc": 2, "n_procs": 2},
            "gpu-array": {"n_tasks_per_proc": 2, "n_procs": 2},
            "mpi": {"n_nodes": None},
        }
    )
    config_path = tmp_path / "config.yaml"
    OmegaConf.save(config, config_path)

    extra = ["--n_tasks", "4"] if array else []
    monkeypatch.setattr(
        sys, "argv", ["job", "--config", str(config_path), "cpu", *extra, "test.log", "echo", "hello world"]
    )
    backend = backend_cls.from_cli()

    command = backend._prepare_command()

    assert "exec echo 'hello world'" in command
    if array:
        assert "for LOCAL_PROC_INDEX in {1..2}" in command
        assert "TASK_STEPSIZE=2" in command
    elif backend_cls is LocalBackend:
        assert command == "exec echo 'hello world' 2>&1 | tee test.log"
    elif backend_cls is SlurmBackend:
        assert command == "exec echo 'hello world' &\nwait \"$!\"\n"
    else:
        assert command == "exec echo 'hello world'"


def test_backend_without_config(monkeypatch: pytest.MonkeyPatch) -> None:
    class Backend(JobBackend[JobArguments]):
        @classmethod
        def from_cli(cls) -> Self:
            parser = ArgumentParser()

            cls._add_job_arguments(
                parser,
                walltime=None,
                cpu_n_tasks_per_proc=None,
                cpu_n_procs=None,
                gpu_n_tasks_per_proc=None,
                gpu_n_procs=None,
                mpi_n_nodes=None,
            )

            args = JobArguments()
            parser.parse_args(namespace=args)

            return cls(args)

        def run(self) -> None:
            pass

    monkeypatch.setattr(sys, "argv", ["job", "cpu", "test.log", "echo", "hello world"])
    backend = Backend.from_cli()

    assert backend.args.mode == "cpu"
    assert backend.args.n_tasks is None
    assert backend.args.command == ["echo", "hello world"]

    monkeypatch.setattr(sys, "argv", ["job", "gpu", "--n_tasks", "2", "test.log", "echo", "hello world"])
    backend = Backend.from_cli()

    assert backend.args.mode == "gpu-array"
    assert backend.args.n_tasks == 2
