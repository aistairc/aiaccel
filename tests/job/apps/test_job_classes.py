# Copyright (C) 2025 National Institute of Advanced Industrial Science and Technology (AIST)
# SPDX-License-Identifier: MIT

from argparse import Namespace
from pathlib import Path

import pytest
from omegaconf import OmegaConf

from aiaccel.job.backends.local import LocalBackend
from aiaccel.job.backends.pbs import PBSBackend
from aiaccel.job.cli import create_job
from aiaccel.job.job import CPUArrayJob, CPUJob, GPUArrayJob, GPUJob, MPIJob, TrainJob


@pytest.mark.parametrize(
    ("mode", "n_tasks", "job_type"),
    [
        ("cpu", None, CPUJob),
        ("gpu", None, GPUJob),
        ("cpu", 10, CPUArrayJob),
        ("gpu", 10, GPUArrayJob),
        ("mpi", None, MPIJob),
        ("train", None, TrainJob),
    ],
)
def test_job_classes(mode: str, n_tasks: int | None, job_type: type, tmp_path: Path) -> None:
    args = Namespace(
        mode=mode,
        command=["echo", "test"],
        log_filename=tmp_path / "test.log",
        walltime=None,
        n_tasks=n_tasks,
        n_tasks_per_proc=2,
        n_procs=4,
        n_nodes=1,
        n_gpus=2,
    )
    job = create_job(args)
    assert isinstance(job, job_type)
    assert job.mode == mode + ("-array" if n_tasks is not None else "")


def test_backend_defaults(tmp_path: Path) -> None:
    config = OmegaConf.create({"walltime": "1:0:0", "gpu-array": {"n_procs": 8, "n_tasks_per_proc": 64}})
    job = GPUArrayJob(command=["echo", "test"], log_filename=tmp_path / "test.log", n_tasks=32)
    resolved = LocalBackend(config)._resolve_job(job)
    assert resolved.n_procs == 8
    assert resolved.n_tasks_per_proc == 64
    assert job.n_procs is None


def test_local_backend(tmp_path: Path) -> None:
    config = OmegaConf.create(
        {
            "walltime": None,
            "script_prologue": "",
            "cpu": {"job": "{command}"},
            "cpu-array": {"job": "{command}", "n_tasks_per_proc": None, "n_procs": 2},
        }
    )
    backend = LocalBackend(config)
    single = CPUJob(command=["echo", "hello"], log_filename=tmp_path / "single.log")
    backend.run(single)
    assert "hello" in single.log_filename.read_text()

    array = CPUArrayJob(command=["bash", "-c", 'echo "TASK_INDEX=$TASK_INDEX"'], log_filename=tmp_path / "array.log", n_tasks=2)
    backend.run(array)
    assert (tmp_path / "array.1.log").exists()
    assert (tmp_path / "array.2.log").exists()


def test_status_files(tmp_path: Path) -> None:
    path = tmp_path / "test.log"
    status = path.with_suffix(".out")
    status.write_text("17")
    backend = LocalBackend(OmegaConf.create({}))
    job = CPUJob(command=["true"], log_filename=path)
    backend._write_job_script(job, "#!/bin/bash\n", [status])
    assert not status.exists()
    status.write_text("0")
    scheduler = PBSBackend(OmegaConf.create({"use_scandir": False}))
    scheduler._wait_for_status_files([status])
    assert not status.exists()
    status.write_text("3")
    with pytest.raises(RuntimeError, match="Job failed with 3"):
        scheduler._wait_for_status_files([status])


def test_template_job_reference(tmp_path: Path) -> None:
    backend = LocalBackend(OmegaConf.create({}))
    job = GPUArrayJob(command=["echo", "test"], log_filename=tmp_path / "test.log", n_procs=3)
    assert backend._format_template("procs={job.n_procs}", job) == "procs=3"


def test_deprecated_template_args_alias(tmp_path: Path) -> None:
    backend = LocalBackend(OmegaConf.create({}))
    job = GPUArrayJob(command=["echo", "test"], log_filename=tmp_path / "test.log", n_procs=3)
    with pytest.warns(DeprecationWarning, match=r"use \\{job.xxx\\}"):
        assert backend._format_template("procs={args.n_procs}", job) == "procs=3"
