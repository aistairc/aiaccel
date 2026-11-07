# Copyright (C) 2025 National Institute of Advanced Industrial Science and Technology (AIST)
# SPDX-License-Identifier: MIT

from abc import ABC, abstractmethod
from argparse import Namespace
from dataclasses import asdict
from pathlib import Path

from omegaconf import DictConfig

from aiaccel.job.job import CPUArrayJob, GPUArrayJob, Job


class JobBackend(ABC):
    """Execute a workload synchronously."""

    @abstractmethod
    def run(self, job: Job) -> None:
        """Run a job to completion, raising an exception on failure."""


def job_arguments(job: Job, config: DictConfig) -> Namespace:
    """Resolve backend defaults for a job without modifying it."""
    values = asdict(job)
    if isinstance(job, (CPUArrayJob, GPUArrayJob)):
        values["n_tasks_per_proc"] = (
            job.n_tasks_per_proc if job.n_tasks_per_proc is not None else config[job.mode].n_tasks_per_proc
        )
        values["n_procs"] = job.n_procs if job.n_procs is not None else config[job.mode].n_procs
    elif job.mode == "mpi" and values["n_nodes"] is None:
        values["n_nodes"] = config["mpi"].n_nodes
    if values["walltime"] is None:
        values["walltime"] = config.walltime
    return Namespace(**values)


def write_job_script(log_filename: Path, script: str, status_filenames: list[Path] | None = None) -> Path:
    log_filename.parent.mkdir(exist_ok=True, parents=True)
    script_filename = log_filename.with_suffix(".sh")
    script_filename.write_text(script)
    for status_filename in status_filenames or []:
        status_filename.unlink(missing_ok=True)
    return script_filename


