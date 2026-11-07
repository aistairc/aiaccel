# Copyright (C) 2025 National Institute of Advanced Industrial Science and Technology (AIST)
# SPDX-License-Identifier: MIT

from abc import ABC, abstractmethod
from dataclasses import replace
from pathlib import Path
from string import Formatter
import warnings

from omegaconf import DictConfig

from aiaccel.job.job import CPUArrayJob, GPUArrayJob, Job, MPIJob


class JobBackend(ABC):
    """Execute a workload synchronously."""

    @abstractmethod
    def run(self, job: Job) -> None:
        """Run a job to completion, raising an exception on failure."""

    def _write_job_script(self, job: Job, script: str, status_filenames: list[Path] | None = None) -> Path:
        job.log_filename.parent.mkdir(exist_ok=True, parents=True)
        script_filename = job.log_filename.with_suffix(".sh")
        script_filename.write_text(script)
        for status_filename in status_filenames or []:
            status_filename.unlink(missing_ok=True)
        return script_filename


class ConfiguredBackend(JobBackend):
    """Backend using YAML configuration for defaults and command templates."""

    def __init__(self, config: DictConfig) -> None:
        self.config = config

    def _resolve_job(self, job: Job) -> Job:
        """Return a job with backend-specific defaults filled in."""
        defaults = {}
        if job.walltime is None:
            defaults["walltime"] = self.config.get("walltime")
        if isinstance(job, (CPUArrayJob, GPUArrayJob)):
            if job.n_tasks_per_proc is None:
                defaults["n_tasks_per_proc"] = self.config[job.mode].n_tasks_per_proc
            if job.n_procs is None:
                defaults["n_procs"] = self.config[job.mode].n_procs
        elif isinstance(job, MPIJob) and job.n_nodes is None:
            defaults["n_nodes"] = self.config["mpi"].n_nodes
        return replace(job, **defaults)

    def _format_template(self, template: str, job: Job, **kwargs: object) -> str:
        """Format a backend template, retaining deprecated {args.*} compatibility."""
        if any(
            field is not None and (field == "args" or field.startswith(("args.", "args[")))
            for _, field, _, _ in Formatter().parse(template)
        ):
            warnings.warn(
                "{args.xxx} in job templates is deprecated; use {job.xxx} instead.",
                DeprecationWarning,
                stacklevel=2,
            )
        return template.format(args=job, job=job, **kwargs)
