# Copyright (C) 2025 National Institute of Advanced Industrial Science and Technology (AIST)
# SPDX-License-Identifier: MIT

from abc import abstractmethod
from argparse import Namespace
from dataclasses import asdict
import os
from pathlib import Path
import shlex
import subprocess
import time

from omegaconf import DictConfig

from aiaccel.job.backend import JobBackend
from aiaccel.job.job import CPUArrayJob, GPUArrayJob, Job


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


def wait_for_status_files(status_filenames: list[Path], use_scandir: bool = False) -> None:
    for status_filename in status_filenames:
        while not status_filename.exists():
            time.sleep(1.0)
            if use_scandir:  # Refresh the file system if needed
                os.scandir(status_filename.parent)

        status = int(status_filename.read_text())
        if status != 0:
            raise RuntimeError(f"Job failed with {status} exit code.")
        status_filename.unlink()


def format_job_name(name: object) -> str:
    name = str(name).replace("/", "_").replace(" ", "_")
    return f"_{name}" if name[:1].isdigit() else name


class SchedulerBackend(JobBackend):
    """Shared synchronous workflow for script-based batch schedulers."""

    array_index_var: str
    array_log_suffix: str

    def __init__(self, config: DictConfig) -> None:
        self.config = config

    @abstractmethod
    def submit_command(self, job: Job, args: Namespace) -> str:
        """Return the scheduler command, including resource options."""

    @abstractmethod
    def render_script(self, job: Job, args: Namespace, command: str, log_filename: str, status_filename: Path) -> str:
        """Render backend-specific scheduler directives and shell prologue."""

    def prepare_command(self, job: Job, args: Namespace) -> str:
        command = self.config[job.mode].job.format(command=shlex.join(job.command), args=args)
        if isinstance(job, (CPUArrayJob, GPUArrayJob)):
            prefix = shlex.quote(str(job.log_filename.with_suffix("")))
            index = self.array_index_var
            return f"""\
for LOCAL_PROC_INDEX in {{1..{args.n_procs}}}; do
    TASK_INDEX=$(( {index} + {args.n_tasks_per_proc} * (LOCAL_PROC_INDEX - 1) ))

    if [[ $TASK_INDEX -gt {args.n_tasks} ]]; then
        break
    fi

    TASK_INDEX=$TASK_INDEX \\
    TASK_STEPSIZE={args.n_tasks_per_proc} \\
        {command} > {prefix}.${{{index}}}-${{LOCAL_PROC_INDEX}}.log 2>&1 &

    pids[$LOCAL_PROC_INDEX]=$!
done

for i in "${{!pids[@]}}"; do
    wait ${{pids[$i]}}
done
"""
        return command

    def status_paths(self, job: Job, args: Namespace) -> tuple[Path, list[Path], str]:
        if isinstance(job, (CPUArrayJob, GPUArrayJob)):
            if args.n_tasks < 1 or args.n_tasks_per_proc < 1 or args.n_procs < 1:
                raise ValueError("Array task and process counts must be positive")
            status = job.log_filename.with_suffix(f".${{{self.array_index_var}}}.out")
            statuses = [
                job.log_filename.with_suffix(f".{idx + 1}.out")
                for idx in range(0, args.n_tasks, args.n_tasks_per_proc * args.n_procs)
            ]
            log = shlex.quote(str(job.log_filename.with_suffix(self.array_log_suffix)))
        else:
            status = job.log_filename.with_suffix(".out")
            statuses = [status]
            log = shlex.quote(str(job.log_filename))
        return status, statuses, log

    def run(self, job: Job) -> None:
        args = job_arguments(job, self.config)
        status, statuses, log = self.status_paths(job, args)
        command = self.prepare_command(job, args)
        script = self.render_script(job, args, command, log, status)
        script_filename = write_job_script(job.log_filename, script, statuses)
        subprocess.run(
            f"{self.submit_command(job, args)} {shlex.quote(str(script_filename))}",
            shell=True,
            check=True,
        )
        wait_for_status_files(statuses, self.config.get("use_scandir", False))
