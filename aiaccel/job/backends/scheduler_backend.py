# Copyright (C) 2025 National Institute of Advanced Industrial Science and Technology (AIST)
# SPDX-License-Identifier: MIT

from abc import abstractmethod
import os
from pathlib import Path
import shlex
import subprocess
import time


from aiaccel.job.backends.backend import JobBackend
from aiaccel.job.job import CPUArrayJob, GPUArrayJob, Job


class SchedulerBackend(JobBackend):
    """Shared synchronous workflow for script-based batch schedulers."""

    array_index_var: str
    array_log_suffix: str

    @abstractmethod
    def _submit_command(self) -> str:
        """Return the scheduler command, including resource options."""

    @abstractmethod
    def _render_script(self, command: str, log_filename: str, status_filename: Path) -> str:
        """Render backend-specific scheduler directives and shell prologue."""

    def _prepare_command(self) -> str:
        job, args = self._job, self._args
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

    def _status_paths(self) -> tuple[Path, list[Path], str]:
        job, args = self._job, self._args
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

    def _wait_for_status_files(self, status_filenames: list[Path]) -> None:
        for status_filename in status_filenames:
            while not status_filename.exists():
                time.sleep(1.0)
                if self.config.get("use_scandir", False):  # Refresh the file system if needed
                    os.scandir(status_filename.parent)
    
            status = int(status_filename.read_text())
            if status != 0:
                raise RuntimeError(f"Job failed with {status} exit code.")
            status_filename.unlink()
    

    def _format_job_name(self, name: object) -> str:
        name = str(name).replace("/", "_").replace(" ", "_")
        return f"_{name}" if name[:1].isdigit() else name

    def run(self, job: Job) -> None:
        self._job = job
        self._args = self._job_arguments(job)
        status, statuses, log = self._status_paths()
        command = self._prepare_command()
        script = self._render_script(command, log, status)
        script_filename = self._write_job_script(job, script, statuses)
        subprocess.run(
            f"{self._submit_command()} {shlex.quote(str(script_filename))}",
            shell=True,
            check=True,
        )
        self._wait_for_status_files(statuses)
