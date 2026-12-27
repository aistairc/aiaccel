# Copyright (C) 2025 National Institute of Advanced Industrial Science and Technology (AIST)
# SPDX-License-Identifier: MIT

from abc import abstractmethod
import os
from pathlib import Path
import shlex
import subprocess
import time

from aiaccel.job.backends.shell_backend import ShellBackend


class SchedulerBackend(ShellBackend):
    """Shared synchronous workflow for script-based batch schedulers."""

    array_index_var: str
    array_log_suffix: str

    @abstractmethod
    def _submit_command(self) -> str:
        """Return the scheduler command, including resource options."""

    @abstractmethod
    def _render_script(self, command: str, log_filename: str, status_filename: Path) -> str:
        """Render backend-specific scheduler directives and shell prologue."""

    def _prepare_array_command(self, command: str) -> str:
        if self.args.n_tasks_per_proc is None:
            raise ValueError("Tasks per process must be specified")

        prefix = shlex.quote(str(self.args.log_filename.with_suffix("").absolute()))
        index = self.array_index_var

        command = f"{command} > {prefix}.${{{index}}}-${{LOCAL_PROC_INDEX}}.log 2>&1"

        return self._generate_array_command(command, start_index=index, n_tasks_per_proc=self.args.n_tasks_per_proc)

    def _status_paths(self) -> tuple[Path, list[Path], str]:
        if self.args.mode in ("cpu-array", "gpu-array"):
            if (
                self.args.n_tasks is None
                or self.args.n_tasks_per_proc is None
                or self.args.n_procs is None
                or self.args.n_tasks < 1
                or self.args.n_tasks_per_proc < 1
                or self.args.n_procs < 1
            ):
                raise ValueError("Array task and process counts must be positive")

            status = self.args.log_filename.with_suffix(f".${{{self.array_index_var}}}.out").absolute()
            statuses = [
                self.args.log_filename.with_suffix(f".{idx + 1}.out").absolute()
                for idx in range(0, self.args.n_tasks, self.args.n_tasks_per_proc * self.args.n_procs)
            ]
            log = shlex.quote(str(self.args.log_filename.with_suffix(self.array_log_suffix).absolute()))
        else:
            status = self.args.log_filename.with_suffix(".out").absolute()
            statuses = [status]
            log = shlex.quote(str(self.args.log_filename.absolute()))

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

        for status_filename in status_filenames:
            status_filename.unlink()

    def _format_job_name(self, name: object) -> str:
        name = str(name).replace("/", "_").replace(" ", "_")
        return f"_{name}" if name[:1].isdigit() else name

    def run(self) -> None:
        status, statuses, log = self._status_paths()

        command = self._prepare_command()
        script = self._render_script(command, log, status)
        submit_command = self._submit_command()

        # Append resubmission decision metadata as a comment at the end of the script.
        script += "\n" + "\n".join(f"# Submit command: {line}" for line in submit_command.splitlines()) + "\n"
        script += f"# Working directory: {str(Path.cwd())!r}\n"

        script_filename = self._job_script_path()

        has_same_job_script = script_filename.exists() and script_filename.read_text() == script
        has_success_status_files = all(
            status_filename.exists() and status_filename.read_text().strip() == "0" for status_filename in statuses
        )
        if has_same_job_script and has_success_status_files:
            print(
                "A successfully completed .out file exists"
                f"({[str(status_filename) for status_filename in statuses]}), "
                "so the job will not be submitted."
            )
            for status_filename in statuses:
                status_filename.unlink(missing_ok=True)
            return

        for status_filename in statuses:
            status_filename.unlink(missing_ok=True)

        self._write_job_script(script, script_filename)

        subprocess.run(
            f"{submit_command} {shlex.quote(str(script_filename))}",
            shell=True,
            check=True,
        )

        self._wait_for_status_files(statuses)
