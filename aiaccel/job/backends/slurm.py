# Copyright (C) 2025 National Institute of Advanced Industrial Science and Technology (AIST)
# SPDX-License-Identifier: MIT

from pathlib import Path

from aiaccel.job.backends.scheduler_backend import SchedulerBackend


class SlurmBackend(SchedulerBackend):
    array_index_var = "SLURM_ARRAY_TASK_ID"
    array_log_suffix = ".%a.log"

    def _submit_command(self) -> str:
        job = self._job
        return f"{self._format_template(self.config.sbatch, job)} {self._format_template(self.config[job.mode].sbatch_args, job)}"

    def _prepare_command(self) -> str:
        job = self._job
        command = super()._prepare_command()
        if job.mode not in ("cpu-array", "gpu-array"):
            command = f'{command} &\nwait "$!"\n'
        return command

    def _render_script(self, command: str, log_filename: str, status_filename: Path) -> str:
        return f"""\
#! /bin/bash
#SBATCH -o {log_filename}
#SBATCH -t {self._job.walltime}

set -eE -o pipefail
trap 'echo $? > "{status_filename}"' ERR EXIT  # at error and exit
trap 'echo 143 > "{status_filename}"' TERM  # at termination (by job scheduler)


{self.config.script_prologue}

{command}
"""
