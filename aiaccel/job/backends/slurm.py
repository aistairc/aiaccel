# Copyright (C) 2025 National Institute of Advanced Industrial Science and Technology (AIST)
# SPDX-License-Identifier: MIT

from argparse import Namespace

from aiaccel.job.job import Job
from aiaccel.job.backends.scheduler_backend import SchedulerBackend


class SlurmBackend(SchedulerBackend):
    array_index_var = "SLURM_ARRAY_TASK_ID"
    array_log_suffix = ".%a.log"

    def submit_command(self, job: Job, args: Namespace) -> str:
        return f"{self.config.sbatch.format(args=args)} {self.config[job.mode].sbatch_args.format(args=args)}"

    def prepare_command(self, job: Job, args: Namespace) -> str:
        command = super().prepare_command(job, args)
        if job.mode not in ("cpu-array", "gpu-array"):
            command = f'{command} &\nwait "$!"\n'
        return command

    def render_script(self, job: Job, args: Namespace, command: str, log_filename: str, status_filename: object) -> str:
        return f"""\
#! /bin/bash
#SBATCH -o {log_filename}
#SBATCH -t {args.walltime}

set -eE -o pipefail
trap 'echo $? > "{status_filename}"' ERR EXIT  # at error and exit
trap 'echo 143 > "{status_filename}"' TERM  # at termination (by job scheduler)


{self.config.script_prologue}

{command}
"""
