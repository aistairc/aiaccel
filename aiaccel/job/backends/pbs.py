# Copyright (C) 2025 National Institute of Advanced Industrial Science and Technology (AIST)
# SPDX-License-Identifier: MIT

from pathlib import Path

from aiaccel.job.backends.scheduler_backend import SchedulerBackend


class PBSBackend(SchedulerBackend):
    array_index_var = "PBS_ARRAY_INDEX"
    array_log_suffix = ".^array_index^.log"

    def _submit_command(self) -> str:
        job = self._job
        name = self._format_job_name(self.config.get("job_name", job.log_filename.with_suffix("")))
        return f"{self._format_template(self.config.qsub, job, job_name=name)} {self._format_template(self.config[job.mode].qsub_args, job)}"

    def _render_script(self, command: str, log_filename: str, status_filename: Path) -> str:
        return f"""\
#! /bin/bash

#PBS -j oe
#PBS -k oed
#PBS -o {log_filename}

set -eE -o pipefail
trap 'echo $? > "{status_filename}"' ERR EXIT  # at error and exit
trap 'echo 143 > "{status_filename}"' TERM  # at termination (by job scheduler)

if [ -n "$PBS_O_WORKDIR" ] && [ "$PBS_ENVIRONMENT" != "PBS_INTERACTIVE" ]; then
    cd $PBS_O_WORKDIR
fi


{self.config.script_prologue}

{command}
"""
