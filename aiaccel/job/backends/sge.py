# Copyright (C) 2025 National Institute of Advanced Industrial Science and Technology (AIST)
# SPDX-License-Identifier: MIT

import re

from pathlib import Path

from aiaccel.job.backends.scheduler_backend import SchedulerBackend


class SGEBackend(SchedulerBackend):
    array_index_var = "SGE_TASK_ID"
    array_log_suffix = ".$TASK_ID.log"

    def _submit_command(self) -> str:
        job = self._job
        name = self._format_job_name(self.config.get("job_name", job.log_filename.with_suffix("")))
        qsub = self._format_template(self.config.qsub, job, job_name=name)
        options = self._format_template(self.config[job.mode].qsub_args, job)
        notify_pattern = re.compile(r"(?<!\S)-notify(?=\s|$)")
        if not notify_pattern.search(qsub) and not notify_pattern.search(options):
            options = f"-notify {options}" if options else "-notify"
        return f"{qsub} {options}"

    def _render_script(self, command: str, log_filename: str, status_filename: Path) -> str:
        return f"""\
#! /bin/bash

#$-S /bin/bash
#$-j y
#$-cwd
#$-o {log_filename}

set -eE -o pipefail
trap 'echo $? > "{status_filename}"' ERR EXIT  # at error and exit
trap 'echo 143 > "{status_filename}"' TERM  # at termination (by job scheduler)
trap 'echo 140 > "{status_filename}"' USR2

{self.config.script_prologue}

{command}
"""
