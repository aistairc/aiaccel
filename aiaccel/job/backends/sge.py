# Copyright (C) 2025 National Institute of Advanced Industrial Science and Technology (AIST)
# SPDX-License-Identifier: MIT

from argparse import Namespace
import re

from aiaccel.job.job import Job
from aiaccel.job.backends.scheduler_backend import SchedulerBackend, format_job_name


class SGEBackend(SchedulerBackend):
    array_index_var = "SGE_TASK_ID"
    array_log_suffix = ".$TASK_ID.log"

    def submit_command(self, job: Job, args: Namespace) -> str:
        name = format_job_name(self.config.get("job_name", job.log_filename.with_suffix("")))
        qsub = self.config.qsub.format(args=args, job_name=name)
        options = self.config[job.mode].qsub_args.format(args=args)
        notify_pattern = re.compile(r"(?<!\S)-notify(?=\s|$)")
        if not notify_pattern.search(qsub) and not notify_pattern.search(options):
            options = f"-notify {options}" if options else "-notify"
        return f"{qsub} {options}"

    def render_script(self, job: Job, args: Namespace, command: str, log_filename: str, status_filename: object) -> str:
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
