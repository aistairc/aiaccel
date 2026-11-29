# Copyright (C) 2025 National Institute of Advanced Industrial Science and Technology (AIST)
# SPDX-License-Identifier: MIT

from pathlib import Path
import re

from aiaccel.job.backends.scheduler_backend import SchedulerBackend


class SGEBackend(SchedulerBackend):
    config_name = "sge.yaml"
    array_index_var = "SGE_TASK_ID"
    array_log_suffix = ".$TASK_ID.log"

    def _submit_command(self) -> str:
        name = self._format_job_name(self.config.get("job_name", self.args.log_filename.with_suffix("")))

        qsub = self.config.qsub.format(args=self.args, job_name=name)
        options = self.config[self.args.mode].qsub_args.format(args=self.args)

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
{self.config[self.args.mode].get("script_prologue", "")}

{command}
"""


main = SGEBackend.main


if __name__ == "__main__":
    main()
