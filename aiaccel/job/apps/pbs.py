# Copyright (C) 2025 National Institute of Advanced Industrial Science and Technology (AIST)
# SPDX-License-Identifier: MIT

from pathlib import Path

from aiaccel.job.backends.scheduler_backend import SchedulerBackend


class PBSBackend(SchedulerBackend):
    config_name = "pbs.yaml"
    array_index_var = "PBS_ARRAY_INDEX"
    array_log_suffix = ".^array_index^.log"

    def _submit_command(self) -> str:
        name = self._format_job_name(self.config.get("job_name", self.args.log_filename.with_suffix("")))

        qsub = self.config.qsub.format(args=self.args, job_name=name)
        options = self.config[self.args.mode].qsub_args.format(args=self.args)

        return f"{qsub} {options}"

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
{self.config[self.args.mode].get("script_prologue", "")}

{command}
"""


main = PBSBackend.main


if __name__ == "__main__":
    main()
