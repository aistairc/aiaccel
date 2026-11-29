# Copyright (C) 2025 National Institute of Advanced Industrial Science and Technology (AIST)
# SPDX-License-Identifier: MIT

from pathlib import Path

from aiaccel.job.backends.scheduler_backend import SchedulerBackend


class SlurmBackend(SchedulerBackend):
    config_name = "slurm.yaml"
    array_index_var = "SLURM_ARRAY_TASK_ID"
    array_log_suffix = ".%a.log"

    def _submit_command(self) -> str:
        sbatch = self.config.sbatch.format(args=self.args)
        options = self.config[self.args.mode].sbatch_args.format(args=self.args)

        return f"{sbatch} {options}"

    def _prepare_single_command(self, command: str) -> str:
        return f'{command} &\nwait "$!"\n'

    def _render_script(self, command: str, log_filename: str, status_filename: Path) -> str:
        return f"""\
#! /bin/bash
#SBATCH -o {log_filename}
#SBATCH -t {self.args.walltime}

set -eE -o pipefail
trap 'echo $? > "{status_filename}"' ERR EXIT  # at error and exit
trap 'echo 143 > "{status_filename}"' TERM  # at termination (by job scheduler)


{self.config.script_prologue}
{self.config[self.args.mode].get("script_prologue", "")}

{command}
"""


main = SlurmBackend.main


if __name__ == "__main__":
    main()
