# Copyright (C) 2025 National Institute of Advanced Industrial Science and Technology (AIST)
# SPDX-License-Identifier: MIT

import logging
from math import ceil
import shlex
import subprocess

from aiaccel.job.backends.shell_backend import ShellBackend

logger = logging.getLogger(__name__)


class LocalBackend(ShellBackend):
    config_name = "local.yaml"

    def _prepare_single_command(self, command: str) -> str:
        return f"{command} 2>&1 | tee {self.args.log_filename}"

    def _prepare_array_command(self, command: str) -> str:
        if self.args.n_tasks is None or self.args.n_procs is None or self.args.n_tasks < 1 or self.args.n_procs < 1:
            raise ValueError("Array task and process counts must be positive")

        n_tasks_per_proc = ceil(self.args.n_tasks / self.args.n_procs)

        log = self.args.log_filename.with_suffix("")
        command = f"{command} 2>&1 | tee {log}.${{LOCAL_PROC_INDEX}}.log"

        return self._generate_array_command(command, start_index="1", n_tasks_per_proc=n_tasks_per_proc)

    def _render_script(self, command: str) -> str:
        return f"""\
#! /bin/bash

set -eE -o pipefail
trap 'exit $?' ERR EXIT  # at error and exit
trap 'echo 143' TERM  # at termination (by job scheduler)
trap 'kill 0' INT


{self.config.script_prologue}
{self.config[self.args.mode].get("script_prologue", "")}

{command}
"""

    def run(self) -> None:
        for key in ("walltime", "n_nodes", "n_tasks_per_proc"):
            if getattr(self.args, key, None) is not None:
                logger.warning(
                    f"Argument '{key}' is defined for compatibility and will not be used in aiaccel-job local."
                )

        command = self._prepare_command()
        script = self._render_script(command)
        filename = self._write_job_script(script)

        subprocess.run(f"bash {shlex.quote(str(filename))}", shell=True, check=True)


main = LocalBackend.main


if __name__ == "__main__":
    main()
