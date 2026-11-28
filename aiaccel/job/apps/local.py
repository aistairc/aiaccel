# Copyright (C) 2025 National Institute of Advanced Industrial Science and Technology (AIST)
# SPDX-License-Identifier: MIT

import logging
from math import ceil
import shlex
import subprocess

from aiaccel.job.apps._utils.configured_backend import ConfiguredBackend

logger = logging.getLogger(__name__)


class LocalBackend(ConfiguredBackend):
    config_name = "local.yaml"

    def _prepare_single_command(self, command: str) -> str:
        return f"{command} 2>&1 | tee {self.args.log_filename}"

    def _prepare_array_command(self, command: str) -> str:
        if self.args.n_tasks < 1 or self.args.n_procs < 1:
            raise ValueError("Array task and process counts must be positive")

        n_tasks_per_proc = ceil(self.args.n_tasks / self.args.n_procs)

        return f"""\
for LOCAL_PROC_INDEX in {{1..{self.args.n_procs}}}; do
    TASK_INDEX=$(( 1 + {n_tasks_per_proc} * (LOCAL_PROC_INDEX - 1) ))

    if [[ $TASK_INDEX -gt {self.args.n_tasks} ]]; then
        break
    fi

    TASK_INDEX=$TASK_INDEX \\
    TASK_STEPSIZE={n_tasks_per_proc} \\
        {command} 2>&1 | tee {self.args.log_filename.with_suffix("")}.${{LOCAL_PROC_INDEX}}.log &

    pids[$LOCAL_PROC_INDEX]=$!
done

for i in "${{!pids[@]}}"; do
    wait ${{pids[$i]}}
done
"""

    def _render_script(self, command: str) -> str:
        return f"""\
#! /bin/bash

set -eE -o pipefail
trap 'exit $?' ERR EXIT  # at error and exit
trap 'echo 143' TERM  # at termination (by job scheduler)
trap 'kill 0' INT


{self.config.script_prologue}

{command}
"""

    def run(self) -> None:
        for key in ("walltime", "n_nodes", "n_tasks_per_proc"):
            if getattr(self.args, key, None) is not None:
                logger.warning(f"Argument '{key}' is defined for compatibility and will not be used in aiaccel-job local.")

        command = self._prepare_command()
        script = self._render_script(command)
        filename = self._write_job_script(script)

        subprocess.run(f"bash {shlex.quote(str(filename))}", shell=True, check=True)


main = LocalBackend.main


if __name__ == "__main__":
    main()
