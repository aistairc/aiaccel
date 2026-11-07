# Copyright (C) 2025 National Institute of Advanced Industrial Science and Technology (AIST)
# SPDX-License-Identifier: MIT

import logging
from math import ceil
import shlex
import subprocess

from aiaccel.job.backends.backend import ConfiguredBackend
from aiaccel.job.job import CPUArrayJob, GPUArrayJob, Job

logger = logging.getLogger(__name__)


class LocalBackend(ConfiguredBackend):
    def run(self, job: Job) -> None:
        job = self._resolve_job(job)
        for key in ("walltime", "n_nodes", "n_tasks_per_proc"):
            if getattr(job, key, None) is not None:
                logger.warning(f"Argument '{key}' is defined for compatibility and will not be used in aiaccel-job local.")

        command = self._format_template(self.config[job.mode].job, job, command=shlex.join(job.command))
        if isinstance(job, (CPUArrayJob, GPUArrayJob)):
            if job.n_tasks < 1 or job.n_procs < 1:
                raise ValueError("Array task and process counts must be positive")
            n_tasks_per_proc = ceil(job.n_tasks / job.n_procs)
            command = f"""\
for LOCAL_PROC_INDEX in {{1..{job.n_procs}}}; do
    TASK_INDEX=$(( 1 + {n_tasks_per_proc} * (LOCAL_PROC_INDEX - 1) ))

    if [[ $TASK_INDEX -gt {job.n_tasks} ]]; then
        break
    fi

    TASK_INDEX=$TASK_INDEX \\
    TASK_STEPSIZE={n_tasks_per_proc} \\
        {command} 2>&1 | tee {job.log_filename.with_suffix("")}.${{LOCAL_PROC_INDEX}}.log &

    pids[$LOCAL_PROC_INDEX]=$!
done

for i in "${{!pids[@]}}"; do
    wait ${{pids[$i]}}
done
"""
        else:
            command = f"{command} 2>&1 | tee {job.log_filename}"

        script = f"""\
#! /bin/bash

set -eE -o pipefail
trap 'exit $?' ERR EXIT  # at error and exit
trap 'echo 143' TERM  # at termination (by job scheduler)
trap 'kill 0' INT


{self.config.script_prologue}

{command}
"""
        filename = self._write_job_script(job, script)
        subprocess.run(f"bash {shlex.quote(str(filename))}", shell=True, check=True)
