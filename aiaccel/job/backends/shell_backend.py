# Copyright (C) 2025 National Institute of Advanced Industrial Science and Technology (AIST)
# SPDX-License-Identifier: MIT

from typing import ClassVar, cast
from typing_extensions import Self

from abc import abstractmethod
from argparse import ArgumentParser
from importlib import resources
import os
from pathlib import Path
import shlex

from omegaconf import DictConfig

from aiaccel.config import prepare_config, print_config
from aiaccel.job.backends.backend import JobArguments, JobBackend


class ShellArguments(JobArguments):
    config: Path | None = None
    print_config: bool = False


class ShellBackend(JobBackend[ShellArguments]):
    """Common implementation for YAML-configured script backends."""

    config_name: ClassVar[str]

    def __init__(self, args: ShellArguments, config: DictConfig) -> None:
        super().__init__(args)
        self.config = config

    @classmethod
    def from_cli(cls) -> Self:
        # Parse configuration-related arguments before adding job-specific arguments.
        parser = ArgumentParser(add_help=False)
        parser.add_argument("--print_config", action="store_true")
        parser.add_argument("--config", type=Path)

        args, _ = parser.parse_known_args()

        # Load the configuration to determine the default values of job arguments.
        path = args.config or os.environ.get("AIACCEL_JOB_CONFIG")
        if path is None:
            path = Path(str(resources.files("aiaccel.job.apps.config") / cls.config_name))

        config = cast(DictConfig, prepare_config(Path(path)))

        if args.print_config:
            print_config(config)

        # Complete the parser with configuration-dependent defaults and help.
        parser.add_argument("-h", "--help", action="help", help="show this help message and exit")
        cls._add_job_arguments(
            parser,
            walltime=config.walltime,
            cpu_n_tasks_per_proc=config["cpu-array"].n_tasks_per_proc,
            cpu_n_procs=config["cpu-array"].n_procs,
            gpu_n_tasks_per_proc=config["gpu-array"].n_tasks_per_proc,
            gpu_n_procs=config["gpu-array"].n_procs,
            gpu_n_gpus_per_proc=config["gpu-array"].get("n_gpus_per_proc", 1),
            mpi_n_nodes=config["mpi"].n_nodes,
        )

        args = ShellArguments()
        parser.parse_args(namespace=args)

        return cls(args, config)

    def _script_prologue(self) -> str:
        prologue = cast(str, self.config.script_prologue)
        mode_prologue = cast(str, self.config[self.args.mode].get("script_prologue", ""))
        if mode_prologue:
            return f"{prologue}\n{mode_prologue}"
        return prologue

    def _format_command(self) -> str:
        template = cast(str, self.config[self.args.mode].job)
        return template.format(command=shlex.join(self.args.command), args=self.args)

    def _prepare_command(self) -> str:
        if self.args.mode == "gpu-array" and self.args.n_gpus_per_proc < 1:
            raise ValueError("GPUs per process must be positive")

        command = self._format_command()

        if self.args.mode in ("cpu-array", "gpu-array"):
            return self._prepare_array_command(command)
        else:
            return self._prepare_single_command(command)

    def _prepare_single_command(self, command: str) -> str:
        return command

    @abstractmethod
    def _prepare_array_command(self, command: str) -> str:
        """Prepare the command for an array job."""

    def _generate_array_command(self, command: str, *, start_index: str, n_tasks_per_proc: int) -> str:
        return f"""\
for LOCAL_PROC_INDEX in {{1..{self.args.n_procs}}}; do
    TASK_INDEX=$(( {start_index} + {n_tasks_per_proc} * (LOCAL_PROC_INDEX - 1) ))

    if [[ $TASK_INDEX -gt {self.args.n_tasks} ]]; then
        break
    fi

    TASK_INDEX=$TASK_INDEX \\
    TASK_STEPSIZE={n_tasks_per_proc} \\
        {command} &

    pids[$LOCAL_PROC_INDEX]=$!
done

for i in "${{!pids[@]}}"; do
    wait ${{pids[$i]}}
done
"""

    def _write_job_script(self, script: str) -> Path:
        self.args.log_filename.parent.mkdir(exist_ok=True, parents=True)

        script_filename = self.args.log_filename.with_suffix(".sh")
        script_filename.write_text(script)

        return script_filename
