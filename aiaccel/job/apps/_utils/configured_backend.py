# Copyright (C) 2025 National Institute of Advanced Industrial Science and Technology (AIST)
# SPDX-License-Identifier: MIT

from argparse import ArgumentParser
from importlib import resources
import os
from pathlib import Path
from typing import ClassVar, cast

from omegaconf import DictConfig

from aiaccel.config import prepare_config, print_config
from aiaccel.job.apps._utils.backend import JobBackend


class ConfiguredBackend(JobBackend):
    """Common implementation for YAML-configured script backends."""

    config_name: ClassVar[str]

    def _create_argument_parser(self) -> ArgumentParser:
        # Parse configuration-related arguments before adding job-specific arguments.
        parser = ArgumentParser(add_help=False)
        parser.add_argument("--print_config", action="store_true")
        parser.add_argument("--config", type=Path)

        args, _ = parser.parse_known_args()

        # Load the configuration to determine the default values of job arguments.
        path = args.config or os.environ.get("AIACCEL_JOB_CONFIG")
        if path is None:
            path = Path(str(resources.files("aiaccel.job.apps.config") / self.config_name))

        self.config = cast(DictConfig, prepare_config(Path(path)))

        if args.print_config:
            print_config(self.config)

        # Complete the parser with configuration-dependent defaults and help.
        parser.add_argument("-h", "--help", action="help", help="show this help message and exit")
        self._prepare_argument_parser(
            parser,
            walltime=self.config.walltime,
            cpu_n_tasks_per_proc=self.config["cpu-array"].n_tasks_per_proc,
            cpu_n_procs=self.config["cpu-array"].n_procs,
            gpu_n_tasks_per_proc=self.config["gpu-array"].n_tasks_per_proc,
            gpu_n_procs=self.config["gpu-array"].n_procs,
            mpi_n_nodes=self.config["mpi"].n_nodes,
        )

        return parser

    def _format_command(self) -> str:
        return self.config[self.args.mode].job.format(command=super()._format_command(), args=self.args)

    def _write_job_script(self, script: str) -> Path:
        self.args.log_filename.parent.mkdir(exist_ok=True, parents=True)

        script_filename = self.args.log_filename.with_suffix(".sh")
        script_filename.write_text(script)

        return script_filename
