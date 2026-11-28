# Copyright (C) 2025 National Institute of Advanced Industrial Science and Technology (AIST)
# SPDX-License-Identifier: MIT

from abc import ABC, abstractmethod
from argparse import ArgumentDefaultsHelpFormatter, ArgumentParser, Namespace
from importlib import resources
import os
from pathlib import Path
import shlex
from typing import ClassVar, cast

from omegaconf import DictConfig

from aiaccel.config import prepare_config, print_config, setup_omegaconf


class JobBackend(ABC):
    """Common CLI implementation for job backends."""

    config_name: ClassVar[str]
    args: Namespace
    mode: str

    def __init__(self, config: DictConfig) -> None:
        self.config = config

    @classmethod
    def main(cls) -> None:
        setup_omegaconf()

        backend = cls(cls._load_config())
        backend._parse_arguments()

        backend.run()

    @classmethod
    def _load_config(cls) -> DictConfig:
        parser = ArgumentParser(add_help=False)
        parser.add_argument("--print_config", action="store_true")
        parser.add_argument("--config", type=Path)

        args, _ = parser.parse_known_args()

        path = args.config or os.environ.get("AIACCEL_JOB_CONFIG")
        if path is None:
            path = Path(str(resources.files("aiaccel.job.apps.config") / cls.config_name))

        config = cast(DictConfig, prepare_config(Path(path)))

        if args.print_config:
            print_config(config)

        return config

    def _prepare_argument_parser(self) -> ArgumentParser:
        parser = ArgumentParser()
        parser.add_argument("--print_config", action="store_true")
        parser.add_argument("--config", type=Path)

        sub_parsers = parser.add_subparsers(dest="mode", required=True)

        common = ArgumentParser(add_help=False)
        common.add_argument("--walltime", default=self.config.walltime, help="Job walltime")
        common.add_argument("log_filename", type=Path)
        common.add_argument("command", nargs="+")

        sub_parser = sub_parsers.add_parser("cpu", parents=[common], formatter_class=ArgumentDefaultsHelpFormatter)
        sub_parser.add_argument("--n_tasks", type=int)
        sub_parser.add_argument(
            "--n_tasks_per_proc", type=int, default=self.config["cpu-array"].n_tasks_per_proc, help="Tasks per process"
        )
        sub_parser.add_argument(
            "--n_procs", type=int, default=self.config["cpu-array"].n_procs, help="Processes per job"
        )

        sub_parser = sub_parsers.add_parser("gpu", parents=[common], formatter_class=ArgumentDefaultsHelpFormatter)
        sub_parser.add_argument("--n_tasks", type=int)
        sub_parser.add_argument(
            "--n_tasks_per_proc", type=int, default=self.config["gpu-array"].n_tasks_per_proc, help="Tasks per process"
        )
        sub_parser.add_argument(
            "--n_procs", type=int, default=self.config["gpu-array"].n_procs, help="Processes per job"
        )

        sub_parser = sub_parsers.add_parser("mpi", parents=[common], formatter_class=ArgumentDefaultsHelpFormatter)
        sub_parser.add_argument("--n_procs", type=int, required=True)
        sub_parser.add_argument("--n_nodes", type=int, default=self.config["mpi"].n_nodes, help="MPI nodes")

        sub_parser = sub_parsers.add_parser("train", parents=[common], formatter_class=ArgumentDefaultsHelpFormatter)
        sub_parser.add_argument("--n_gpus", type=int)

        return parser

    def _parse_arguments(self) -> None:
        self.args = self._prepare_argument_parser().parse_args()

        self.mode = self.args.mode
        if self.mode in ("cpu", "gpu") and self.args.n_tasks is not None:
            self.mode += "-array"

    @property
    def is_array(self) -> bool:
        return self.mode in ("cpu-array", "gpu-array")

    def _prepare_command(self) -> str:
        command = self.config[self.mode].job.format(command=shlex.join(self.args.command), args=self.args)

        if self.is_array:
            return self._prepare_array_command(command)
        else:
            return self._prepare_single_command(command)

    def _prepare_single_command(self, command: str) -> str:
        return command

    @abstractmethod
    def _prepare_array_command(self, command: str) -> str:
        """Prepare the command for an array job."""

    def _write_job_script(self, script: str) -> Path:
        self.args.log_filename.parent.mkdir(exist_ok=True, parents=True)

        script_filename = self.args.log_filename.with_suffix(".sh")
        script_filename.write_text(script)

        return script_filename

    @abstractmethod
    def run(self) -> None:
        """Run the requested job to completion."""
