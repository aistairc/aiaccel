# Copyright (C) 2025 National Institute of Advanced Industrial Science and Technology (AIST)
# SPDX-License-Identifier: MIT

from abc import ABC, abstractmethod
from argparse import Action, ArgumentDefaultsHelpFormatter, ArgumentParser, Namespace
from pathlib import Path
import shlex
from typing import Any


class OverrideMode(Action):
    def __init__(self, *args: Any, mode: str, **kwargs: Any) -> None:
        super().__init__(*args, **kwargs)
        self.mode = mode

    def __call__(
        self, parser: ArgumentParser, namespace: Namespace, values: Any, option_string: str | None = None
    ) -> None:
        setattr(namespace, self.dest, values)
        namespace.mode = self.mode


class JobBackend(ABC):
    """Common CLI implementation for job backends."""

    args: Namespace

    @classmethod
    def main(cls) -> None:
        backend = cls()
        backend._parse_arguments()

        backend.run()

    @abstractmethod
    def _create_argument_parser(self) -> ArgumentParser:
        """Create the CLI parser with backend-specific defaults."""

    def _prepare_argument_parser(
        self,
        parser: ArgumentParser,
        *,
        walltime: str | None,
        cpu_n_tasks_per_proc: int | None,
        cpu_n_procs: int | None,
        gpu_n_tasks_per_proc: int | None,
        gpu_n_procs: int | None,
        mpi_n_nodes: int | None,
    ) -> None:
        sub_parsers = parser.add_subparsers(dest="mode", required=True)

        common = ArgumentParser(add_help=False)
        common.add_argument("--walltime", default=walltime, help="Job walltime")
        common.add_argument("log_filename", type=Path)
        common.add_argument("command", nargs="+")

        sub_parser = sub_parsers.add_parser("cpu", parents=[common], formatter_class=ArgumentDefaultsHelpFormatter)
        sub_parser.add_argument("--n_tasks", type=int, action=OverrideMode, mode="cpu-array")
        sub_parser.add_argument("--n_tasks_per_proc", type=int, default=cpu_n_tasks_per_proc, help="Tasks per process")
        sub_parser.add_argument("--n_procs", type=int, default=cpu_n_procs, help="Processes per job")

        sub_parser = sub_parsers.add_parser("gpu", parents=[common], formatter_class=ArgumentDefaultsHelpFormatter)
        sub_parser.add_argument("--n_tasks", type=int, action=OverrideMode, mode="gpu-array")
        sub_parser.add_argument("--n_tasks_per_proc", type=int, default=gpu_n_tasks_per_proc, help="Tasks per process")
        sub_parser.add_argument("--n_procs", type=int, default=gpu_n_procs, help="Processes per job")

        sub_parser = sub_parsers.add_parser("mpi", parents=[common], formatter_class=ArgumentDefaultsHelpFormatter)
        sub_parser.add_argument("--n_procs", type=int, required=True)
        sub_parser.add_argument("--n_nodes", type=int, default=mpi_n_nodes, help="MPI nodes")

        sub_parser = sub_parsers.add_parser("train", parents=[common], formatter_class=ArgumentDefaultsHelpFormatter)
        sub_parser.add_argument("--n_gpus", type=int)

    def _parse_arguments(self) -> None:
        self.args = self._create_argument_parser().parse_args()

    @property
    def is_array(self) -> bool:
        return self.args.mode in ("cpu-array", "gpu-array")

    def _prepare_command(self) -> str:
        command = self._format_command()

        if self.is_array:
            return self._prepare_array_command(command)
        else:
            return self._prepare_single_command(command)

    def _format_command(self) -> str:
        return shlex.join(self.args.command)

    @abstractmethod
    def _prepare_single_command(self, command: str) -> str:
        """Prepare the command for a single job."""

    @abstractmethod
    def _prepare_array_command(self, command: str) -> str:
        """Prepare the command for an array job."""

    @abstractmethod
    def run(self) -> None:
        """Run the requested job to completion."""
