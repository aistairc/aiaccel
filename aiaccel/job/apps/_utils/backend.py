# Copyright (C) 2025 National Institute of Advanced Industrial Science and Technology (AIST)
# SPDX-License-Identifier: MIT

from abc import ABC, abstractmethod
from argparse import ArgumentDefaultsHelpFormatter, ArgumentParser, Namespace
from collections.abc import Mapping
from pathlib import Path
import shlex
from typing import Any


class JobBackend(ABC):
    """Common CLI implementation for job backends."""

    args: Namespace
    mode: str

    @classmethod
    def main(cls) -> None:
        backend = cls()
        backend._parse_arguments()

        backend.run()

    def _argument_defaults(self) -> Mapping[str, Any]:
        return {}

    def _add_global_arguments(self, parser: ArgumentParser) -> None:
        """Add backend-specific global arguments."""

    def _prepare_argument_parser(self) -> ArgumentParser:
        parser = ArgumentParser()
        self._add_global_arguments(parser)

        defaults = self._argument_defaults()

        sub_parsers = parser.add_subparsers(dest="mode", required=True)

        common = ArgumentParser(add_help=False)
        common.add_argument("--walltime", default=defaults.get("walltime"), help="Job walltime")
        common.add_argument("log_filename", type=Path)
        common.add_argument("command", nargs="+")

        sub_parser = sub_parsers.add_parser("cpu", parents=[common], formatter_class=ArgumentDefaultsHelpFormatter)
        sub_parser.add_argument("--n_tasks", type=int)
        sub_parser.add_argument(
            "--n_tasks_per_proc", type=int, default=defaults.get("cpu_n_tasks_per_proc"), help="Tasks per process"
        )
        sub_parser.add_argument(
            "--n_procs", type=int, default=defaults.get("cpu_n_procs"), help="Processes per job"
        )

        sub_parser = sub_parsers.add_parser("gpu", parents=[common], formatter_class=ArgumentDefaultsHelpFormatter)
        sub_parser.add_argument("--n_tasks", type=int)
        sub_parser.add_argument(
            "--n_tasks_per_proc", type=int, default=defaults.get("gpu_n_tasks_per_proc"), help="Tasks per process"
        )
        sub_parser.add_argument(
            "--n_procs", type=int, default=defaults.get("gpu_n_procs"), help="Processes per job"
        )

        sub_parser = sub_parsers.add_parser("mpi", parents=[common], formatter_class=ArgumentDefaultsHelpFormatter)
        sub_parser.add_argument("--n_procs", type=int, required=True)
        sub_parser.add_argument("--n_nodes", type=int, default=defaults.get("n_nodes"), help="MPI nodes")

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
