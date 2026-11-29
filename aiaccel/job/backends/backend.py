# Copyright (C) 2025 National Institute of Advanced Industrial Science and Technology (AIST)
# SPDX-License-Identifier: MIT

from typing import Any, Generic, Literal, TypeVar
from typing_extensions import Self

from abc import ABC, abstractmethod
from argparse import Action, ArgumentDefaultsHelpFormatter, ArgumentParser, Namespace
from pathlib import Path


class OverrideMode(Action):
    def __init__(self, *args: Any, mode: str, **kwargs: Any) -> None:
        super().__init__(*args, **kwargs)
        self.mode = mode

    def __call__(
        self, parser: ArgumentParser, namespace: Namespace, values: Any, option_string: str | None = None
    ) -> None:
        setattr(namespace, self.dest, values)
        namespace.mode = self.mode


class JobArguments(Namespace):
    mode: Literal["cpu", "cpu-array", "gpu", "gpu-array", "mpi", "train"]
    log_filename: Path
    command: list[str]

    walltime: str | None = None
    n_tasks: int | None = None
    n_tasks_per_proc: int | None = None
    n_procs: int | None = None
    n_nodes: int | None = None
    n_gpus: int | None = None
    n_gpus_per_proc: int = 1


ArgsT = TypeVar("ArgsT", bound=JobArguments)


class JobBackend(ABC, Generic[ArgsT]):
    """Common CLI implementation for job backends."""

    def __init__(self, args: ArgsT) -> None:
        self.args = args

    @classmethod
    def main(cls) -> None:
        cls.from_cli().run()

    @classmethod
    @abstractmethod
    def from_cli(cls) -> Self:
        """Create a backend from CLI arguments."""

    @staticmethod
    def _add_job_arguments(
        parser: ArgumentParser,
        *,
        walltime: str | None,
        cpu_n_tasks_per_proc: int | None,
        cpu_n_procs: int | None,
        gpu_n_tasks_per_proc: int | None,
        gpu_n_procs: int | None,
        mpi_n_nodes: int | None,
        gpu_n_gpus_per_proc: int = 1,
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
        sub_parser.add_argument(
            "--n_gpus_per_proc", type=int, default=gpu_n_gpus_per_proc, help="GPUs per process"
        )

        sub_parser = sub_parsers.add_parser("mpi", parents=[common], formatter_class=ArgumentDefaultsHelpFormatter)
        sub_parser.add_argument("--n_procs", type=int, required=True)
        sub_parser.add_argument("--n_nodes", type=int, default=mpi_n_nodes, help="MPI nodes")

        sub_parser = sub_parsers.add_parser("train", parents=[common], formatter_class=ArgumentDefaultsHelpFormatter)
        sub_parser.add_argument("--n_gpus", type=int)

    @abstractmethod
    def run(self) -> None:
        """Run the requested job to completion."""
