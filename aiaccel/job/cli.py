# Copyright (C) 2025 National Institute of Advanced Industrial Science and Technology (AIST)
# SPDX-License-Identifier: MIT

from argparse import ArgumentDefaultsHelpFormatter, ArgumentParser, Namespace
from collections.abc import Callable
from importlib import resources
import os
from pathlib import Path
from typing import cast

from omegaconf import DictConfig

from aiaccel.config import prepare_config, print_config, setup_omegaconf
from aiaccel.job.backends.backend import JobBackend
from aiaccel.job.job import CPUArrayJob, CPUJob, GPUArrayJob, GPUJob, Job, MPIJob, TrainJob

setup_omegaconf()


def load_config(default_config_name: str) -> DictConfig:
    parser = ArgumentParser(add_help=False)
    parser.add_argument("--print_config", action="store_true")
    parser.add_argument("--config", type=Path)
    args, _ = parser.parse_known_args()
    path = args.config or os.environ.get("AIACCEL_JOB_CONFIG")
    if path is None:
        path = Path(str(resources.files("aiaccel.job.apps.config") / default_config_name))
    config = cast(DictConfig, prepare_config(Path(path)))
    if args.print_config:
        print_config(config)
    return config


def prepare_argument_parser(config: DictConfig) -> ArgumentParser:
    parser = ArgumentParser()
    parser.add_argument("--print_config", action="store_true")
    parser.add_argument("--config", type=Path)
    sub_parsers = parser.add_subparsers(dest="mode", required=True)

    common = ArgumentParser(add_help=False)
    common.add_argument("--walltime", default=config.walltime, help="Job walltime")
    common.add_argument("log_filename", type=Path)
    common.add_argument("command", nargs="+")

    for mode in ("cpu", "gpu"):
        sub_parser = sub_parsers.add_parser(
            mode, parents=[common], formatter_class=ArgumentDefaultsHelpFormatter
        )
        array = config[f"{mode}-array"]
        sub_parser.add_argument("--n_tasks", type=int)
        sub_parser.add_argument(
            "--n_tasks_per_proc", type=int, default=array.n_tasks_per_proc, help="Tasks per process"
        )
        sub_parser.add_argument("--n_procs", type=int, default=array.n_procs, help="Processes per job")

    sub_parser = sub_parsers.add_parser("mpi", parents=[common], formatter_class=ArgumentDefaultsHelpFormatter)
    sub_parser.add_argument("--n_procs", type=int, required=True)
    sub_parser.add_argument("--n_nodes", type=int, default=config["mpi"].n_nodes, help="MPI nodes")

    sub_parser = sub_parsers.add_parser("train", parents=[common], formatter_class=ArgumentDefaultsHelpFormatter)
    sub_parser.add_argument("--n_gpus", type=int)

    return parser


def create_job(args: Namespace) -> Job:
    common = {"command": args.command, "log_filename": args.log_filename, "walltime": args.walltime}
    match args.mode:
        case "cpu" | "gpu" if args.n_tasks is not None:
            cls = CPUArrayJob if args.mode == "cpu" else GPUArrayJob
            return cls(
                **common,
                n_tasks=args.n_tasks,
                n_tasks_per_proc=args.n_tasks_per_proc,
                n_procs=args.n_procs,
            )
        case "cpu":
            return CPUJob(**common)
        case "gpu":
            return GPUJob(**common)
        case "mpi":
            return MPIJob(**common, n_procs=args.n_procs, n_nodes=args.n_nodes)
        case "train":
            return TrainJob(**common, n_gpus=args.n_gpus)
        case _:
            raise ValueError(f"Unsupported job mode: {args.mode}")


def create_main(backend_cls: type[JobBackend], default_config_name: str) -> Callable[[], None]:
    """Create an argument-free CLI entry point for a backend."""

    def main() -> None:
        config = load_config(default_config_name)
        args = prepare_argument_parser(config).parse_args()
        backend_cls(config).run(create_job(args))

    return main
