# Copyright (C) 2025 National Institute of Advanced Industrial Science and Technology (AIST)
# SPDX-License-Identifier: MIT

from argparse import ArgumentParser
from pathlib import Path

import pytest

from aiaccel.job.backends.backend import JobArguments, JobBackend


@pytest.fixture
def parser() -> ArgumentParser:
    parser = ArgumentParser()
    JobBackend._add_job_arguments(
        parser,
        walltime="00:10:00",
        cpu_n_tasks_per_proc=2,
        cpu_n_procs=4,
        gpu_n_tasks_per_proc=3,
        gpu_n_procs=2,
        mpi_n_nodes=1,
        gpu_n_gpus_per_proc=2,
    )
    return parser


@pytest.mark.parametrize(
    ("arguments", "mode", "n_procs", "n_tasks_per_proc"),
    [
        (["cpu"], "cpu", 4, 2),
        (["cpu", "--n_tasks=5"], "cpu-array", 4, 2),
        (["gpu"], "gpu", 2, 3),
        (["gpu", "--n_tasks=5"], "gpu-array", 2, 3),
        (["mpi", "--n_procs=3"], "mpi", 3, None),
        (["train", "--n_gpus=2"], "train", None, None),
    ],
)
def test_parse_arguments(
    parser: ArgumentParser, arguments: list[str], mode: str, n_procs: int | None, n_tasks_per_proc: int | None
) -> None:
    args = JobArguments()
    parser.parse_args(arguments + ["test.log", "--", "echo", "hello world"], namespace=args)

    assert args.mode == mode
    assert args.log_filename == Path("test.log")
    assert args.command == ["echo", "hello world"]
    assert args.walltime == "00:10:00"
    assert args.n_procs == n_procs
    assert args.n_tasks_per_proc == n_tasks_per_proc
    if mode.startswith("gpu"):
        assert args.n_gpus_per_proc == 2
    if mode == "mpi":
        assert args.n_nodes == 1
    if mode == "train":
        assert args.n_gpus == 2


def test_override_array_arguments(parser: ArgumentParser) -> None:
    args = JobArguments()
    parser.parse_args(
        ["gpu", "--n_tasks=7", "--n_tasks_per_proc=4", "--n_procs=3", "--n_gpus_per_proc=5", "test.log", "true"],
        namespace=args,
    )

    assert args.mode == "gpu-array"
    assert args.n_tasks == 7
    assert args.n_tasks_per_proc == 4
    assert args.n_procs == 3
    assert args.n_gpus_per_proc == 5


def test_mpi_requires_n_procs(parser: ArgumentParser) -> None:
    with pytest.raises(SystemExit):
        parser.parse_args(["mpi", "test.log", "true"])
