# Copyright (C) 2025 National Institute of Advanced Industrial Science and Technology (AIST)
# SPDX-License-Identifier: MIT

from abc import ABC
from dataclasses import dataclass
from pathlib import Path
from typing import ClassVar


@dataclass
class Job(ABC):
    """A workload independent of its execution backend."""

    command: list[str]
    log_filename: Path
    walltime: str | None = None
    mode: ClassVar[str]


@dataclass
class CPUJob(Job):
    mode: ClassVar[str] = "cpu"


@dataclass
class GPUJob(Job):
    mode: ClassVar[str] = "gpu"


@dataclass
class CPUArrayJob(Job):
    n_tasks: int = 1
    n_tasks_per_proc: int | None = None
    n_procs: int | None = None
    mode: ClassVar[str] = "cpu-array"


@dataclass
class GPUArrayJob(Job):
    n_tasks: int = 1
    n_tasks_per_proc: int | None = None
    n_procs: int | None = None
    mode: ClassVar[str] = "gpu-array"


@dataclass
class TrainJob(Job):
    n_gpus: int | None = None
    mode: ClassVar[str] = "train"


@dataclass
class MPIJob(Job):
    n_procs: int = 1
    n_nodes: int | None = None
    mode: ClassVar[str] = "mpi"
