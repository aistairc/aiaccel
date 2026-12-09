# Copyright (C) 2025 National Institute of Advanced Industrial Science and Technology (AIST)
# SPDX-License-Identifier: MIT

from pathlib import Path

from omegaconf import OmegaConf

import pytest

from aiaccel.job.apps.pbs import PBSBackend
from aiaccel.job.backends.shell_backend import ShellArguments


def test_status_paths(tmp_path: Path) -> None:
    args = ShellArguments(
        mode="cpu-array", n_tasks=9, n_tasks_per_proc=2, n_procs=2, log_filename=tmp_path / "test.log"
    )
    backend = PBSBackend(args, OmegaConf.create({}))

    status, statuses, _ = backend._status_paths()

    assert status == tmp_path / "test.${PBS_ARRAY_INDEX}.out"
    assert statuses == [tmp_path / f"test.{index}.out" for index in [1, 5, 9]]


@pytest.mark.parametrize("n_tasks", [0, -1, None])
def test_invalid_array_counts(n_tasks: int | None, tmp_path: Path) -> None:
    args = ShellArguments(
        mode="cpu-array", n_tasks=n_tasks, n_tasks_per_proc=2, n_procs=2, log_filename=tmp_path / "test.log"
    )
    backend = PBSBackend(args, OmegaConf.create({}))

    with pytest.raises(ValueError, match="Array task and process counts must be positive"):
        backend._status_paths()


@pytest.mark.parametrize("exit_code", [0, 7])
def test_wait_for_status_files(exit_code: int, tmp_path: Path) -> None:
    backend = PBSBackend(ShellArguments(), OmegaConf.create({}))
    path = tmp_path / "test.out"
    path.write_text(str(exit_code))

    if exit_code == 0:
        backend._wait_for_status_files([path])
        assert not path.exists()
    else:
        with pytest.raises(RuntimeError, match="Job failed with 7 exit code"):
            backend._wait_for_status_files([path])
        assert path.read_text() == "7"
