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


@pytest.mark.parametrize(
    ("status_values", "expected"),
    [
        (["0\n"], True),
        (["1\n"], False),
        (["0\n", "0\n"], True),
        (["0\n", "1\n"], False),
        (["0\n", None], False),
    ],
    ids=["single-success", "single-failure", "array-success", "array-failure", "array-missing"],
)
def test_skip_job_submission_checks_status_files(
    tmp_path: Path, status_values: list[str | None], expected: bool
) -> None:
    backend = PBSBackend(ShellArguments(), OmegaConf.create({}))
    script = "#! /bin/bash\necho test\n"
    script_filename = tmp_path / "test.sh"
    script_filename.write_text(script)

    status_filenames = []
    for index, value in enumerate(status_values, start=1):
        status_filename = tmp_path / f"test.{index}.out"
        status_filenames.append(status_filename)
        if value is not None:
            status_filename.write_text(value)

    assert backend._is_skip_job_submission(script_filename, script, status_filenames) is expected


@pytest.mark.parametrize(
    ("saved_script", "expected"),
    [
        ("#! /bin/bash\necho test\n", True),
        ("#! /bin/bash\necho changed\n", False),
        (None, False),
    ],
    ids=["matching-script", "changed-script", "missing-script"],
)
def test_skip_job_submission_checks_script(tmp_path: Path, saved_script: str | None, expected: bool) -> None:
    backend = PBSBackend(ShellArguments(), OmegaConf.create({}))
    script = "#! /bin/bash\necho test\n"
    script_filename = tmp_path / "test.sh"
    if saved_script is not None:
        script_filename.write_text(saved_script)

    status_filename = tmp_path / "test.out"
    status_filename.write_text("0\n")

    assert backend._is_skip_job_submission(script_filename, script, [status_filename]) is expected
