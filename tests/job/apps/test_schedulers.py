# Copyright (C) 2025 National Institute of Advanced Industrial Science and Technology (AIST)
# SPDX-License-Identifier: MIT

from collections.abc import Callable
from pathlib import Path
import re
import subprocess
import time

import pytest

from tests.job.apps.test_common import job_failure_fixture as job_failure_fixture


def _get_job_id(scheduler: str, stdout: str) -> str:
    if scheduler == "sge":
        match = re.search(r"Your job(?:-array)? (\d+)", stdout)
        assert match is not None
        return match.group(1)
    if scheduler == "slurm":
        return stdout.split()[-1]
    assert stdout.strip()
    return stdout.strip()


def _is_job_running(scheduler: str, job_id: str) -> bool:
    if scheduler == "slurm":
        result = subprocess.run(["squeue", "-j", job_id, "-h"], capture_output=True, text=True, check=True)
        return bool(result.stdout.strip())
    command = ["qstat", "-j", job_id] if scheduler == "sge" else ["qstat", job_id]
    result = subprocess.run(command, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    return result.returncode == 0


def _cancel_job(scheduler: str, job_id: str) -> None:
    subprocess.run(["scancel" if scheduler == "slurm" else "qdel", job_id], check=True)


@pytest.mark.parametrize("job_failure", [7, 143, 1], indirect=True, ids=["exit", "sigterm", "log-write"])
def test_exit_status(scheduler: str, job_failure: tuple[subprocess.CompletedProcess[str], Path, int]) -> None:
    result, log_path, exit_code = job_failure
    job_id = _get_job_id(scheduler, result.stdout.splitlines()[0])
    for _ in range(30):
        if not _is_job_running(scheduler, job_id):
            break
        time.sleep(1)
    else:
        pytest.fail(f"Job {job_id} did not terminate")

    assert result.returncode == 1
    assert f"Job failed with {exit_code} exit code." in result.stderr
    assert log_path.with_suffix(".out").read_text().strip() == str(exit_code)


def test_cpu_cancel_job(
    scheduler: str,
    cmd: list[str | Path],
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.chdir(tmp_path)

    log_path = tmp_path / "test.log"
    status_path = tmp_path / "test.out"
    ready_path = tmp_path / "ready"

    process = subprocess.Popen(
        cmd
        + [
            "cpu",
            log_path,
            "--",
            "bash",
            "-c",
            f"touch {ready_path}; sleep 10; exit 0",
        ],
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
    )

    assert process.stdout is not None
    job_id = _get_job_id(scheduler, process.stdout.readline())

    for _ in range(60):
        if ready_path.exists():
            break

        time.sleep(1)
    else:
        _cancel_job(scheduler, job_id)
        pytest.fail(f"Job {job_id} did not start")

    _cancel_job(scheduler, job_id)

    _, stderr = process.communicate(timeout=30)
    for _ in range(30):
        if not _is_job_running(scheduler, job_id):
            break
        time.sleep(1)
    else:
        pytest.fail(f"Job {job_id} did not terminate")

    cancel_status = 140 if scheduler == "sge" else 143

    assert process.returncode == 1
    assert f"Job failed with {cancel_status} exit code." in stderr

    assert log_path.exists()

    assert status_path is not None
    assert status_path.exists()
    assert status_path.read_text().strip() == str(cancel_status)


@pytest.mark.parametrize("log_name", ["test.log", "test log.log"])
def test_array_distribution(scheduler: str, cmd: list[str | Path], tmp_path: Path, log_name: str) -> None:
    log_path = tmp_path / log_name
    subprocess.run(
        cmd
        + [
            "cpu",
            "--n_tasks=5",
            "--n_tasks_per_proc=2",
            "--n_procs=2",
            log_path,
            "--",
            "bash",
            "-c",
            'echo "$TASK_INDEX:$TASK_STEPSIZE"',
        ],
        cwd=tmp_path,
        check=True,
        timeout=60,
    )
    for suffix, expected in [("1-1", "1:2"), ("1-2", "3:2"), ("5-1", "5:2")]:
        assert (tmp_path / f"{log_path.stem}.{suffix}.log").read_text().strip() == expected


def _get_test_command(cmd: list[str | Path], tmp_path: Path) -> list[str | Path]:
    runs_path = tmp_path / "runs.txt"
    return cmd + [
        "cpu",
        tmp_path / "test.log",
        "--",
        "bash",
        "-c",
        f"echo ran >> {str(runs_path)}",
    ]


def _run_initial_job(command: list[str | Path], tmp_path: Path) -> None:
    runs_path = tmp_path / "runs.txt"
    subprocess.run(command, cwd=tmp_path, check=True, timeout=60)
    assert runs_path.read_text().splitlines() == ["ran"]
    assert not (tmp_path / "test.out").exists()


def test_skip_completed_job(scheduler: str, cmd: list[str | Path], tmp_path: Path) -> None:
    command = _get_test_command(cmd, tmp_path)
    _run_initial_job(command, tmp_path)
    status_path = tmp_path / "test.out"
    status_path.write_text("0\n")

    subprocess.run(command, cwd=tmp_path, check=True, timeout=60)

    assert (tmp_path / "runs.txt").read_text().splitlines() == ["ran"]
    assert not status_path.exists()


def test_resubmit_job_with_changed_script(scheduler: str, cmd: list[str | Path], tmp_path: Path) -> None:
    command = _get_test_command(cmd, tmp_path)
    _run_initial_job(command, tmp_path)
    script_path = tmp_path / "test.sh"
    status_path = tmp_path / "test.out"
    status_path.write_text("0\n")

    # Change script
    script_path.write_text(script_path.read_text() + "\n# changed\n")

    subprocess.run(command, cwd=tmp_path, check=True, timeout=60)

    assert (tmp_path / "runs.txt").read_text().splitlines() == ["ran", "ran"]
    assert not status_path.exists()


def test_resubmit_job_missing_script(scheduler: str, cmd: list[str | Path], tmp_path: Path) -> None:
    command = _get_test_command(cmd, tmp_path)
    _run_initial_job(command, tmp_path)
    script_path = tmp_path / "test.sh"
    status_path = tmp_path / "test.out"
    status_path.write_text("0\n")

    # Remove script
    script_path.unlink()

    subprocess.run(command, cwd=tmp_path, check=True, timeout=60)

    assert (tmp_path / "runs.txt").read_text().splitlines() == ["ran", "ran"]
    assert not status_path.exists()


@pytest.mark.parametrize("exit_code", [1, None], ids=["failed", "missing-status"])
def test_resubmit_job_without_successful_status(
    scheduler: str, cmd: list[str | Path], tmp_path: Path, exit_code: int | None
) -> None:
    command = _get_test_command(cmd, tmp_path)
    _run_initial_job(command, tmp_path)
    status_path = tmp_path / "test.out"
    if exit_code is not None:
        status_path.write_text(f"{exit_code}\n")

    subprocess.run(command, cwd=tmp_path, check=True, timeout=60)

    assert (tmp_path / "runs.txt").read_text().splitlines() == ["ran", "ran"]
    assert not status_path.exists()


def test_resubmit_job_with_changed_mode(
    scheduler: str,
    cmd: list[str | Path],
    tmp_path: Path,
) -> None:
    command = _get_test_command(cmd, tmp_path)
    _run_initial_job(command, tmp_path)

    status_path = tmp_path / "test.out"
    status_path.write_text("0\n")

    # Change the job mode
    gpu_command = command.copy()
    gpu_command[len(cmd)] = "gpu"

    subprocess.run(
        gpu_command,
        cwd=tmp_path,
        check=True,
        timeout=60,
    )

    assert (tmp_path / "runs.txt").read_text().splitlines() == ["ran", "ran"]
    assert not status_path.exists()


def _wait_until(
    condition: Callable[[], bool],
    *,
    timeout: float,
    interval: float = 1.0,
    message: str,
) -> None:
    deadline = time.monotonic() + timeout
    while not condition():
        if time.monotonic() >= deadline:
            pytest.fail(message)
        time.sleep(interval)


@pytest.mark.parametrize("exit_code", [0, 7, None], ids=["success", "failed", "missing-status"])
def test_resubmit_array_job_after_kill(
    scheduler: str,
    cmd: list[str | Path],
    tmp_path: Path,
    exit_code: int | None,
) -> None:
    log_path = tmp_path / "test.log"
    release_path = tmp_path / "release"
    retry_path = tmp_path / "retry"

    statuses = [tmp_path / f"test.{i}.out" for i in range(1, 4)]
    runs_paths = [tmp_path / f"runs.{i}.txt" for i in range(1, 4)]

    command = cmd + [
        "cpu",
        "--n_tasks=3",
        "--n_tasks_per_proc=1",
        "--n_procs=1",
        log_path,
        "--",
        "bash",
        "-c",
        'if [ "$TASK_INDEX" -ne 1 ]; then '
        "while [ ! -f release ]; do sleep 1; done; "
        "fi; "
        'echo ran >> "runs.${TASK_INDEX}.txt"; '
        'if [ "$TASK_INDEX" -eq 2 ] && [ ! -f retry ]; '
        f"then exit {exit_code or 0}; fi",
    ]

    # Submit the initial array job
    process = subprocess.Popen(
        command,
        cwd=tmp_path,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
    )

    try:
        assert process.stdout is not None
        job_id = _get_job_id(scheduler, process.stdout.readline())

        # Wait for the first task to complete
        _wait_until(
            statuses[0].exists,
            timeout=60,
            interval=0.1,
            message="The first task status file was not generated",
        )

        # Allow aiaccel-job to process the first status file
        time.sleep(3)

        assert process.poll() is None
        assert not any(status.exists() for status in statuses[1:])

        # Kill only the aiaccel-job process
        process.kill()
        process.communicate(timeout=30)

        # Verify that the first status file is preserved
        assert statuses[0].exists()
        assert statuses[0].read_text().strip() == "0"

        # Allow the remaining tasks to complete
        release_path.touch()

        # Wait for all status files
        _wait_until(
            lambda: all(status.exists() for status in statuses),
            timeout=60,
            message="Array job status files were not generated",
        )

        # Wait for the array job to terminate
        _wait_until(
            lambda: not _is_job_running(scheduler, job_id),
            timeout=30,
            message=f"Job {job_id} did not terminate",
        )

        assert [status.read_text().strip() for status in statuses] == ["0", str(exit_code or 0), "0"]

        for runs_path in runs_paths:
            assert runs_path.read_text().splitlines() == ["ran"]

        # missing-status
        if exit_code is None:
            statuses[1].unlink()

        # Ensure that all tasks succeed on resubmission
        retry_path.touch()

        # Run aiaccel-job again with the same command
        subprocess.run(command, cwd=tmp_path, check=True, timeout=60)

        expected_runs = ["ran"] if exit_code == 0 else ["ran", "ran"]

        for runs_path in runs_paths:
            assert runs_path.read_text().splitlines() == expected_runs

        assert all(not status.exists() for status in statuses)

    finally:
        release_path.touch()
        if process.poll() is None:
            process.kill()
            process.communicate(timeout=30)
