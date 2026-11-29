# Copyright (C) 2025 National Institute of Advanced Industrial Science and Technology (AIST)
# SPDX-License-Identifier: MIT

import os
from pathlib import Path
import shlex
import signal
import subprocess
import time

import pytest


BACKENDS = ("local", "pbs", "sge", "slurm")


def pytest_addoption(parser: pytest.Parser) -> None:
    parser.addoption("--job-backend", choices=BACKENDS, action="append", help="Job backend to test (default: local)")


def pytest_generate_tests(metafunc: pytest.Metafunc) -> None:
    selected = metafunc.config.getoption("--job-backend") or ["local"]
    if "backend" in metafunc.fixturenames:
        if "scheduler" in metafunc.fixturenames:
            selected = [name for name in selected if name != "local"]
        elif "local_backend" in metafunc.fixturenames:
            selected = [name for name in selected if name == "local"]
        metafunc.parametrize("backend", selected)


@pytest.fixture
def scheduler(backend: str) -> str:
    return backend


@pytest.fixture
def local_backend(backend: str) -> str:
    return backend


@pytest.fixture
def config_path(backend: str) -> Path:
    return Path(__file__).parent / "config" / f"custom_{backend}.yaml"


@pytest.fixture
def cmd(backend: str, config_path: Path) -> list[str | Path]:
    return ["aiaccel-job", backend, "--config", config_path]


@pytest.fixture
def default_cmd(backend: str, cmd: list[str | Path]) -> list[str | Path]:
    return ["aiaccel-job", backend] if backend == "local" else cmd


def _kill_job(cmd: list[str | Path], tmp_path: Path) -> subprocess.CompletedProcess[str]:
    log_path = tmp_path / "test.log"
    ready_path = tmp_path / "ready"

    # Run job
    pid_path = ready_path.with_name(f"{ready_path.name}.pid")
    boot_id_path = ready_path.with_name(f"{ready_path.name}.boot_id")
    pid_namespace_path = ready_path.with_name(f"{ready_path.name}.pid_namespace")

    command = (
        f"echo $$ > {shlex.quote(str(pid_path))}"  # Get PID
        f" && cat /proc/sys/kernel/random/boot_id"  # Get boot_id
        f" > {shlex.quote(str(boot_id_path))}"
        f" && readlink /proc/$$/ns/pid"  # Get PID namespace
        f" > {shlex.quote(str(pid_namespace_path))}"
        f" && touch {shlex.quote(str(ready_path))}"  # Ready file
        " && exec sleep 10"
    )

    process = subprocess.Popen(
        cmd + ["cpu", log_path, "--", "bash", "-c", command],
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
    )

    assert process.stdout is not None

    for _ in range(60):
        if ready_path.exists():
            break

        time.sleep(1)
    else:
        process.communicate(timeout=60)
        pytest.fail("User program did not start")

    try:
        # Check boot_id and PID
        job_boot_id = boot_id_path.read_text().strip()
        runner_boot_id = Path("/proc/sys/kernel/random/boot_id").read_text().strip()
        assert job_boot_id == runner_boot_id, (
            f"Job runs on a different kernel: job={job_boot_id}, pytest={runner_boot_id}"
        )

        job_pid_namespace = pid_namespace_path.read_text().strip()
        runner_pid_namespace = os.readlink("/proc/self/ns/pid")
        assert job_pid_namespace == runner_pid_namespace, (
            f"Job runs in a different PID namespace: job={job_pid_namespace}, pytest={runner_pid_namespace}"
        )
    except Exception:
        # Do not send a signal using an unverified PID.
        # The user program exits naturally after sleep 10.
        process.communicate(timeout=60)
        raise

    pid = pid_path.read_text().strip()
    os.kill(int(pid), signal.SIGTERM)

    stdout, stderr = process.communicate(timeout=60)
    return subprocess.CompletedProcess(process.args, process.returncode, stdout, stderr)


@pytest.fixture
def job_failure(
    request: pytest.FixtureRequest, cmd: list[str | Path], tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> tuple[subprocess.CompletedProcess[str], Path, int]:
    monkeypatch.chdir(tmp_path)
    log_path = tmp_path / "test.log"
    exit_code = int(request.param)
    if exit_code == 143:
        result = _kill_job(cmd, tmp_path)
    else:
        if exit_code == 1:
            log_path.symlink_to("/dev/full")
            command = "printf 'job output\\n'"
        else:
            command = "echo before failure; exit 7"
        result = subprocess.run(
            cmd + ["cpu", log_path, "--", "bash", "-c", command],
            capture_output=True,
            text=True,
            timeout=60,
        )
    return result, log_path, exit_code
