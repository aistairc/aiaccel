# Copyright (C) 2025 National Institute of Advanced Industrial Science and Technology (AIST)
# SPDX-License-Identifier: MIT

from pathlib import Path
import subprocess

import pytest


@pytest.mark.parametrize(
    "base_args",
    [
        ["cpu"],
        ["cpu", "--n_tasks=10"],
        ["gpu"],
        ["gpu", "--n_tasks=10"],
    ],
)
def test_default(
    default_cmd: list[str | Path], base_args: list[str], tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.chdir(tmp_path)
    log_path = tmp_path / "test.log"

    subprocess.run(
        default_cmd + base_args + [log_path, "--", "sleep", "0"],
        check=True,
    )


def test_config_from_argparse(
    cmd: list[str | Path], config_path: Path, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.chdir(tmp_path)
    log_path = tmp_path / "test.log"

    subprocess.run(
        cmd + ["cpu", log_path, "sleep", "0"],
        check=True,
    )

    with open(tmp_path / "config_path.txt") as f:
        assert Path(f.read().rstrip("\n")) == config_path


def test_config_from_environ(
    backend: str, config_path: Path, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.chdir(tmp_path)
    log_path = tmp_path / "test.log"
    monkeypatch.setenv("AIACCEL_JOB_CONFIG", str(config_path))

    subprocess.run(
        ["aiaccel-job", backend, "cpu", log_path, "--", "sleep", "0"],
        check=True,
    )

    with open(tmp_path / "config_path.txt") as f:
        assert Path(f.read().rstrip("\n")) == config_path


# TODO: Add tests for log filenames containing shell metacharacters
# and other characters that require escaping.
@pytest.mark.parametrize("mode", ["cpu", "gpu"])
@pytest.mark.parametrize(
    "log_filename",
    [
        "test.log",
        "test log.log",
    ],
)
def test_run(
    cmd: list[str | Path], mode: str, tmp_path: Path, log_filename: str, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.chdir(tmp_path)
    log_path = tmp_path / log_filename

    subprocess.run(
        cmd + [mode, log_path, "--", "echo", "hello"],
        check=True,
    )

    assert log_path.exists()
    assert "hello\n" in log_path.read_text()


@pytest.mark.parametrize("mode", ["cpu", "gpu"])
@pytest.mark.parametrize("log_name", ["test.log", "test log.log"])
def test_array(
    cmd: list[str | Path], mode: str, tmp_path: Path, monkeypatch: pytest.MonkeyPatch, log_name: str
) -> None:
    monkeypatch.chdir(tmp_path)
    log_path = tmp_path / log_name

    subprocess.run(
        cmd
        + [
            mode,
            "--n_tasks=5",
            "--n_tasks_per_proc=2",
            "--n_procs=2",
            log_path,
            "--",
            "bash",
            "-c",
            'for ((i=TASK_INDEX; i<TASK_INDEX+TASK_STEPSIZE && i<=5; i++)); do echo "task=$i"; done',
        ],
        check=True,
        timeout=60,
    )

    tasks = [
        int(line.removeprefix("task="))
        for path in tmp_path.glob("*.log")
        if path != log_path
        for line in path.read_text().splitlines()
        if line.startswith("task=")
    ]
    assert sorted(tasks) == [1, 2, 3, 4, 5]


@pytest.mark.parametrize("job_failure", [7, 143, 1], indirect=True, ids=["exit", "sigterm", "log-write"])
def test_failure(job_failure: tuple[subprocess.CompletedProcess[str], Path, int]) -> None:
    result, log_path, exit_code = job_failure
    assert result.returncode == 1
    if exit_code != 1:
        assert log_path.exists()
    if exit_code == 7:
        assert "before failure\n" in log_path.read_text()


def test_gpu_array_devices(cmd: list[str | Path], tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.chdir(tmp_path)
    log_path = tmp_path / "test.log"

    subprocess.run(
        cmd
        + [
            "gpu",
            "--n_tasks=2",
            "--n_tasks_per_proc=1",
            "--n_procs=2",
            "--n_gpus_per_proc=2",
            log_path,
            "--",
            "bash",
            "-c",
            'echo "devices=$CUDA_VISIBLE_DEVICES"',
        ],
        check=True,
        timeout=60,
    )

    devices = [
        line.removeprefix("devices=")
        for path in tmp_path.glob("*.log")
        if path != log_path
        for line in path.read_text().splitlines()
        if line.startswith("devices=")
    ]
    assert sorted(devices) == ["0,1", "2,3"]
