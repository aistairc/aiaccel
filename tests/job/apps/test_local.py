# Copyright (C) 2025 National Institute of Advanced Industrial Science and Technology (AIST)
# SPDX-License-Identifier: MIT

from pathlib import Path
import subprocess

import pytest

pytestmark = pytest.mark.usefixtures("local_backend")


def test_local_log_output(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.chdir(tmp_path)
    log_path = tmp_path / "test.log"

    config_path = Path(__file__).parent / "config" / "custom_local.yaml"

    subprocess.run(
        ["aiaccel-job", "local", "--config", config_path, "cpu", log_path, "--", "echo", "test run"],
        check=True,
    )

    hostname = subprocess.check_output(["hostname"], text=True).strip()

    log_output = f"""\
Hostname: {hostname}
{config_path}
before command
test run
after command
"""
    assert log_path.read_text() == log_output


@pytest.mark.parametrize("log_name", ["test.log", "test log.log"])
def test_array_distribution(tmp_path: Path, log_name: str) -> None:
    log_path = tmp_path / log_name
    subprocess.run(
        [
            "aiaccel-job",
            "local",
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
    assert (tmp_path / f"{log_path.stem}.1.log").read_text().strip() == "1:3"
    assert (tmp_path / f"{log_path.stem}.2.log").read_text().strip() == "4:3"
