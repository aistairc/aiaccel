# Copyright (C) 2025 National Institute of Advanced Industrial Science and Technology (AIST)
# SPDX-License-Identifier: MIT

from pathlib import Path
import subprocess

import pytest

from tests.job.apps.base_job_tests import BaseJobTests


class TestLocal(BaseJobTests):
    use_config_default = False

    # Skip test_cpu_cancel_job in local
    def skip_cpu_cancel_job(self) -> None:
        pytest.skip("Scheduler cancellation is not supported")


def test_local_log_output(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.chdir(tmp_path)
    log_path = tmp_path / "test.log"

    config_path = Path(__file__).parent / "config" / "custom_local.yaml"

    subprocess.run(
        TestLocal.cmd + ["--config", config_path, "cpu", log_path, "--", "echo", "test run"],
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
