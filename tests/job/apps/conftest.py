# Copyright (C) 2025 National Institute of Advanced Industrial Science and Technology (AIST)
# SPDX-License-Identifier: MIT

from pathlib import Path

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
