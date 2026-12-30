# Copyright (C) 2026 National Institute of Advanced Industrial Science and Technology (AIST)
# SPDX-License-Identifier: MIT

import pytest

from aiaccel.job.utils.get_rank import get_rank

_RANK_KEYS = (
    "GLOBAL_RANK",
    "RANK",
    "OMPI_COMM_WORLD_RANK",
    "PMI_RANK",
    "MV2_COMM_WORLD_RANK",
    "SLURM_PROCID",
    "LOCAL_RANK",
)


def _clear_rank_env(monkeypatch: pytest.MonkeyPatch) -> None:
    for key in _RANK_KEYS:
        monkeypatch.delenv(key, raising=False)


def test_get_rank_uses_local_rank_fallback(monkeypatch: pytest.MonkeyPatch) -> None:
    _clear_rank_env(monkeypatch)
    monkeypatch.setenv("LOCAL_RANK", "3")
    assert get_rank() == 3


@pytest.mark.parametrize(
    "global_key",
    [
        "GLOBAL_RANK",
        "RANK",
        "OMPI_COMM_WORLD_RANK",
        "PMI_RANK",
        "MV2_COMM_WORLD_RANK",
        "SLURM_PROCID",
    ],
)
def test_get_rank_prefers_global_rank_over_local_rank(monkeypatch: pytest.MonkeyPatch, global_key: str) -> None:
    _clear_rank_env(monkeypatch)
    monkeypatch.setenv(global_key, "5")
    monkeypatch.setenv("LOCAL_RANK", "1")
    assert get_rank() == 5


def test_get_rank_ignores_invalid_local_rank(monkeypatch: pytest.MonkeyPatch) -> None:
    _clear_rank_env(monkeypatch)
    monkeypatch.setenv("LOCAL_RANK", "not-an-int")
    assert get_rank(default=7) == 7
