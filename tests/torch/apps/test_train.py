# Copyright (C) 2025 National Institute of Advanced Industrial Science and Technology (AIST)
# SPDX-License-Identifier: MIT

from pathlib import Path
import sys
from unittest.mock import Mock

from omegaconf import OmegaConf

import lightning as lt
import pytest

from aiaccel.torch.apps import train
from aiaccel.torch.lightning.callbacks import RankSeedCallback


@pytest.mark.parametrize(
    ("mode", "expected_seed", "add_callback"),
    [
        (None, 42, True),
        ("per_rank", 42, True),
        ("shared", 42, False),
        ("legacy", 42, False),
    ],
)
def test_seed_mode(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, mode: str | None, expected_seed: int, add_callback: bool
) -> None:
    config = OmegaConf.create({"seed": 42, "trainer": {}, "task": {}, "datamodule": {}})
    if mode is not None:
        config.seed_mode = mode
    config_path = tmp_path / "config.yaml"
    OmegaConf.save(config, config_path)

    trainer = Mock()
    trainer.callbacks = []
    seed_everything = Mock()
    monkeypatch.setattr(sys, "argv", ["train", str(config_path)])
    monkeypatch.setattr(train, "get_rank", lambda: 0)
    monkeypatch.setattr(lt, "seed_everything", seed_everything)
    monkeypatch.setattr(train, "instantiate", Mock(side_effect=[trainer, Mock(), Mock()]))
    monkeypatch.setattr(train, "collect_git_status_from_config", Mock(return_value=[]))
    monkeypatch.setattr(train, "print_git_status", Mock())

    train.main()

    seed_everything.assert_called_once_with(expected_seed, workers=True)
    saved_config = OmegaConf.load(tmp_path / "merged_config.yaml")
    if mode is None:
        assert "seed_mode" not in saved_config
    else:
        assert saved_config.seed_mode == mode
    assert len(trainer.callbacks) == int(add_callback)
    if add_callback:
        assert isinstance(trainer.callbacks[0], RankSeedCallback)
        assert trainer.callbacks[0].seed == 42


@pytest.mark.parametrize("mode", ["shared", "legacy", "per_rank"])
def test_seed_mode_nonzero_rank(tmp_path: Path, monkeypatch: pytest.MonkeyPatch, mode: str) -> None:
    config_path = tmp_path / "config.yaml"
    OmegaConf.save(OmegaConf.create({"seed": 42, "trainer": {}, "task": {}, "datamodule": {}}), config_path)

    trainer = Mock()
    callback = RankSeedCallback(42)
    trainer.callbacks = [callback]
    seed_everything = Mock()
    monkeypatch.setattr(sys, "argv", ["train", str(config_path), f"seed_mode={mode}"])
    monkeypatch.setattr(train, "get_rank", lambda: 3)
    monkeypatch.setattr(lt, "seed_everything", seed_everything)
    monkeypatch.setattr(train, "instantiate", Mock(side_effect=[trainer, Mock(), Mock()]))

    train.main()

    seed_everything.assert_called_once_with(45 if mode == "legacy" else 42, workers=True)
    assert trainer.callbacks == [callback]


def test_no_seed(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    config_path = tmp_path / "config.yaml"
    OmegaConf.save(OmegaConf.create({"trainer": {}, "task": {}, "datamodule": {}}), config_path)
    trainer = Mock()
    trainer.callbacks = []
    seed_everything = Mock()
    monkeypatch.setattr(sys, "argv", ["train", str(config_path)])
    monkeypatch.setattr(train, "get_rank", lambda: 1)
    monkeypatch.setattr(lt, "seed_everything", seed_everything)
    monkeypatch.setattr(train, "instantiate", Mock(side_effect=[trainer, Mock(), Mock()]))

    train.main()

    seed_everything.assert_not_called()
    assert trainer.callbacks == []


def test_invalid_seed_mode(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    config_path = tmp_path / "config.yaml"
    OmegaConf.save(OmegaConf.create({"seed": 42, "seed_mode": "invalid"}), config_path)
    monkeypatch.setattr(sys, "argv", ["train", str(config_path)])
    monkeypatch.setattr(train, "get_rank", lambda: 0)

    with pytest.raises(ValueError, match="Invalid seed_mode"):
        train.main()
