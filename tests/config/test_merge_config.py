# Copyright (C) 2025 National Institute of Advanced Industrial Science and Technology (AIST)
# SPDX-License-Identifier: MIT

from typing import Any

from omegaconf import DictConfig

import pytest

from aiaccel.config.config import merge_config


def test_merge_config() -> None:
    base_config = {"value": "base", "values": [1, 2]}
    overrides = {"value": "override"}
    expected_config = {"value": "override", "values": [1, 2]}

    config = merge_config(base_config, None, overrides)

    assert isinstance(config, DictConfig)
    assert config == expected_config
    assert merge_config(None) == {}


def test_merge_config_list_root() -> None:
    config: Any = ["value"]

    with pytest.raises(TypeError, match="Merged configuration must be a mapping"):
        merge_config(config)
