# Copyright (C) 2025 National Institute of Advanced Industrial Science and Technology (AIST)
# SPDX-License-Identifier: MIT

from typing import Any

from pathlib import Path

from omegaconf import OmegaConf as oc  # noqa: N813

import pytest

from aiaccel.config.config import load_config_file


def test_load_config_with_base(tmp_path: Path) -> None:
    base_config = {"model": {"name": "base", "epochs": 10}}
    file_config = {"_base_": "base.yaml", "model": {"epochs": 100}}
    expected_config = {"model": {"name": "base", "epochs": 100}}

    config_path = tmp_path / "config.yaml"
    oc.save(base_config, tmp_path / "base.yaml")
    oc.save(file_config, config_path)

    config = load_config_file(config_path)

    assert config == expected_config


def test_load_config_with_multiple_bases(tmp_path: Path) -> None:
    base1_config = {
        "model": {
            "name": "resnet",
            "epochs": 50,
            "optimizer": {"name": "adam", "lr": 0.001},
        },
        "base1_only": "value1",
    }
    base2_config = {
        "model": {"epochs": 100, "optimizer": {"lr": 0.01}},
        "base2_only": "value2",
    }
    file_config = {
        "_base_": ["base1.yaml", "base2.yaml"],
        "model": {"optimizer": {"name": "sgd"}},
    }
    expected_config = {
        "model": {
            "name": "resnet",
            "epochs": 50,
            "optimizer": {
                "name": "sgd",
                "lr": 0.001,
            },
        },
        "base1_only": "value1",
        "base2_only": "value2",
    }

    config_path = tmp_path / "config.yaml"
    oc.save(base1_config, tmp_path / "base1.yaml")
    oc.save(base2_config, tmp_path / "base2.yaml")
    oc.save(file_config, config_path)

    config = load_config_file(config_path)

    assert config == expected_config


def test_load_config_with_nested_base(tmp_path: Path) -> None:
    grand_base_config = {"model": {"name": "grand", "epochs": 10, "grand_only": "grand"}}
    base_config = {
        "_base_": "grand_base.yaml",
        "model": {"name": "base", "base_only": "base"},
    }
    file_config = {"_base_": "base.yaml", "model": {"epochs": 100}}
    expected_config = {
        "model": {
            "name": "base",
            "epochs": 100,
            "grand_only": "grand",
            "base_only": "base",
        },
    }

    config_path = tmp_path / "config.yaml"
    oc.save(grand_base_config, tmp_path / "grand_base.yaml")
    oc.save(base_config, tmp_path / "base.yaml")
    oc.save(file_config, config_path)

    config = load_config_file(config_path)

    assert config == expected_config


def test_load_config_with_multiple_nested_bases(tmp_path: Path) -> None:
    grand_base1_config = {"model": {"value": "grand_base1", "grand_base1_only": "grand_base1"}}
    base1_config = {
        "_base_": "grand_base1.yaml",
        "model": {"value": "base1", "base1_only": "base1"},
    }
    grand_base2_config = {"model": {"value": "grand_base2", "grand_base2_only": "grand_base2"}}
    base2_config = {
        "_base_": "grand_base2.yaml",
        "model": {"value": "base2", "base2_only": "base2"},
    }
    file_config = {
        "_base_": ["base1.yaml", "base2.yaml"],
        "model": {"config_only": "config"},
    }
    expected_config = {
        "model": {
            "value": "base1",
            "grand_base1_only": "grand_base1",
            "base1_only": "base1",
            "grand_base2_only": "grand_base2",
            "base2_only": "base2",
            "config_only": "config",
        },
    }

    config_path = tmp_path / "config.yaml"
    oc.save(grand_base1_config, tmp_path / "grand_base1.yaml")
    oc.save(base1_config, tmp_path / "base1.yaml")
    oc.save(grand_base2_config, tmp_path / "grand_base2.yaml")
    oc.save(base2_config, tmp_path / "base2.yaml")
    oc.save(file_config, config_path)

    config = load_config_file(config_path)

    assert config == expected_config


def test_load_config_resolves_relative_base_path(tmp_path: Path) -> None:
    base_config = {"model": {"value": "base"}}
    file_config = {"_base_": "bases/base.yaml", "model": {"name": "config"}}
    expected_config = {"model": {"value": "base", "name": "config"}}

    config_dir = tmp_path / "configs"
    base_dir = config_dir / "bases"
    base_dir.mkdir(parents=True)
    config_path = config_dir / "config.yaml"
    oc.save(base_config, base_dir / "base.yaml")
    oc.save(file_config, config_path)

    config = load_config_file(config_path)

    assert config == expected_config


def test_load_config_with_overrides(tmp_path: Path) -> None:
    base_config = {"model": {"name": "resnet", "optimizer": {"name": "sgd", "lr": 0.1}}}
    file_config = {"_base_": "base.yaml", "model": {"optimizer": {"name": "adam"}}}
    overrides = {"model": {"optimizer": {"lr": 0.01}}}
    expected_config = {
        "model": {
            "name": "resnet",
            "optimizer": {
                "name": "adam",
                "lr": 0.01,
            },
        }
    }

    config_path = tmp_path / "config.yaml"
    oc.save(base_config, tmp_path / "base.yaml")
    oc.save(file_config, config_path)

    config = load_config_file(config_path, overrides=overrides)

    assert config == expected_config


def test_load_config_with_base_interpolation(tmp_path: Path) -> None:
    base1_config = {"nested_base": "grand_base.yaml", "value": "base1"}
    base2_config = {"_base_": "${nested_base}", "value": "base2"}
    grand_base_config = {"grand_base_only": "grand_base"}
    file_config = {"_base_": ["base1.yaml", "bases/base2.yaml"]}
    expected_config = {"nested_base": "grand_base.yaml", "value": "base1", "grand_base_only": "grand_base"}

    base_dir = tmp_path / "bases"
    base_dir.mkdir()
    config_path = tmp_path / "config.yaml"
    oc.save(base1_config, tmp_path / "base1.yaml")
    oc.save(base2_config, base_dir / "base2.yaml")
    oc.save(grand_base_config, base_dir / "grand_base.yaml")
    oc.save(file_config, config_path)

    config = load_config_file(config_path)

    assert config == expected_config


def test_load_config_file_defaults(tmp_path: Path) -> None:
    base_config = {"_base_": "${nested_base}", "value": "base", "base_only": "base", "base_or_default": "base"}
    grand_base_config = {"grand_base_only": "grand_base"}
    file_config = {"value": "file", "file_or_default": "file", "file_only": "file"}
    defaults = {
        "_base_": "base.yaml",
        "nested_base": "grand_base.yaml",
        "value": "default",
        "file_or_default": "default",
        "base_or_default": "default",
        "default_only": "default",
    }
    overrides = {"value": "override", "override_only": "override"}
    expected_config = {
        "nested_base": "grand_base.yaml",
        "value": "override",
        "file_or_default": "file",
        "file_only": "file",
        "base_or_default": "default",
        "default_only": "default",
        "override_only": "override",
        "base_only": "base",
        "grand_base_only": "grand_base",
    }

    config_path = tmp_path / "config.yaml"
    oc.save(base_config, tmp_path / "base.yaml")
    oc.save(grand_base_config, tmp_path / "grand_base.yaml")
    oc.save(file_config, config_path)

    config = load_config_file(config_path, defaults=defaults, overrides=overrides)

    assert config == expected_config


@pytest.mark.parametrize("overrides", [None, ["override"]])
def test_load_config_file_list_root(tmp_path: Path, overrides: Any) -> None:
    config_path = tmp_path / "config.yaml"
    config_path.write_text("- file\n")

    with pytest.raises(TypeError, match="Configuration must be a mapping"):
        load_config_file(config_path, overrides=overrides)


def test_load_config_file_list_base(tmp_path: Path) -> None:
    base_text = "- base\n"
    config_text = "_base_: base.yaml\n"

    config_path = tmp_path / "config.yaml"
    (tmp_path / "base.yaml").write_text(base_text)
    config_path.write_text(config_text)

    with pytest.raises(TypeError, match=r"Configuration must be a mapping: .*base\.yaml"):
        load_config_file(config_path)


def test_load_config_file_nested_list(tmp_path: Path) -> None:
    config_text = "values: [1, 2, 3]\n"
    expected_config = {"values": [1, 2, 3]}

    config_path = tmp_path / "config.yaml"
    config_path.write_text(config_text)

    config = load_config_file(config_path)

    assert config == expected_config
