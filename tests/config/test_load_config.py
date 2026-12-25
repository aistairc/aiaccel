# Copyright (C) 2025 National Institute of Advanced Industrial Science and Technology (AIST)
# SPDX-License-Identifier: MIT

from pathlib import Path

from omegaconf import OmegaConf as oc  # noqa: N813

from aiaccel.config.config import load_config


def test_load_config_with_base(tmp_path: Path) -> None:
    base_config = """
model:
  name: base
  epochs: 10
""".lstrip()

    override_config = """
_base_: base.yaml

model:
  epochs: 100
""".lstrip()

    merged_config = """
model:
  name: base
  epochs: 100
""".lstrip()

    base_path = tmp_path / "base.yaml"
    base_path.write_text(base_config)
    config_path = tmp_path / "config.yaml"
    config_path.write_text(override_config)

    config = load_config(config_path)

    assert config == oc.create(merged_config)


def test_load_config_with_multiple_bases(tmp_path: Path) -> None:
    base1_config = """
model:
  name: resnet
  epochs: 50
  optimizer:
    name: adam
    lr: 0.001

base1_only: value1
""".lstrip()

    base2_config = """
model:
  epochs: 100
  optimizer:
    lr: 0.01

base2_only: value2
""".lstrip()

    override_config = """
_base_:
  - base1.yaml
  - base2.yaml

model:
  optimizer:
    name: sgd
""".lstrip()

    merged_config = """
model:
  name: resnet
  epochs: 50
  optimizer:
    name: sgd
    lr: 0.001
base1_only: value1
base2_only: value2
""".lstrip()

    base1_path = tmp_path / "base1.yaml"
    base1_path.write_text(base1_config)
    base2_path = tmp_path / "base2.yaml"
    base2_path.write_text(base2_config)
    config_path = tmp_path / "config.yaml"
    config_path.write_text(override_config)

    config = load_config(config_path)

    assert config == oc.create(merged_config)


def test_load_config_with_nested_base(tmp_path: Path) -> None:
    grand_base_config = """
model:
  name: grand
  epochs: 10
  grand_only: grand
""".lstrip()

    base_config = """
_base_: grand_base.yaml

model:
  name: base
  base_only: base
""".lstrip()

    override_config = """
_base_: base.yaml

model:
  epochs: 100
""".lstrip()

    merged_config = """
model:
  name: base
  epochs: 100
  grand_only: grand
  base_only: base
""".lstrip()

    grand_base_path = tmp_path / "grand_base.yaml"
    grand_base_path.write_text(grand_base_config)
    base_path = tmp_path / "base.yaml"
    base_path.write_text(base_config)
    config_path = tmp_path / "config.yaml"
    config_path.write_text(override_config)

    config = load_config(config_path)

    assert config == oc.create(merged_config)


def test_load_config_with_multiple_nested_bases(tmp_path: Path) -> None:
    grand_base1_config = """
model:
  value: grand_base1
  grand_base1_only: grand_base1
""".lstrip()

    base1_config = """
_base_: grand_base1.yaml

model:
  value: base1
  base1_only: base1
""".lstrip()

    grand_base2_config = """
model:
  value: grand_base2
  grand_base2_only: grand_base2
""".lstrip()

    base2_config = """
_base_: grand_base2.yaml

model:
  value: base2
  base2_only: base2
""".lstrip()

    override_config = """
_base_:
  - base1.yaml
  - base2.yaml

model:
  config_only: config
""".lstrip()

    merged_config = """
model:
  value: base1
  grand_base1_only: grand_base1
  base1_only: base1
  grand_base2_only: grand_base2
  base2_only: base2
  config_only: config
""".lstrip()

    grand_base1_path = tmp_path / "grand_base1.yaml"
    grand_base1_path.write_text(grand_base1_config)
    base1_path = tmp_path / "base1.yaml"
    base1_path.write_text(base1_config)
    grand_base2_path = tmp_path / "grand_base2.yaml"
    grand_base2_path.write_text(grand_base2_config)
    base2_path = tmp_path / "base2.yaml"
    base2_path.write_text(base2_config)
    config_path = tmp_path / "config.yaml"
    config_path.write_text(override_config)

    config = load_config(config_path)

    assert config == oc.create(merged_config)


def test_load_config_resolves_relative_base_path(tmp_path: Path) -> None:
    base_config = """
model:
  value: base
""".lstrip()

    override_config = """
_base_: bases/base.yaml

model:
  name: config
""".lstrip()

    merged_config = """
model:
  value: base
  name: config
""".lstrip()

    config_dir = tmp_path / "configs"
    base_dir = config_dir / "bases"
    base_dir.mkdir(parents=True)

    base_path = base_dir / "base.yaml"
    base_path.write_text(base_config)
    config_path = config_dir / "config.yaml"
    config_path.write_text(override_config)

    config = load_config(config_path)

    assert config == oc.create(merged_config)


def test_load_config_with_parent_config(tmp_path: Path) -> None:
    base_config = """
model:
  name: resnet
  optimizer:
    name: sgd
    lr: 0.1
""".lstrip()

    override_config = """
_base_: base.yaml

model:
  optimizer:
    name: adam
""".lstrip()

    merged_config = """
model:
  name: resnet
  optimizer:
    name: adam
    lr: 0.01
""".lstrip()

    parent_config = {"model": {"optimizer": {"lr": 0.01}}}

    base_path = tmp_path / "base.yaml"
    base_path.write_text(base_config)
    config_path = tmp_path / "config.yaml"
    config_path.write_text(override_config)

    config = load_config(config_path, parent_config=parent_config)

    assert config == oc.create(merged_config)
