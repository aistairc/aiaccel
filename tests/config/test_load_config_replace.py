# Copyright (C) 2025 National Institute of Advanced Industrial Science and Technology (AIST)
# SPDX-License-Identifier: MIT

from pathlib import Path

from omegaconf import OmegaConf as oc  # noqa: N813

from aiaccel.config.config import load_config


def test_replace_with_multiple_bases(tmp_path: Path) -> None:
    base1_config = """
x:
  base1_only: 1
""".lstrip()

    base2_config = """
x:
  base2_only: 2
""".lstrip()

    override_config = """
_base_:
  - base1.yaml
  - base2.yaml

x:
  _replace_: true
  override_only: 3
""".lstrip()

    merged_config = """
x:
  override_only: 3
""".lstrip()

    base1_path = tmp_path / "base1.yaml"
    base1_path.write_text(base1_config)
    base2_path = tmp_path / "base2.yaml"
    base2_path.write_text(base2_config)
    config_path = tmp_path / "config.yaml"
    config_path.write_text(override_config)

    config = load_config(config_path)

    assert config == oc.create(merged_config)


def test_replace_nested(tmp_path: Path) -> None:
    """Nested _replace_ replaces only the specified mapping."""
    base_config = """
outer:
  keep: base
  inner:
    arg3: base
""".lstrip()

    override_config = """
_base_: base.yaml

outer:
  inner:
    _replace_: true
    arg1: override_1
    arg2: override_2
""".lstrip()

    merged_config = """
outer:
  keep: base
  inner:
    arg1: override_1
    arg2: override_2
""".lstrip()

    base_path = tmp_path / "base.yaml"
    base_path.write_text(base_config)
    config_path = tmp_path / "config.yaml"
    config_path.write_text(override_config)

    config = load_config(config_path)

    assert config == oc.create(merged_config)


def test_replace_second_base_with_first_base(tmp_path: Path) -> None:
    base1_config = """
x:
  _replace_: true
  base1_only: 1
""".lstrip()

    base2_config = """
x:
  base2_only: 2
""".lstrip()

    override_config = """
_base_:
  - base1.yaml
  - base2.yaml
""".lstrip()

    merged_config = """
x:
  base1_only: 1
""".lstrip()

    base1_path = tmp_path / "base1.yaml"
    base1_path.write_text(base1_config)
    base2_path = tmp_path / "base2.yaml"
    base2_path.write_text(base2_config)
    config_path = tmp_path / "config.yaml"
    config_path.write_text(override_config)

    config = load_config(config_path)

    assert config == oc.create(merged_config)


def test_replace_in_leaf_base_is_consumed(tmp_path: Path) -> None:
    base_config = """
x:
  _replace_: true
  base_only: 1
""".lstrip()

    override_config = """
_base_: base.yaml

x:
  override_only: 2
""".lstrip()

    merged_config = """
x:
  base_only: 1
  override_only: 2
""".lstrip()

    base_path = tmp_path / "base.yaml"
    base_path.write_text(base_config)
    config_path = tmp_path / "config.yaml"
    config_path.write_text(override_config)

    config = load_config(config_path)

    assert config == oc.create(merged_config)


def test_replace_with_recursive_base(tmp_path: Path) -> None:
    """_replace_ works when _base_ is recursively defined."""
    grand_base_config = """
hogehoge:
  arg3: grand_base
""".lstrip()

    base_config = """
_base_: grand_base.yaml

hogehoge:
  arg4: base
""".lstrip()

    override_config = """
_base_: base.yaml

hogehoge:
  _replace_: true
  arg1: override_1
  arg2: override_2
""".lstrip()

    merged_config = """
hogehoge:
  arg1: override_1
  arg2: override_2
""".lstrip()

    grand_base_path = tmp_path / "grand_base.yaml"
    grand_base_path.write_text(grand_base_config)
    base_path = tmp_path / "base.yaml"
    base_path.write_text(base_config)
    config_path = tmp_path / "config.yaml"
    config_path.write_text(override_config)

    config = load_config(config_path)

    assert config == oc.create(merged_config)


def test_replace_with_interpolation(tmp_path: Path) -> None:
    """DictConfig interpolation is not treated as a concrete child mapping."""
    base_config = """
source:
  arg3: base

alias:
  base_only: value
""".lstrip()

    override_config = """
_base_: base.yaml

source:
  _replace_: true
  arg1: override

alias: ${source}
""".lstrip()

    merged_config = """
source:
  arg1: override
alias: ${source}
""".lstrip()

    base_path = tmp_path / "base.yaml"
    base_path.write_text(base_config)
    config_path = tmp_path / "config.yaml"
    config_path.write_text(override_config)

    config = load_config(config_path)

    expected = oc.create(merged_config)

    # source itself should be replaced.
    assert config.source == expected.source

    # alias remains an interpolation internally.
    unresolved = oc.to_container(config, resolve=False)
    assert isinstance(unresolved, dict)
    expected_unresolved = oc.to_container(expected, resolve=False)
    assert isinstance(expected_unresolved, dict)
    assert unresolved["alias"] == expected_unresolved["alias"]

    # When resolved, alias refers to the replaced source.
    assert config.alias == expected.alias


def test_replace_at_root(tmp_path: Path) -> None:
    """Top-level _replace_ replaces the entire base configuration."""
    base_config = """
arg3: base

nested:
  value: base
""".lstrip()

    override_config = """
_base_: base.yaml
_replace_: true

arg1: override_1
arg2: override_2
""".lstrip()

    merged_config = """
arg1: override_1
arg2: override_2
""".lstrip()

    base_path = tmp_path / "base.yaml"
    base_path.write_text(base_config)
    config_path = tmp_path / "config.yaml"
    config_path.write_text(override_config)

    config = load_config(config_path)

    assert config == oc.create(merged_config)


def test_replace_in_intermediate_base(tmp_path: Path) -> None:
    grand_base_config = """
x:
  grand_base_only: 1
""".lstrip()

    base_config = """
_base_: grand_base.yaml

x:
  _replace_: true
  base_only: 2
""".lstrip()

    override_config = """
_base_: base.yaml

x:
  override_only: 3
""".lstrip()

    merged_config = """
x:
  base_only: 2
  override_only: 3
""".lstrip()

    grand_base_path = tmp_path / "grand_base.yaml"
    grand_base_path.write_text(grand_base_config)
    base_path = tmp_path / "base.yaml"
    base_path.write_text(base_config)
    config_path = tmp_path / "config.yaml"
    config_path.write_text(override_config)

    config = load_config(config_path)

    assert config == oc.create(merged_config)


def test_replace_in_lower_priority_base(tmp_path: Path) -> None:
    base1_config = """
x:
  base1_only: 1
""".lstrip()

    base2_config = """
x:
  _replace_: true
  base2_only: 2
""".lstrip()

    base3_config = """
x:
  base3_only: 3
""".lstrip()

    override_config = """
_base_:
  - base1.yaml
  - base2.yaml
  - base3.yaml
""".lstrip()

    merged_config = """
x:
  base1_only: 1
  base2_only: 2
""".lstrip()

    base1_path = tmp_path / "base1.yaml"
    base1_path.write_text(base1_config)
    base2_path = tmp_path / "base2.yaml"
    base2_path.write_text(base2_config)
    base3_path = tmp_path / "base3.yaml"
    base3_path.write_text(base3_config)
    config_path = tmp_path / "config.yaml"
    config_path.write_text(override_config)

    config = load_config(config_path)

    assert config == oc.create(merged_config)


def test_replace_false(tmp_path: Path) -> None:
    base_config = """
x:
  base_only: 1
""".lstrip()

    override_config = """
_base_: base.yaml

x:
  _replace_: false
  override_only: 2
""".lstrip()

    merged_config = """
x:
  base_only: 1
  override_only: 2
""".lstrip()

    base_path = tmp_path / "base.yaml"
    base_path.write_text(base_config)
    config_path = tmp_path / "config.yaml"
    config_path.write_text(override_config)

    config = load_config(config_path)

    assert config == oc.create(merged_config)


def test_replace_with_parent_config(tmp_path: Path) -> None:
    base_config = """
model:
  name: resnet
  optimizer:
    name: sgd
""".lstrip()

    override_config = """
_base_: base.yaml

model:
  optimizer:
    name: adam
""".lstrip()

    merged_config = """
model:
  name: custom
""".lstrip()

    parent_config = """
model:
    _replace_: true
    name: custom
""".lstrip()

    base_path = tmp_path / "base.yaml"
    base_path.write_text(base_config)
    config_path = tmp_path / "config.yaml"
    config_path.write_text(override_config)

    parent_config = oc.create(parent_config)

    config = load_config(config_path, parent_config=parent_config)

    assert config == oc.create(merged_config)


def test_replace_missing_in_base(tmp_path: Path) -> None:
    base_config = """
model: ${missing}
""".lstrip()

    override_config = """
_base_: base.yaml

model:
  _replace_: true
  name: custom
""".lstrip()

    merged_config = """
model:
  name: custom
""".lstrip()

    base_path = tmp_path / "base.yaml"
    base_path.write_text(base_config)
    config_path = tmp_path / "config.yaml"
    config_path.write_text(override_config)

    config = load_config(config_path)

    assert config == oc.create(merged_config)


def test_replace_nested_node_under_interpolation(tmp_path: Path) -> None:
    base_config = """
source:
  keep: base
  inner:
    old: 1
alias: ${source}
""".lstrip()

    override_config = """
_base_: base.yaml

alias:
  inner:
    _replace_: true
    new: 2
""".lstrip()

    merged_config = """
source:
  keep: base
  inner:
    old: 1
alias:
  keep: base
  inner:
    new: 2
""".lstrip()

    base_path = tmp_path / "base.yaml"
    base_path.write_text(base_config)
    config_path = tmp_path / "config.yaml"
    config_path.write_text(override_config)

    config = load_config(config_path)

    assert oc.to_container(config, resolve=False) == oc.to_container(oc.create(merged_config), resolve=False)
