# Copyright (C) 2025 National Institute of Advanced Industrial Science and Technology (AIST)
# SPDX-License-Identifier: MIT

from pathlib import Path

from omegaconf import DictConfig
from omegaconf import OmegaConf as oc  # noqa: N813

import pytest

from aiaccel.config.config import (
    load_config,
    prepare_config,
)


def test_load_config(tmp_path: Path) -> None:
    config_path = tmp_path / "config.yaml"
    config_path.write_text("foo: bar\n")

    config = load_config(config_path)

    assert isinstance(config, DictConfig)
    assert config.foo == "bar"
    assert config.config_path == str(config_path)
    assert config.working_directory == str(tmp_path)


def test_load_config_merge_precedence(tmp_path: Path) -> None:
    """CLI > parent > user config > base config > defaults."""
    base_path = tmp_path / "base.yaml"
    base_path.write_text(
        """
value: base
base_only: base
""".lstrip()
    )

    config_path = tmp_path / "config.yaml"
    config_path.write_text(
        """
_base_: base.yaml

value: config
config_only: config
""".lstrip()
    )

    config = load_config(
        config_path,
        defaults={"value": "default", "default_only": "default"},
        cli_overrides={"value": "overwrite", "overwrite_only": "overwrite"},
        parent_overrides={"value": "parent", "parent_only": "parent"},
    )

    expected_config = {
        "value": "overwrite",
        "base_only": "base",
        "config_only": "config",
        "parent_only": "parent",
        "overwrite_only": "overwrite",
        "default_only": "default",
        "config_path": str(config_path),
        "working_directory": str(tmp_path),
    }

    assert config == expected_config


def test_load_config_layer_priority_for_working_directory(tmp_path: Path) -> None:
    config_path = tmp_path / "config.yaml"
    config_path.write_text("working_directory: file\n")

    config = load_config(
        config_path,
        defaults={"working_directory": "defaults"},
        parent_overrides={"working_directory": "parent"},
        cli_overrides={"working_directory": "cli"},
    )

    assert config.working_directory == "cli"


def test_load_config_file_overrides_generated_defaults(tmp_path: Path) -> None:
    config_path = tmp_path / "config.yaml"
    config_path.write_text("config_path: from_file\nworking_directory: from_file\n")

    config = load_config(config_path)

    assert config.config_path == "from_file"
    assert config.working_directory == "from_file"


def test_load_config_print_option(tmp_path: Path, capfd: pytest.CaptureFixture[str]) -> None:
    config_path = tmp_path / "config.yaml"
    config_path.write_text(
        """
base:
  base_only: base

child:
  _inherit_: ${base}
  child_only: child
""".lstrip()
    )

    config = load_config(
        config_path,
        print_config_enabled=True,
        print_config_kwargs={"line_length": 40},
    )

    stdout, _ = capfd.readouterr()
    expected_child = {"base_only": "base", "child_only": "child"}

    assert "=" * 40 in stdout
    assert "_inherit_" in stdout
    assert config.child == expected_child


def test_load_config_save_option(tmp_path: Path) -> None:
    config_path = tmp_path / "config.yaml"
    config_path.write_text(
        """
base:
  base_only: base

child:
  _inherit_: ${base}
  child_only: child
""".lstrip()
    )

    save_dir = tmp_path / "saved"
    config = load_config(
        config_path,
        parent_overrides={"working_directory": tmp_path},
        save_config_enabled=True,
        save_directory=save_dir,
        save_filename="custom.yaml",
    )

    save_path = save_dir / "custom.yaml"

    assert save_path.exists()

    reloaded_config = oc.load(save_path)
    expected_child = {"base_only": "base", "child_only": "child"}

    assert config.child == expected_child
    assert reloaded_config.child == expected_child


def test_load_config_eval_resolver(tmp_path: Path) -> None:
    config_path = tmp_path / "config.yaml"
    config_path.write_text(
        """
value: ${eval:"(21 + 9) / (4 + (8 % 3) ** 4)"}
""".lstrip()
    )

    config = load_config(config_path)

    assert config.value == 1.5


def test_load_config_resolve_pkg_path(tmp_path: Path) -> None:
    config_path = tmp_path / "config.yaml"
    config_path.write_text("_base_: ${resolve_pkg_path:aiaccel.hpo.apps.config}/default.yaml\n")

    config = load_config(config_path)

    assert isinstance(config, DictConfig)


def test_load_config_with_base_and_inherit(tmp_path: Path) -> None:
    base_path = tmp_path / "base.yaml"
    base_path.write_text(
        """
base:
  base_only: base
""".lstrip()
    )

    config_path = tmp_path / "config.yaml"
    config_path.write_text(
        """
_base_: base.yaml

child:
  _inherit_: ${base}
  child_only: child
""".lstrip()
    )

    config = load_config(config_path)

    assert config.base == {"base_only": "base"}
    assert config.child == {"base_only": "base", "child_only": "child"}


def test_prepare_config_legacy_compatibility(tmp_path: Path) -> None:
    config_path = tmp_path / "config.yaml"
    config_path.write_text("value: file\nworking_directory: from_file\n")

    with pytest.warns(DeprecationWarning, match=r"prepare_config\(\) is deprecated"):
        config = prepare_config(
            config_path,
            overwrite_config={"value": "legacy override"},
            load_config_kwargs={"parent_config": {"parent_only": "parent", "working_directory": "from_parent"}},
        )

    assert config.value == "legacy override"
    assert config.parent_only == "parent"
    assert config.working_directory == "from_parent"


def test_load_config_save_list_config_requires_save_directory(tmp_path: Path) -> None:
    config_path = tmp_path / "config.yaml"
    config_path.write_text("- name: first\n")

    with pytest.raises(ValueError, match="save_directory must be specified"):
        load_config(config_path, save_config_enabled=True)


def test_load_config_saves_list_config_to_save_directory(tmp_path: Path) -> None:
    config_path = tmp_path / "config.yaml"
    config_path.write_text("- name: first\n")

    save_directory = tmp_path / "saved"
    load_config(
        config_path,
        save_config_enabled=True,
        save_directory=save_directory,
    )

    saved_config = oc.load(save_directory / "merged_config.yaml")
    assert oc.to_container(saved_config) == [{"name": "first"}]
