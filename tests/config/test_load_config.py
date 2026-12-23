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


def test_load_config_list_root(tmp_path: Path) -> None:
    config_path = tmp_path / "config.yaml"
    config_path.write_text("- file\n")

    with pytest.raises(TypeError, match="Cannot merge"):
        load_config(config_path, overrides=["override"])


def test_load_config_merge_precedence(tmp_path: Path) -> None:
    """CLI overrides > overrides > user config > base config."""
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
        cli_overrides={"value": "overwrite", "overwrite_only": "overwrite"},
        overrides={"value": "parent", "parent_only": "parent"},
    )

    expected_config = {
        "value": "overwrite",
        "base_only": "base",
        "config_only": "config",
        "parent_only": "parent",
        "overwrite_only": "overwrite",
        "config_path": str(config_path),
        "working_directory": str(tmp_path),
    }

    assert config == expected_config


@pytest.mark.parametrize("use_cli_overrides", [False, True])
def test_load_config_path_overrides(tmp_path: Path, use_cli_overrides: bool) -> None:
    config_path = tmp_path / "config.yaml"
    config_path.write_text("config_path: from_file\nworking_directory: from_file\n")

    overrides = {"config_path": "from_overrides", "working_directory": "from_overrides"}
    cli_overrides = {"config_path": "from_cli", "working_directory": "from_cli"} if use_cli_overrides else None
    config = load_config(config_path, overrides=overrides, cli_overrides=cli_overrides)

    expected = "from_cli" if use_cli_overrides else "from_overrides"
    assert config.config_path == expected
    assert config.working_directory == expected


@pytest.mark.parametrize("define_config_path", [False, True])
@pytest.mark.parametrize("define_working_directory", [False, True])
def test_load_config_path_defaults(tmp_path: Path, define_config_path: bool, define_working_directory: bool) -> None:
    (tmp_path / "base.yaml").write_text("config_path: from_base\nworking_directory: from_base\n")
    config_path = tmp_path / "config.yaml"
    config_text = "_base_: base.yaml\n"
    if define_config_path:
        config_text += "config_path: from_file\n"
    if define_working_directory:
        config_text += "working_directory: from_file\n"
    config_path.write_text(config_text)

    config = load_config(config_path)

    assert config.config_path == ("from_file" if define_config_path else str(config_path))
    assert config.working_directory == ("from_file" if define_working_directory else str(tmp_path.resolve()))


def test_load_config_missing_paths(tmp_path: Path) -> None:
    config_path = tmp_path / "config.yaml"
    config_path.write_text("config_path: ???\nworking_directory: ???\n")

    config = load_config(config_path)

    assert config.config_path == str(config_path)
    assert config.working_directory == str(tmp_path.resolve())


@pytest.mark.parametrize("define_paths", [False, True])
def test_load_config_base_with_paths(tmp_path: Path, define_paths: bool) -> None:
    config_path = tmp_path / "config.yaml"
    working_directory = tmp_path / "custom" if define_paths else tmp_path.resolve()
    source_config = tmp_path / "custom.yaml" if define_paths else config_path
    base_dir = working_directory / "bases"
    base_dir.mkdir(parents=True)
    (base_dir / "base.yaml").write_text("_base_: ${config_path}.base.yaml\ndata_directory: ${working_directory}/data\n")
    Path(f"{source_config}.base.yaml").write_text("value: base\n")
    config_text = (
        "_base_: ${working_directory}/bases/base.yaml\n"
        "output_directory: ${working_directory}/outputs\n"
        "source_config: ${config_path}\n"
    )
    if define_paths:
        config_text += f"config_path: {source_config}\nworking_directory: {working_directory}\n"
    config_path.write_text(config_text)

    config = load_config(config_path)

    assert config.value == "base"
    assert config.data_directory == str(working_directory / "data")
    assert config.output_directory == str(working_directory / "outputs")
    assert config.source_config == str(source_config)
    assert "_base_" not in config


def test_load_config_base_with_path_overrides(tmp_path: Path) -> None:
    override_dir = tmp_path / "override"
    override_dir.mkdir()
    (override_dir / "base.yaml").write_text("_base_: ${config_path}.base.yaml\n")
    (override_dir / "config.yaml.base.yaml").write_text("value: override\n")
    config_path = tmp_path / "config.yaml"
    config_path.write_text(
        "_base_: ${working_directory}/base.yaml\n"
        "output_directory: ${working_directory}/outputs\n"
        "source_config: ${config_path}\n"
    )

    cli_dir = tmp_path / "cli"
    config = load_config(
        config_path,
        overrides={"config_path": str(override_dir / "config.yaml"), "working_directory": str(override_dir)},
        cli_overrides={"config_path": str(cli_dir / "config.yaml"), "working_directory": str(cli_dir)},
    )

    assert config.value == "override"
    assert config.working_directory == str(cli_dir)
    assert config.output_directory == str(cli_dir / "outputs")
    assert config.source_config == str(cli_dir / "config.yaml")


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
        overrides={"working_directory": tmp_path},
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


def test_base_with_working_directory(tmp_path: Path) -> None:
    (tmp_path / "base.yaml").write_text("value: base\n")
    config_path = tmp_path / "config.yaml"
    config_path.write_text("_base_: ${working_directory}/base.yaml\n")

    config = load_config(config_path)

    assert config.value == "base"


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


def test_prepare_config_legacy_path_priority(tmp_path: Path) -> None:
    config_path = tmp_path / "config.yaml"
    config_path.write_text("config_path: from_file\nworking_directory: from_file\n")

    with pytest.warns(DeprecationWarning, match=r"prepare_config\(\) is deprecated"):
        config = prepare_config(config_path)

    assert config.config_path == str(config_path)
    assert config.working_directory == str(tmp_path.resolve())
