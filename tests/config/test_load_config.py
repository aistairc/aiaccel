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

    file_config = {"foo": "bar"}
    expected_values = {"foo": "bar", "config_path": str(config_path), "working_directory": str(tmp_path)}

    oc.save(file_config, config_path)

    config = load_config(config_path)

    assert isinstance(config, DictConfig)
    assert config.foo == expected_values["foo"]
    assert config.config_path == expected_values["config_path"]
    assert config.working_directory == expected_values["working_directory"]


def test_load_config_list_root(tmp_path: Path) -> None:
    config_path = tmp_path / "config.yaml"
    config_path.write_text("- file\n")

    with pytest.raises(TypeError, match="Configuration must be a mapping"):
        load_config(config_path)


def test_load_config_merge_precedence(tmp_path: Path) -> None:
    """CLI overrides > overrides > user config > base config."""
    config_path = tmp_path / "config.yaml"

    base_config = {"value": "base", "base_only": "base"}
    file_config = {"_base_": "base.yaml", "value": "config", "config_only": "config"}
    overrides = {"value": "parent", "parent_only": "parent"}
    cli_overrides = {"value": "overwrite", "overwrite_only": "overwrite"}
    expected_config = {
        "value": "overwrite",
        "base_only": "base",
        "config_only": "config",
        "parent_only": "parent",
        "overwrite_only": "overwrite",
        "config_path": str(config_path),
        "working_directory": str(tmp_path),
    }

    oc.save(base_config, tmp_path / "base.yaml")
    oc.save(file_config, config_path)

    config = load_config(config_path, cli_overrides=cli_overrides, overrides=overrides)

    assert config == expected_config


@pytest.mark.parametrize("use_cli_overrides", [False, True])
def test_load_config_path_overrides(tmp_path: Path, use_cli_overrides: bool) -> None:
    file_config = {"config_path": "from_file", "working_directory": "from_file"}
    overrides = {"config_path": "from_overrides", "working_directory": "from_overrides"}
    cli_overrides = {"config_path": "from_cli", "working_directory": "from_cli"} if use_cli_overrides else None
    expected = "from_cli" if use_cli_overrides else "from_overrides"
    expected_paths = {"config_path": expected, "working_directory": expected}

    config_path = tmp_path / "config.yaml"
    oc.save(file_config, config_path)

    config = load_config(config_path, overrides=overrides, cli_overrides=cli_overrides)

    assert config.config_path == expected_paths["config_path"]
    assert config.working_directory == expected_paths["working_directory"]


@pytest.mark.parametrize("define_config_path", [False, True])
@pytest.mark.parametrize("define_working_directory", [False, True])
def test_load_config_path_defaults(tmp_path: Path, define_config_path: bool, define_working_directory: bool) -> None:
    config_path = tmp_path / "config.yaml"

    base_config = {"config_path": "from_base", "working_directory": "from_base"}
    file_config = {"_base_": "base.yaml"}
    if define_config_path:
        file_config["config_path"] = "from_file"
    if define_working_directory:
        file_config["working_directory"] = "from_file"
    expected_paths = {
        "config_path": "from_file" if define_config_path else str(config_path),
        "working_directory": "from_file" if define_working_directory else str(tmp_path.resolve()),
    }

    oc.save(base_config, tmp_path / "base.yaml")
    oc.save(file_config, config_path)

    config = load_config(config_path)

    assert config.config_path == expected_paths["config_path"]
    assert config.working_directory == expected_paths["working_directory"]


def test_load_config_missing_paths(tmp_path: Path) -> None:
    config_path = tmp_path / "config.yaml"

    file_config = {"config_path": "???", "working_directory": "???"}
    expected_paths = {"config_path": str(config_path), "working_directory": str(tmp_path.resolve())}

    oc.save(file_config, config_path)

    config = load_config(config_path)

    assert config.config_path == expected_paths["config_path"]
    assert config.working_directory == expected_paths["working_directory"]


@pytest.mark.parametrize("define_paths", [False, True])
def test_load_config_base_with_paths(tmp_path: Path, define_paths: bool) -> None:
    config_path = tmp_path / "config.yaml"
    working_directory = tmp_path / "custom" if define_paths else tmp_path.resolve()
    source_config = tmp_path / "custom.yaml" if define_paths else config_path

    grand_base_config = {"value": "base"}
    base_config = {"_base_": "${config_path}.base.yaml", "data_directory": "${working_directory}/data"}
    file_config = {
        "_base_": "${working_directory}/bases/base.yaml",
        "output_directory": "${working_directory}/outputs",
        "source_config": "${config_path}",
    }
    if define_paths:
        file_config["config_path"] = str(source_config)
        file_config["working_directory"] = str(working_directory)
    expected_values = {
        "value": "base",
        "data_directory": str(working_directory / "data"),
        "output_directory": str(working_directory / "outputs"),
        "source_config": str(source_config),
    }

    base_dir = working_directory / "bases"
    base_dir.mkdir(parents=True)
    oc.save(base_config, base_dir / "base.yaml")
    oc.save(grand_base_config, Path(f"{source_config}.base.yaml"))
    oc.save(file_config, config_path)

    config = load_config(config_path)

    assert config.value == expected_values["value"]
    assert config.data_directory == expected_values["data_directory"]
    assert config.output_directory == expected_values["output_directory"]
    assert config.source_config == expected_values["source_config"]
    assert "_base_" not in config


def test_load_config_base_with_path_overrides(tmp_path: Path) -> None:
    override_dir = tmp_path / "override"
    cli_dir = tmp_path / "cli"

    grand_base_config = {"value": "override"}
    base_config = {"_base_": "${config_path}.base.yaml"}
    file_config = {
        "_base_": "${working_directory}/base.yaml",
        "output_directory": "${working_directory}/outputs",
        "source_config": "${config_path}",
    }
    overrides = {"config_path": str(override_dir / "config.yaml"), "working_directory": str(override_dir)}
    cli_overrides = {"config_path": str(cli_dir / "config.yaml"), "working_directory": str(cli_dir)}
    expected_values = {
        "value": "override",
        "working_directory": str(cli_dir),
        "output_directory": str(cli_dir / "outputs"),
        "source_config": str(cli_dir / "config.yaml"),
    }

    config_path = tmp_path / "config.yaml"
    override_dir.mkdir()
    oc.save(base_config, override_dir / "base.yaml")
    oc.save(grand_base_config, override_dir / "config.yaml.base.yaml")
    oc.save(file_config, config_path)

    config = load_config(config_path, overrides=overrides, cli_overrides=cli_overrides)

    assert config.value == expected_values["value"]
    assert config.working_directory == expected_values["working_directory"]
    assert config.output_directory == expected_values["output_directory"]
    assert config.source_config == expected_values["source_config"]


def test_load_config_print_option(tmp_path: Path, capfd: pytest.CaptureFixture[str]) -> None:
    file_config = {
        "base": {"base_only": "base"},
        "child": {"_inherit_": "${base}", "child_only": "child"},
    }
    expected_child = {"base_only": "base", "child_only": "child"}

    config_path = tmp_path / "config.yaml"
    oc.save(file_config, config_path)

    config = load_config(
        config_path,
        print_config_enabled=True,
        print_config_kwargs={"line_length": 40},
    )

    stdout, _ = capfd.readouterr()

    assert "=" * 40 in stdout
    assert "_inherit_" in stdout
    assert config.child == expected_child


def test_load_config_save_option(tmp_path: Path) -> None:
    file_config = {
        "base": {"base_only": "base"},
        "child": {"_inherit_": "${base}", "child_only": "child"},
    }
    overrides = {"working_directory": tmp_path}
    expected_child = {"base_only": "base", "child_only": "child"}

    config_path = tmp_path / "config.yaml"
    oc.save(file_config, config_path)

    save_dir = tmp_path / "saved"
    config = load_config(
        config_path,
        overrides=overrides,
        save_config_enabled=True,
        save_directory=save_dir,
        save_filename="custom.yaml",
    )

    save_path = save_dir / "custom.yaml"

    assert save_path.exists()

    reloaded_config = oc.load(save_path)

    assert config.child == expected_child
    assert reloaded_config.child == expected_child


def test_load_config_eval_resolver(tmp_path: Path) -> None:
    config_text = 'value: ${eval:"(21 + 9) / (4 + (8 % 3) ** 4)"}\n'
    expected_value = 1.5

    config_path = tmp_path / "config.yaml"
    config_path.write_text(config_text)

    config = load_config(config_path)

    assert config.value == expected_value


def test_load_config_resolve_pkg_path(tmp_path: Path) -> None:
    file_config = {"_base_": "${resolve_pkg_path:aiaccel.hpo.apps.config}/default.yaml"}

    config_path = tmp_path / "config.yaml"
    oc.save(file_config, config_path)

    config = load_config(config_path)

    assert isinstance(config, DictConfig)


def test_load_config_with_base_and_inherit(tmp_path: Path) -> None:
    base_config = {"base": {"base_only": "base"}}
    file_config = {
        "_base_": "base.yaml",
        "child": {"_inherit_": "${base}", "child_only": "child"},
    }
    expected_values = {
        "base": {"base_only": "base"},
        "child": {"base_only": "base", "child_only": "child"},
    }

    config_path = tmp_path / "config.yaml"
    oc.save(base_config, tmp_path / "base.yaml")
    oc.save(file_config, config_path)

    config = load_config(config_path)

    assert config.base == expected_values["base"]
    assert config.child == expected_values["child"]


def test_base_with_working_directory(tmp_path: Path) -> None:
    base_config = {"value": "base"}
    file_config = {"_base_": "${working_directory}/base.yaml"}
    expected_value = "base"

    config_path = tmp_path / "config.yaml"
    oc.save(base_config, tmp_path / "base.yaml")
    oc.save(file_config, config_path)

    config = load_config(config_path)

    assert config.value == expected_value


def test_prepare_config_legacy_compatibility(tmp_path: Path) -> None:
    file_config = {"value": "file", "working_directory": "from_file"}
    overwrite_config = {"value": "legacy override"}
    parent_config = {"parent_only": "parent", "working_directory": "from_parent"}
    expected_values = {"value": "legacy override", "parent_only": "parent", "working_directory": "from_parent"}

    config_path = tmp_path / "config.yaml"
    oc.save(file_config, config_path)

    with pytest.warns(DeprecationWarning, match=r"prepare_config\(\) is deprecated"):
        config = prepare_config(
            config_path,
            overwrite_config=overwrite_config,
            load_config_kwargs={"parent_config": parent_config},
        )

    assert config.value == expected_values["value"]
    assert config.parent_only == expected_values["parent_only"]
    assert config.working_directory == expected_values["working_directory"]


def test_prepare_config_legacy_path_priority(tmp_path: Path) -> None:
    config_path = tmp_path / "config.yaml"
    file_config = {"config_path": "from_file", "working_directory": "from_file"}
    expected_paths = {"config_path": str(config_path), "working_directory": str(tmp_path.resolve())}

    oc.save(file_config, config_path)

    with pytest.warns(DeprecationWarning, match=r"prepare_config\(\) is deprecated"):
        config = prepare_config(config_path)

    assert config.config_path == expected_paths["config_path"]
    assert config.working_directory == expected_paths["working_directory"]
