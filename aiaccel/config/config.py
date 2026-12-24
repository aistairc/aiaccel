# Copyright (C) 2025 National Institute of Advanced Industrial Science and Technology (AIST)
# SPDX-License-Identifier: MIT

from typing import Any

from collections.abc import Callable
import copy
from functools import wraps
from importlib import resources
from pathlib import Path
import re
import warnings

from colorama import Fore
from omegaconf import DictConfig, ListConfig, Node
from omegaconf import OmegaConf as oc  # noqa:N813
from omegaconf._utils import OmegaConfDumper

from simpleeval import simple_eval
import yaml
from yaml.resolver import BaseResolver

_OMEGACONF_INITIALIZED = False


def setup_omegaconf(mode: str = "|") -> None:
    """
    Configure OmegaConf to dump multiline strings consistently and register custom resolvers.

    Args:
        mode (str, optional): YAML style for multiline strings; defaults to block style "|".
    """

    global _OMEGACONF_INITIALIZED
    if _OMEGACONF_INITIALIZED:
        return

    def str_representer(dumper: OmegaConfDumper, data: str) -> yaml.Node:
        style = mode if len(data.splitlines()) > 1 else None
        return dumper.represent_scalar(BaseResolver.DEFAULT_SCALAR_TAG, data, style=style)

    OmegaConfDumper.add_representer(str, str_representer)
    OmegaConfDumper.str_representer_added = True

    # TODO: Replace `register_resolver` after pypi omegaconf is updated
    with warnings.catch_warnings():
        warnings.filterwarnings(
            "ignore",
            message=r"register_new_resolver\(\) is deprecated and will be removed in a future release.",
            category=UserWarning,
        )
        oc.register_new_resolver("eval", simple_eval, replace=True)
        oc.register_new_resolver("resolve_pkg_path", resources.files, replace=True)

    _OMEGACONF_INITIALIZED = True


def prepare_config(
    config_filename: str | Path,
    working_directory: str | Path | None = None,
    overwrite_config: DictConfig | dict[Any, Any] | None = None,
    *,
    print_config: bool = False,
    save_config: bool = False,
    save_directory: str | Path | None = None,
    save_filename: str = "merged_config.yaml",
    load_config_kwargs: dict[str, Any] | None = None,
    print_config_kwargs: dict[str, Any] | None = None,
) -> DictConfig:
    """Compatibility wrapper for :func:`load_config`.

    ``prepare_config`` is deprecated. Use :func:`load_config` with explicit
    ``overrides`` and ``cli_overrides`` instead. ``load_config_kwargs`` is
    retained for compatibility and only accepts the legacy ``parent_config`` key.

    Args:
        config_filename (str | Path):
            Path to the configuration
        working_directory (str | Path | None, optional):
            Path recorded as ``working_directory`` in the loaded configuration.
            If None, the parent directory of config_filename is used.
            Defaults to None.
        overwrite_config (DictConfig | dict[Any, Any] | None, optional):
            Configuration that overwrites the loaded configuration before resolving.
            Defaults to None.
        print_config (bool, optional):
            Print the merged configuration immediately after loading.
            Defaults to False.
        save_config (bool, optional):
            Save the resolved configuration immediately after loading.
            Defaults to False.
        save_directory (str | Path | None, optional):
            Directory to store the saved configuration. If omitted, the configuration's
            ``working_directory`` is used.
        save_filename (str, optional):
            Filename used when ``save_config`` is True. Defaults to ``"merged_config.yaml"``.
        load_config_kwargs (dict[str, Any] | None, optional):
            Deprecated compatibility dictionary. Only the former ``parent_config`` key
            is accepted; use ``overrides`` with :func:`load_config` instead.
        print_config_kwargs (dict[str, Any] | None, optional):
            Keyword arguments forwarded to :func:`print_config` when ``print_config`` is True.
            Allows overriding ``line_length`` or ``print`` built-in parameters (e.g., ``file``).

    Returns:
        DictConfig:
            The fully resolved configuration. Use ``print_config=True`` or ``save_config=True`` to
            dump intermediate states.
    """
    warnings.warn(
        "prepare_config() is deprecated; use load_config() instead.",
        DeprecationWarning,
        stacklevel=2,
    )

    working_directory = (
        str(working_directory) if working_directory is not None else str(Path(config_filename).parent.resolve())
    )

    load_config_kwargs = copy.deepcopy(load_config_kwargs or {})
    parent_config = load_config_kwargs.pop("parent_config", oc.create({}))
    if not isinstance(parent_config, (DictConfig, ListConfig, Node)):
        parent_config = oc.create(parent_config)
    if not isinstance(parent_config, DictConfig):
        raise TypeError("parent_config must be a mapping.")
    if load_config_kwargs:
        unexpected_keys = ", ".join(sorted(load_config_kwargs))
        raise TypeError(f"Unexpected load_config_kwargs: {unexpected_keys}")

    legacy_overrides = merge_config(
        {
            "config_path": str(config_filename),
            "working_directory": working_directory,
        },
        parent_config,
    )

    return load_config(
        config_filename,
        overrides=legacy_overrides,
        cli_overrides=overwrite_config,
        print_config_enabled=print_config,
        save_config_enabled=save_config,
        save_directory=save_directory,
        save_filename=save_filename,
        print_config_kwargs=print_config_kwargs,
    )


def load_config(
    config_filename: str | Path,
    *,
    overrides: DictConfig | dict[Any, Any] | None = None,
    cli_overrides: DictConfig | dict[Any, Any] | None = None,
    print_config_enabled: bool = False,
    save_config_enabled: bool = False,
    save_directory: str | Path | None = None,
    save_filename: str = "merged_config.yaml",
    print_config_kwargs: dict[str, Any] | None = None,
) -> DictConfig:
    """Load, merge, and prepare a configuration for use.

    Merge priority, from highest to lowest, is ``cli_overrides``,
    ``overrides``, the initial configuration file, automatically generated
    ``config_path`` and ``working_directory`` values, and ``_base_`` files.

    The generated path values fill in unspecified paths in the initial file.
    They and ``overrides`` are applied before resolving ``_base_``.
    ``cli_overrides`` are merged after resolving ``_base_``, so they do not affect
    the selection of base files.

    The initial file and all base files must contain mapping configurations.
    The optional print occurs before ``_inherit_`` resolution. Saving occurs
    after resolution.
    """
    setup_omegaconf()
    defaults = {
        "config_path": str(config_filename),
        "working_directory": str(Path(config_filename).parent.resolve()),
    }

    config = load_config_file(config_filename, overrides=overrides, defaults=defaults)
    config = merge_config(config, cli_overrides)

    if print_config_enabled:
        print_config(config, **(print_config_kwargs or {}))

    resolved_config = resolve_inherit(config)
    assert isinstance(resolved_config, DictConfig)

    if save_config_enabled:
        save_config(resolved_config, save_directory=save_directory, save_filename=save_filename)

    return resolved_config


def load_config_file(
    config_filename: str | Path,
    overrides: DictConfig | dict[Any, Any] | None = None,
    *,
    defaults: DictConfig | dict[Any, Any] | None = None,
) -> DictConfig:
    """Load a YAML configuration and recursively resolve its ``_base_`` files.

    Defaults and overrides are applied before resolving ``_base_``. The loaded
    file takes precedence over defaults, and overrides take precedence over both.
    Earlier base files take precedence over later ones.

    Args:
        config_filename (str | Path): Path to the configuration
        overrides (DictConfig | dict[Any, Any] | None):
            Configuration merged into the loaded file before resolving ``_base_``.
        defaults (DictConfig | dict[Any, Any] | None):
            Default values for the initial configuration. These are not passed to
            recursive calls. Initial file values take precedence over defaults,
            which take precedence over values in base files.

    Returns:
        DictConfig: The configuration with ``_base_`` files merged.

    Raises:
        TypeError: If a loaded configuration is not a mapping.

    """
    if not isinstance(config_filename, Path):
        config_filename = Path(config_filename)

    if not config_filename.is_absolute():
        config_filename = Path.cwd() / config_filename

    config = oc.load(config_filename)
    if not isinstance(config, DictConfig):
        raise TypeError(f"Configuration must be a mapping: {config_filename}")

    if defaults is not None:
        config = merge_config(defaults, config)

    config = merge_config(config, overrides)

    if "_base_" in config:
        # process _base_
        base_paths = config["_base_"]
        if not isinstance(base_paths, ListConfig):
            base_paths = [base_paths]

        config.pop("_base_")
        for base_path in map(Path, base_paths):
            if not base_path.is_absolute():
                base_path = config_filename.parent / base_path

            config = load_config_file(base_path, overrides=config)

    return config


def merge_config(*configs: DictConfig | dict[Any, Any] | None) -> DictConfig:
    """Merge mapping configuration layers from lowest to highest priority.

    The rightmost non-``None`` configuration takes precedence. For example,
    ``merge_config(defaults, file_config, overrides)`` applies ``overrides`` last.

    Raises:
        TypeError: If the merged configuration is not a mapping.
    """
    config_layers = [config for config in configs if config is not None]
    config = oc.merge(*config_layers) if config_layers else oc.create({})
    if not isinstance(config, DictConfig):
        raise TypeError("Merged configuration must be a mapping.")
    return config


def print_config(
    config: ListConfig | DictConfig,
    line_length: int = 80,
    **print_kwargs: Any,
) -> None:
    """
    Print the given configuration with syntax highlighting.

    This function converts `pathlib.Path` objects to strings before printing,
    ensuring that the output YAML format remains valid. It also highlights
    configuration keys in yellow for better readability.

    Args:
        config (ListConfig | DictConfig): The configuration to print.
        line_length (int, optional): The width of the separator line (default: 80).

    """
    setup_omegaconf()

    config = pathlib2str_config(config)  # https://github.com/omry/omegaconf/issues/82
    print_kwargs = print_kwargs or {}

    print("=" * line_length, **print_kwargs)
    for line in oc.to_yaml(config).splitlines():
        print(re.sub(r"(\s*)(\w+):", rf"\1{Fore.YELLOW}\2{Fore.RESET}:", line, count=1), **print_kwargs)
    print("=" * line_length, **print_kwargs)


def save_config(
    config: DictConfig | ListConfig,
    save_directory: str | Path | None = None,
    save_filename: str = "merged_config.yaml",
) -> None:
    """Save a configuration as YAML.

    Raises:
        ValueError: If config is a ListConfig and save_directory is omitted.
    """
    if save_directory is None and isinstance(config, ListConfig):
        raise ValueError("save_directory must be specified when saving a ListConfig.")

    target_directory = Path(save_directory) if save_directory is not None else Path(config.working_directory)
    target_directory.mkdir(parents=True, exist_ok=True)

    with open(target_directory / save_filename, "w") as f:
        oc.save(pathlib2str_config(config), f)


def apply_recursively(
    func: Callable[[DictConfig | ListConfig], DictConfig | ListConfig],
) -> Callable[[DictConfig | ListConfig], DictConfig | ListConfig]:
    """
    Recursively apply a function to all elements in a DictConfig or ListConfig.

    This function traverses the configuration structure and applies the provided
    function to each element, allowing for custom transformations or operations.

    Args:
        config (DictConfig | ListConfig): The configuration to traverse.
        func (callable): The function to apply to each element.

    Returns:
        DictConfig | ListConfig: The modified configuration with the function applied.

    The input is deep-copied once before traversal. ``func`` should mutate and return
    the node it receives; nested containers are then visited in the copied tree.
    """

    def _inner_fn_recursive(config: DictConfig | ListConfig) -> DictConfig | ListConfig:
        config = func(config)

        if isinstance(config, DictConfig):
            for key, value in config.items_ex(resolve=False):
                if isinstance(value, DictConfig | ListConfig):
                    config[key] = _inner_fn_recursive(value)
        elif isinstance(config, ListConfig):
            for ii, value in enumerate(config._iter_ex(resolve=False)):
                if isinstance(value, DictConfig | ListConfig):
                    config[ii] = _inner_fn_recursive(value)

        return config

    @wraps(func)
    def _inner_fn(config: DictConfig | ListConfig) -> DictConfig | ListConfig:
        return _inner_fn_recursive(copy.deepcopy(config))

    return _inner_fn


@apply_recursively
def resolve_inherit(config: DictConfig | ListConfig) -> DictConfig | ListConfig:
    """Resolve _inherit_ in config

    Merge the dict in ``_inherit_`` into a dict of the same hierarchy.
    ``_inherit_`` is specified by omegaconf interpolation

    Args:
        config (DictConfig | ListConfig): The configuration loaded by load_config

    Returns:
        DictConfig | ListConfig: The configuration without ``_inherit_``
    """
    if isinstance(config, DictConfig) and "_inherit_" in config:
        inherit_configs = config["_inherit_"]
        if not isinstance(inherit_configs, ListConfig):
            inherit_configs = [inherit_configs]

        config.pop("_inherit_")

        for inherit_config in inherit_configs:
            inherit_config = resolve_inherit(inherit_config)
            if isinstance(inherit_config, DictConfig):
                config = oc.merge(inherit_config, config)

    return config


@apply_recursively
def pathlib2str_config(config: DictConfig | ListConfig) -> DictConfig | ListConfig:
    """
    Convert `pathlib.Path` objects in the configuration to strings.

    This function recursively traverses the configuration and replaces all `pathlib.Path`
    objects with their string representations. This is useful for saving the configuration
    in a YAML file, as YAML does not support `Path` objects.

    Args:
        config (ListConfig | DictConfig): The configuration to convert.

    Returns:
        ListConfig | DictConfig: The modified configuration with `Path` objects replaced by strings.

    """

    if isinstance(config, DictConfig):
        for k, v in config.items_ex(resolve=False):
            if isinstance(v, Path):
                config[k] = str(v)
    elif isinstance(config, ListConfig):
        for ii, value in enumerate(config._iter_ex(resolve=False)):
            if isinstance(value, Path):
                config[ii] = str(value)

    return config
