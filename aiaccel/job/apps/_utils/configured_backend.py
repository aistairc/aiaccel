# Copyright (C) 2025 National Institute of Advanced Industrial Science and Technology (AIST)
# SPDX-License-Identifier: MIT

from argparse import ArgumentParser
from collections.abc import Mapping
from importlib import resources
import os
from pathlib import Path
from typing import Any, ClassVar, cast

from omegaconf import DictConfig

from aiaccel.config import prepare_config, print_config, setup_omegaconf
from aiaccel.job.apps._utils.backend import JobBackend


class ConfiguredBackend(JobBackend):
    """Common implementation for YAML-configured script backends."""

    config_name: ClassVar[str]

    def __init__(self, config: DictConfig) -> None:
        self.config = config

    @classmethod
    def main(cls) -> None:
        setup_omegaconf()

        backend = cls(cls._load_config())
        backend._parse_arguments()

        backend.run()

    @classmethod
    def _load_config(cls) -> DictConfig:
        parser = ArgumentParser(add_help=False)
        parser.add_argument("--print_config", action="store_true")
        parser.add_argument("--config", type=Path)

        args, _ = parser.parse_known_args()

        path = args.config or os.environ.get("AIACCEL_JOB_CONFIG")
        if path is None:
            path = Path(str(resources.files("aiaccel.job.apps.config") / cls.config_name))

        config = cast(DictConfig, prepare_config(Path(path)))

        if args.print_config:
            print_config(config)

        return config

    def _add_global_arguments(self, parser: ArgumentParser) -> None:
        parser.add_argument("--print_config", action="store_true")
        parser.add_argument("--config", type=Path)

    def _argument_defaults(self) -> Mapping[str, Any]:
        return {
            "walltime": self.config.walltime,
            "cpu_n_tasks_per_proc": self.config["cpu-array"].n_tasks_per_proc,
            "cpu_n_procs": self.config["cpu-array"].n_procs,
            "gpu_n_tasks_per_proc": self.config["gpu-array"].n_tasks_per_proc,
            "gpu_n_procs": self.config["gpu-array"].n_procs,
            "n_nodes": self.config["mpi"].n_nodes,
        }

    def _format_command(self) -> str:
        return self.config[self.mode].job.format(command=super()._format_command(), args=self.args)

    def _write_job_script(self, script: str) -> Path:
        self.args.log_filename.parent.mkdir(exist_ok=True, parents=True)

        script_filename = self.args.log_filename.with_suffix(".sh")
        script_filename.write_text(script)

        return script_filename
