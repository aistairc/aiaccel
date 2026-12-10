# Copyright (C) 2025 National Institute of Advanced Industrial Science and Technology (AIST)
# SPDX-License-Identifier: MIT


from argparse import ArgumentParser
import logging

from hydra.utils import instantiate
from omegaconf import DictConfig
from omegaconf import OmegaConf as oc  # noqa: N813

import lightning as lt

from aiaccel.config import (
    load_config,
)
from aiaccel.config.git import collect_git_status_from_config, print_git_status
from aiaccel.job.utils import get_rank

logger = logging.getLogger(__name__)


def main() -> None:
    parser = ArgumentParser()
    parser.add_argument("config", type=str, help="Config file in YAML format")
    args, unk_args = parser.parse_known_args()

    rank = get_rank()
    is_rank_zero = rank == 0
    config = load_config(
        config_filename=args.config,
        cli_overrides=oc.from_cli(unk_args),
        print_config_enabled=is_rank_zero,
        save_config_enabled=is_rank_zero,
        save_filename="merged_config.yaml",
    )
    assert isinstance(config, DictConfig)

    if is_rank_zero:
        status_list = collect_git_status_from_config(config)
        print_git_status(status_list)

    if "seed" in config:
        lt.seed_everything(config.seed + rank, workers=True)

    # build trainer
    trainer: lt.Trainer = instantiate(config.trainer, _convert_="object")

    # start training
    trainer.fit(
        model=instantiate(config.task, _convert_="object"),
        datamodule=instantiate(config.datamodule, _convert_="object"),
        **config.get("fit_args", {}),
    )


if __name__ == "__main__":
    main()
