# Copyright (C) 2025 National Institute of Advanced Industrial Science and Technology (AIST)
# SPDX-License-Identifier: MIT


from argparse import ArgumentParser
import logging
from pathlib import Path

from hydra.utils import instantiate
from omegaconf import DictConfig
from omegaconf import OmegaConf as oc  # noqa: N813

import lightning as lt

from aiaccel.config import (
    pathlib2str_config,
    prepare_config,
    print_config,
)
from aiaccel.config.git import collect_git_status_from_config, print_git_status
from aiaccel.job.utils import get_rank
from aiaccel.torch.lightning.callbacks import RankSeedCallback

logger = logging.getLogger(__name__)


def main() -> None:
    parser = ArgumentParser()
    parser.add_argument("config", type=str, help="Config file in YAML format")
    args, unk_args = parser.parse_known_args()

    rank = get_rank()
    is_rank_zero = rank == 0
    config = prepare_config(
        config_filename=args.config,
        overwrite_config=oc.from_cli(unk_args),
    )
    assert isinstance(config, DictConfig)

    if "seed" in config:
        config.setdefault("seed_mode", "per_rank")
        if config.seed_mode not in ("shared", "legacy", "per_rank"):
            raise ValueError(f"Invalid seed_mode: {config.seed_mode!r}; expected shared, legacy, or per_rank")

    if is_rank_zero:
        print_config(config)
        target_directory = Path(config.working_directory)
        target_directory.mkdir(parents=True, exist_ok=True)
        with open(target_directory / "merged_config.yaml", "w") as f:
            oc.save(pathlib2str_config(config), f)
        status_list = collect_git_status_from_config(config)
        print_git_status(status_list)

    if "seed" in config:
        if config.seed_mode == "legacy":
            if is_rank_zero:
                logger.warning(
                    "seed_mode=legacy may cause duplicated or missing samples when using a shuffled "
                    "DistributedSampler. Use only to reproduce previous seeding behavior."
                )
            lt.seed_everything(config.seed + rank, workers=True)
        else:
            lt.seed_everything(config.seed, workers=True)

    # build trainer
    trainer: lt.Trainer = instantiate(config.trainer, _convert_="object")

    if (
        "seed" in config
        and config.seed_mode == "per_rank"
        and not any(isinstance(callback, RankSeedCallback) for callback in trainer.callbacks)
    ):
        trainer.callbacks.append(RankSeedCallback(config.seed))

    # start training
    trainer.fit(
        model=instantiate(config.task, _convert_="object"),
        datamodule=instantiate(config.datamodule, _convert_="object"),
        **config.get("fit_args", {}),
    )


if __name__ == "__main__":
    main()
