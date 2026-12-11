# Copyright (C) 2025 National Institute of Advanced Industrial Science and Technology (AIST)
# SPDX-License-Identifier: MIT

import argparse

from omegaconf import OmegaConf as oc  # noqa: N813

from aiaccel.config.config import load_config
from aiaccel.config.git import collect_git_status_from_config, print_git_status


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("config", help="Configuration file path")

    args, unk_args = parser.parse_known_args()
    config = load_config(args.config, cli_overrides=oc.from_cli(unk_args))

    git_status = collect_git_status_from_config(config)

    print_git_status(git_status)

    if len([status for status in git_status if not status.ready()]) > 0:
        exit(1)
    else:
        exit(0)


if __name__ == "__main__":
    main()
