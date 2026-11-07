#! /usr/bin/env python

# Copyright (C) 2025 National Institute of Advanced Industrial Science and Technology (AIST)
# SPDX-License-Identifier: MIT

from aiaccel.job.backends.pbs import PBSBackend
from aiaccel.job.cli import main as run_cli


def main() -> None:
    run_cli(PBSBackend, "pbs.yaml")


if __name__ == "__main__":
    main()
