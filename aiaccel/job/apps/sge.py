#! /usr/bin/env python

# Copyright (C) 2025 National Institute of Advanced Industrial Science and Technology (AIST)
# SPDX-License-Identifier: MIT

from aiaccel.job.backends.sge import SGEBackend
from aiaccel.job.cli import main as run_cli


def main() -> None:
    run_cli(SGEBackend, "sge.yaml")


if __name__ == "__main__":
    main()
