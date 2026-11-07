#! /usr/bin/env python

# Copyright (C) 2025 National Institute of Advanced Industrial Science and Technology (AIST)
# SPDX-License-Identifier: MIT

from aiaccel.job.backends.local import LocalBackend
from aiaccel.job.cli import create_main


main = create_main(LocalBackend, "local.yaml")


if __name__ == "__main__":
    main()
