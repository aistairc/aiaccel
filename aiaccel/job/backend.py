# Copyright (C) 2025 National Institute of Advanced Industrial Science and Technology (AIST)
# SPDX-License-Identifier: MIT

from abc import ABC, abstractmethod

from aiaccel.job.job import Job


class JobBackend(ABC):
    """Execute a workload synchronously."""

    @abstractmethod
    def run(self, job: Job) -> None:
        """Run a job to completion, raising an exception on failure."""
