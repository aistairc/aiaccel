# Copyright (C) 2025 National Institute of Advanced Industrial Science and Technology (AIST)
# SPDX-License-Identifier: MIT

import random

import numpy as np

import torch

import lightning as lt
from lightning.pytorch.strategies import DDPStrategy


class RankSeedCallback(lt.Callback):
    """Seed the process RNGs separately for each DDP rank at the start of fitting.

    The global Lightning seed is left unchanged so that DistributedSampler uses
    the same seed on every rank. Single-process training and other strategies
    are left unchanged.

    Args:
        seed: Base seed shared across ranks.
    """

    def __init__(self, seed: int) -> None:
        super().__init__()
        self.seed = seed

    def on_fit_start(self, trainer: lt.Trainer, pl_module: lt.LightningModule) -> None:  # type: ignore[override]
        """Set rank-specific RNGs after DDP setup and before data loading."""
        if not isinstance(trainer.strategy, DDPStrategy) or trainer.world_size <= 1:
            return

        seed = (self.seed + trainer.global_rank) % (2**32)
        random.seed(seed)
        np.random.seed(seed)
        torch.manual_seed(seed)
