# Copyright (C) 2025 National Institute of Advanced Industrial Science and Technology (AIST)
# SPDX-License-Identifier: MIT

import json
import os
from pathlib import Path
import random
import subprocess
import sys
from unittest.mock import Mock

import numpy as np

import torch
from torch import nn
from torch.utils.data import DataLoader, TensorDataset

import lightning as lt
from lightning.pytorch.strategies import DDPStrategy

import pytest

from aiaccel.torch.lightning.callbacks import RankSeedCallback


class SeedProbe(lt.LightningModule):
    def __init__(self, output_dir: Path) -> None:
        super().__init__()
        self.output_dir = output_dir
        self.layer = nn.Linear(1, 1)
        self.indices: list[int] = []
        self.epochs: list[list[int]] = []
        self.rng_values: list[float] = []

    def on_fit_start(self) -> None:
        self.rng_values = [random.random(), float(np.random.random()), torch.rand(()).item()]

    def training_step(self, batch: list[torch.Tensor], batch_idx: int) -> torch.Tensor:
        indices = batch[0]
        self.indices.extend(indices.tolist())
        output: torch.Tensor = self.layer(indices.float().unsqueeze(1))
        return output.square().mean()

    def on_train_epoch_end(self) -> None:
        self.epochs.append(self.indices)
        self.indices = []

    def on_fit_end(self) -> None:
        payload = {
            "epochs": self.epochs,
            "rng_values": self.rng_values,
            "global_seed": os.environ["PL_GLOBAL_SEED"],
        }
        (self.output_dir / f"rank-{self.global_rank}.json").write_text(json.dumps(payload))

    def configure_optimizers(self) -> torch.optim.Optimizer:
        return torch.optim.SGD(self.parameters(), lr=0.001)

    def train_dataloader(self) -> DataLoader[tuple[torch.Tensor, ...]]:
        return DataLoader(TensorDataset(torch.arange(32)), batch_size=4, shuffle=True, num_workers=0)


@pytest.mark.parametrize(("strategy", "world_size"), [(DDPStrategy(), 1), (object(), 2)])
def test_rank_seed_callback_no_op(strategy: object, world_size: int) -> None:
    trainer = Mock(strategy=strategy, world_size=world_size, global_rank=0)
    state = torch.get_rng_state()
    RankSeedCallback(42).on_fit_start(trainer, Mock())
    assert torch.equal(torch.get_rng_state(), state)


@pytest.mark.skipif(
    not torch.distributed.is_available() or not torch.distributed.is_gloo_available(),
    reason="CPU DDP requires Gloo",
)
def test_rank_seed_ddp(tmp_path: Path) -> None:
    runs = []
    for i in range(2):
        output_dir = tmp_path / str(i)
        output_dir.mkdir()
        env = {**os.environ, "OMP_NUM_THREADS": "1", "MKL_NUM_THREADS": "1"}
        subprocess.run(
            [sys.executable, str(Path(__file__).resolve()), str(output_dir)],
            env=env,
            check=True,
            timeout=120,
        )
        ranks = [json.loads((output_dir / f"rank-{rank}.json").read_text()) for rank in range(2)]
        assert all(rank["global_seed"] == "42" for rank in ranks)
        for epoch in range(2):
            indices = ranks[0]["epochs"][epoch] + ranks[1]["epochs"][epoch]
            assert sorted(indices) == list(range(32))
        assert ranks[0]["epochs"][0] != ranks[0]["epochs"][1]
        assert all(a != b for a, b in zip(ranks[0]["rng_values"], ranks[1]["rng_values"], strict=True))
        runs.append(ranks)
    assert runs[0] == runs[1]


if __name__ == "__main__":
    lt.seed_everything(42, workers=True)
    trainer = lt.Trainer(
        accelerator="cpu",
        devices=2,
        strategy="ddp",
        max_epochs=2,
        logger=False,
        enable_checkpointing=False,
        enable_progress_bar=False,
        enable_model_summary=False,
        callbacks=[RankSeedCallback(42)],
    )
    trainer.fit(SeedProbe(Path(sys.argv[1])))
