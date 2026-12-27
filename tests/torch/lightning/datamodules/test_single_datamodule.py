# Copyright (C) 2025 National Institute of Advanced Industrial Science and Technology (AIST)
# SPDX-License-Identifier: MIT

from torch.utils.data import Dataset, RandomSampler, SequentialSampler

import pytest

from aiaccel.torch.lightning.datamodules import SingleDataModule


class StringDataset(Dataset[str]):
    def __len__(self) -> int:
        return 5

    def __getitem__(self, index: int) -> str:
        return str(index)


@pytest.mark.parametrize(("val_batch_size", "val_shuffle"), [(None, True), (1, False)])
def test_batch_sizes(val_batch_size: int | None, val_shuffle: bool) -> None:
    datamodule = SingleDataModule(
        train_dataset_fn=StringDataset,
        val_dataset_fn=StringDataset,
        batch_size=2,
        use_scatter=False,
        num_workers=1,
        val_batch_size=val_batch_size,
        val_shuffle=val_shuffle,
    )
    datamodule.setup("fit")
    train_loader = datamodule.train_dataloader()
    val_loader = datamodule.val_dataloader()

    assert train_loader.batch_size == 2
    assert train_loader.drop_last
    assert isinstance(train_loader.sampler, RandomSampler)
    assert val_loader.batch_size == (2 if val_batch_size is None else val_batch_size)
    assert not val_loader.drop_last
    assert isinstance(val_loader.sampler, RandomSampler if val_shuffle else SequentialSampler)
