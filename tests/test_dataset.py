import torch
from torch.utils.data import Dataset

import dataset


class FakeDataset(Dataset):
    def __init__(self, root, train, download, transform):
        self.train = train
        self.n = 100 if train else 20
        self.targets = torch.arange(self.n) % 10

    def __len__(self):
        return self.n

    def __getitem__(self, index):
        return torch.zeros(1, 28, 28), self.targets[index]


def test_splits_are_disjoint_and_reproducible(monkeypatch):
    monkeypatch.setattr(dataset.datasets, "MNIST", FakeDataset)
    a, b, test = dataset.load_datasets("mnist", seed=42)
    again, _, _ = dataset.load_datasets("mnist", seed=42)
    assert set(a.indices).isdisjoint(b.indices)
    assert len(a) == 80 and len(b) == 20 and len(test) == 20
    assert a.indices == again.indices
    assert a.dataset.train and not test.train


def test_subset_limits_do_not_change_split(monkeypatch):
    monkeypatch.setattr(dataset.datasets, "CIFAR100", FakeDataset)
    full, val, _ = dataset.load_datasets("cifar100")
    limited, vlimited, _ = dataset.load_datasets("cifar100", train_limit=12, val_limit=6)
    assert limited.dataset.indices == full.indices
    assert len(limited) == 12 and len(vlimited) == 6


def test_materialized_data_preserves_samples_exactly():
    from torch.utils.data import TensorDataset

    original = TensorDataset(
        torch.linspace(-1, 1, 15 * 28 * 28).view(15, 1, 28, 28), torch.arange(15) % 10
    )
    cached = dataset.cache_dataset(original)
    for i in range(len(original)):
        assert torch.equal(original[i][0], cached[i][0])
        assert torch.equal(original[i][1], cached[i][1])


def test_balanced_real_calibration_uses_disjoint_class_matched_sets():
    from evaluation import balanced_test_subset

    data = FakeDataset("", False, True, None)
    a = balanced_test_subset(data, 10, 10, seed=1)
    b = balanced_test_subset(data, 10, 10, seed=2, exclude=a.indices)
    assert set(a.indices).isdisjoint(b.indices)
    assert torch.bincount(data.targets[a.indices]).tolist() == [1] * 10
    assert torch.bincount(data.targets[b.indices]).tolist() == [1] * 10
