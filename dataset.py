"""Reproducible, disjoint training/validation and official test splits."""
import torch
from torch.utils.data import DataLoader, Subset, TensorDataset, random_split
from torchvision import datasets, transforms

SPECS = {'mnist': (1, 28, 10), 'fashion': (1, 28, 10), 'cifar10': (3, 32, 10), 'cifar100': (3, 32, 100)}


def load_datasets(name, root='data', seed=42, train_limit=0, val_limit=0):
    channels, _, _ = SPECS[name]
    transform = transforms.Compose([transforms.ToTensor(), transforms.Normalize([.5] * channels, [.5] * channels)])
    cls = {'mnist': datasets.MNIST, 'fashion': datasets.FashionMNIST, 'cifar10': datasets.CIFAR10, 'cifar100': datasets.CIFAR100}[name]
    # Fashion's original HTTP mirror is often unavailable.
    if name == 'fashion':
        cls.mirrors = ['https://fashion-mnist.s3-website.eu-central-1.amazonaws.com/', 'https://raw.githubusercontent.com/zalandoresearch/fashion-mnist/master/data/fashion/']
    full = cls(root=root, train=True, download=True, transform=transform)
    test = cls(root=root, train=False, download=True, transform=transform)
    nval = len(full) // 5
    train, val = random_split(full, [len(full) - nval, nval], generator=torch.Generator().manual_seed(seed))
    if train_limit:
        train = Subset(train, range(min(train_limit, len(train))))
    if val_limit:
        val = Subset(val, range(min(val_limit, len(val))))
    return train, val, test


def make_loader(data, batch_size=128, shuffle=False, seed=42):
    return DataLoader(data, batch_size=batch_size, shuffle=shuffle, num_workers=0,
                      generator=torch.Generator().manual_seed(seed))


class MyDataloader:
    """Compatibility interface for historical code."""
    def __init__(self, dataset_name, root='data', seed=42):
        self.datasets = load_datasets(dataset_name, root, seed)
        self.seed = seed

    def get_dataloader(self):
        return tuple(make_loader(d, 64, i == 0, self.seed) for i, d in enumerate(self.datasets))


def cache_dataset(data):
    """Materialize exactly the existing transformed samples, without resampling."""
    batches = list(make_loader(data, batch_size=512))
    return TensorDataset(torch.cat([x for x, _ in batches]), torch.cat([y for _, y in batches]))
