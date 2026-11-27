"""Train a real-only evaluator, freeze it, compare unpaired generated images."""

import hashlib
import json
import time
from pathlib import Path

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F
from torch.utils.data import Subset
from torchvision.utils import save_image

from dataset import make_loader
from metrics import distribution_metrics
from train import atomic_save, seed_everything


class Classifier(nn.Module):
    def __init__(self, channels=1, classes=10):
        super().__init__()
        self.features = nn.Sequential(
            nn.Conv2d(channels, 16, 3, padding=1),
            nn.ReLU(),
            nn.MaxPool2d(2),
            nn.Conv2d(16, 32, 3, padding=1),
            nn.ReLU(),
            nn.MaxPool2d(2),
            nn.Conv2d(32, 64, 3, padding=1),
            nn.ReLU(),
            nn.AdaptiveAvgPool2d((2, 2)),
            nn.Flatten(),
            nn.Linear(256, 64),
            nn.ReLU(),
        )
        self.head = nn.Linear(64, classes)

    def forward(self, x):
        return self.head(self.features(x))


@torch.inference_mode()
def accuracy(model, data, batch_size, device):
    model.eval()
    correct, n = 0, 0
    for x, y in make_loader(data, batch_size):
        correct += (model(x.to(device)).argmax(1).cpu() == y).sum().item()
        n += len(y)
    return correct / n


def train_evaluator(train, val, test, architecture, settings, directory, device, epochs=5):
    seed_everything(31415)
    directory = Path(directory)
    directory.mkdir(parents=True, exist_ok=True)
    model = Classifier(architecture["channels"], architecture["classes"]).to(device)
    opt = torch.optim.Adam(model.parameters(), lr=0.001)
    best_accuracy, history = -1.0, []
    for epoch in range(epochs):
        model.train()
        for x, y in make_loader(train, settings["batch_size"], True, 31415 + epoch):
            opt.zero_grad(set_to_none=True)
            loss = F.cross_entropy(model(x.to(device)), y.to(device))
            loss.backward()
            opt.step()
        score = accuracy(model, val, settings["batch_size"], device)
        history.append({"epoch": epoch + 1, "validation_accuracy": score})
        print(f"evaluator epoch={epoch + 1} validation_accuracy={score:.4f}", flush=True)
        if score > best_accuracy:
            best_accuracy = score
            atomic_save(
                {
                    "state_dict": model.state_dict(),
                    "architecture": architecture,
                    "settings": settings,
                    "history": list(history),
                },
                directory / "classifier.pt",
            )
    saved = torch.load(directory / "classifier.pt", map_location=device, weights_only=True)
    model.load_state_dict(saved["state_dict"])
    metadata = {
        "validation_accuracy": best_accuracy,
        "test_accuracy": accuracy(model, test, settings["batch_size"], device),
        "history": history,
        "selection": "best validation accuracy; official test used only after selection",
        "sha256": hashlib.sha256((directory / "classifier.pt").read_bytes()).hexdigest(),
    }
    (directory / "classifier.json").write_text(json.dumps(metadata, indent=2) + "\n")
    return model.eval(), metadata


@torch.inference_mode()
def extract(model, images, batch_size, device):
    features, predictions = [], []
    for x in images.split(batch_size):
        f = model.features(x.to(device))
        features.append(f.cpu())
        predictions.append(model.head(f).argmax(1).cpu())
    return torch.cat(features).numpy(), torch.cat(predictions).numpy()


def balanced_test_subset(test, count, classes, seed, exclude=None):
    # One shared, class-balanced official-test reference for all methods.
    rng = np.random.default_rng(seed)
    targets = np.asarray(test.targets)
    available = np.ones(len(test), dtype=bool)
    if exclude is not None:
        available[np.asarray(exclude, dtype=int)] = False
    indices = []
    for cls in range(classes):
        pool = np.flatnonzero((targets == cls) & available)
        n = count // classes + int(cls < count % classes)
        if n > len(pool):
            raise ValueError(f"Not enough real test images in class {cls}")
        indices.extend(rng.choice(pool, n, replace=False).tolist())
    return Subset(test, indices)


def synchronize(device):
    if device.startswith("cuda"):
        torch.cuda.synchronize(device)


@torch.inference_mode()
def evaluate(
    model,
    method,
    classifier,
    real_images,
    reference_features,
    directory,
    classes,
    batch_size,
    device,
    sample_seed=123,
    steps=50,
    repeats=50,
):
    seed_everything(sample_seed)
    model.eval()
    n = len(real_images)
    labels = torch.tensor(
        [c for c in range(classes) for _ in range(n // classes + int(c < n % classes))]
    )
    # Exclude warmup from timing, and restore RNG for reproducible samples.
    with torch.random.fork_rng(
        devices=[torch.device(device).index or 0] if device.startswith("cuda") else []
    ):
        model.sample(labels[: min(batch_size, n)].to(device), steps)
    synchronize(device)
    start = time.perf_counter()
    samples = []
    for y in labels.split(batch_size):
        samples.append(model.sample(y.to(device), steps).cpu())
    synchronize(device)
    seconds = time.perf_counter() - start
    samples = torch.cat(samples).clamp(-1, 1)
    if not torch.isfinite(samples).all():
        raise FloatingPointError(f"Nonfinite {method} samples")
    fake_features, pred = extract(classifier, samples, batch_size, device)
    # Feature scaling fitted ONLY on the shared test reference, identically for all models.
    scale = np.sqrt(np.mean(reference_features**2)) + 1e-12
    result = distribution_metrics(
        reference_features / scale, fake_features / scale, sample_seed, repeats
    )
    confusion = np.bincount(labels.numpy() * classes + pred, minlength=classes * classes).reshape(
        classes, classes
    )
    result.update(
        {
            "conditional_confusion_matrix": confusion.tolist(),
            "predicted_class_counts": confusion.sum(0).tolist(),
            "method": method,
            "samples": n,
            "sample_seed": sample_seed,
            "conditional_accuracy": float((pred == labels.numpy()).mean()),
            "per_class_accuracy": {
                str(c): float((pred[labels.numpy() == c] == c).mean()) for c in range(classes)
            },
            "predicted_classes_covered": int(len(np.unique(pred))),
            "sampling_seconds": seconds,
            "images_per_second": n / seconds,
            "sampling_batch_size": batch_size,
            "warmup_images": min(batch_size, n),
            "sampling_steps": steps if method in ("flow", "diffusion") else 1,
            "network_evaluations_per_image": steps * 2
            if method == "flow"
            else steps
            if method == "diffusion"
            else 1,
            "parameters": sum(p.numel() for p in model.parameters()),
            "feature_scale": float(scale),
        }
    )
    directory = Path(directory)
    directory.mkdir(parents=True, exist_ok=True)
    # Rows = classes, columns = different noise draws. Fixed [-1,1] scaling.
    grid_indices = torch.cat([torch.where(labels == c)[0][:8] for c in range(classes)])
    save_image(samples[grid_indices] * 0.5 + 0.5, directory / "samples.png", nrow=8)
    np.savez_compressed(
        directory / "generated.npz",
        images=samples.numpy(),
        labels=labels.numpy(),
        predicted_labels=pred,
        features=fake_features,
    )
    (directory / "metrics.json").write_text(json.dumps(result, indent=2) + "\n")
    print(
        f"evaluation {method}: FD={result['feature_fd']:.3f} conditional_accuracy={result['conditional_accuracy']:.3f}",
        flush=True,
    )
    return result
