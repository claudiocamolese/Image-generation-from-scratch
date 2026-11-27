"""One entry point for the four-method reproducible experiment."""

import argparse
import hashlib
import json
import os
import platform
import subprocess
import sys
from pathlib import Path

import numpy as np
import torch
import yaml

from dataset import SPECS, cache_dataset, load_datasets, make_loader
from evaluation import Classifier, balanced_test_subset, evaluate, extract, train_evaluator
from metrics import distribution_metrics
from models.generative import MODELS, build_model
from train import fit, load_checkpoint


def parse_args():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "command",
        choices=["benchmark", "train", "evaluate", "report"],
        nargs="?",
        default="benchmark",
    )
    parser.add_argument("--config", default="configs/gpu.yaml")
    parser.add_argument("--dataset", choices=list(SPECS))
    parser.add_argument("--model", choices=["all", *MODELS], default="all")
    parser.add_argument("--output", default="runs/gpu")
    parser.add_argument("--data-root", default="data")
    parser.add_argument("--device", default="auto")
    parser.add_argument("--threads", type=int, default=2)
    parser.add_argument("--resume", action="store_true")
    parser.add_argument(
        "--cache-data",
        action="store_true",
        help="Keep transformed training/validation images in RAM",
    )
    parser.add_argument("--seeds", type=int, nargs="+")
    for flag in [
        "epochs",
        "evaluator-epochs",
        "batch-size",
        "train-limit",
        "val-limit",
        "eval-samples",
        "metric-repeats",
        "width",
        "diffusion-steps",
        "flow-steps",
    ]:
        parser.add_argument("--" + flag, type=int)
    args = parser.parse_args()
    cfg = yaml.safe_load(Path(args.config).read_text())
    for key in list(cfg):
        value = getattr(args, key, None)
        if value is not None:
            cfg[key] = value
    for key in ["epochs", "evaluator_epochs", "batch_size", "metric_repeats"]:
        if cfg[key] < 1:
            parser.error(f"{key} must be positive")
    if cfg["eval_samples"] < 8 * SPECS[cfg["dataset"]][2]:
        parser.error("eval_samples must allow at least 8 samples per class")
    if cfg["width"] < 4 or cfg["width"] % 4:
        parser.error("width must be a positive multiple of 4")
    if min(cfg["train_limit"], cfg["val_limit"]) < 0:
        parser.error("Dataset limits must be nonnegative")
    if not 1 <= cfg["diffusion_steps"] <= cfg["timesteps"] or cfg["flow_steps"] < 1:
        parser.error("Invalid sampler step count")
    if len(set(cfg["seeds"])) != len(cfg["seeds"]):
        parser.error("Training seeds must be unique")
    return args, cfg


def run(args, cfg):
    from report import write_report

    root = Path(args.output) / cfg["dataset"]
    if args.command == "report":
        write_report(root)
        return
    torch.set_num_threads(args.threads)
    device = (
        ("cuda" if torch.cuda.is_available() else "cpu") if args.device == "auto" else args.device
    )
    root.mkdir(parents=True, exist_ok=True)
    config_path = root / "config.json"
    # The root is one experiment; refuse mixing incompatible data/settings.
    if config_path.exists():
        old = json.loads(config_path.read_text())
        if old != cfg:
            raise ValueError("Experiment config changed. Use a new --output directory.")
    else:
        config_path.write_text(json.dumps(cfg, indent=2) + "\n")
    expected = [
        root / f"seed_{seed}" / method / "metrics.json"
        for seed in cfg["seeds"]
        for method in (list(MODELS) if args.model == "all" else [args.model])
    ]
    if args.resume and args.command == "benchmark" and all(path.exists() for path in expected):
        print(f"{root}: benchmark already complete; reusing saved results.", flush=True)
        write_report(root)
        return
    train, val, test = load_datasets(
        cfg["dataset"], args.data_root, cfg["split_seed"], cfg["train_limit"], cfg["val_limit"]
    )
    cached = args.cache_data or (0 < cfg["train_limit"] <= 12000 and 0 < cfg["val_limit"] <= 2000)
    if cached:
        train, val = cache_dataset(train), cache_dataset(val)
    channels, size, classes = SPECS[cfg["dataset"]]
    architecture = dict(
        channels=channels,
        size=size,
        classes=classes,
        width=cfg["width"],
        latent=cfg["latent"],
        timesteps=cfg["timesteps"],
    )
    settings = {
        k: cfg[k] for k in ["epochs", "batch_size", "lr", "split_seed", "train_limit", "val_limit"]
    }
    settings["dataset"] = cfg["dataset"]
    cpu_name = platform.processor() or platform.machine()
    if Path("/proc/cpuinfo").exists():
        cpu_name = next(
            (
                line.split(":", 1)[1].strip()
                for line in Path("/proc/cpuinfo").read_text().splitlines()
                if line.startswith("model name")
            ),
            cpu_name,
        )
    provenance = {
        "python": platform.python_version(),
        "torch": torch.__version__,
        "device": device,
        "platform": platform.platform(),
        "threads": args.threads,
        "cached_transformed_data": cached,
        "cpu_name": cpu_name,
        "logical_cpu_count": os.cpu_count(),
        "device_name": torch.cuda.get_device_name(torch.device(device))
        if device.startswith("cuda")
        else cpu_name,
        "train_images": len(train),
        "val_images": len(val),
        "test_images": len(test),
        "git_commit": subprocess.check_output(["git", "rev-parse", "HEAD"], text=True).strip(),
        "git_dirty": bool(
            subprocess.check_output(["git", "status", "--porcelain"], text=True).strip()
        ),
        "command": sys.argv,
        "checkpoint_selection": "last epoch for every method; equal data exposure",
    }
    environment_path = root / (
        "evaluation_environment.json" if args.command == "evaluate" else "environment.json"
    )
    environment_path.write_text(json.dumps(provenance, indent=2) + "\n")
    (root / "dataset.json").write_text(
        json.dumps(
            {
                "name": cfg["dataset"],
                "class_names": test.classes,
                "shape": [channels, size, size],
                "train_images": len(train),
                "validation_images": len(val),
                "test_images": len(test),
                "split_seed": cfg["split_seed"],
            },
            indent=2,
        )
        + "\n"
    )
    methods = list(MODELS) if args.model == "all" else [args.model]
    if args.command in ("benchmark", "train"):
        for seed in cfg["seeds"]:
            for method in methods:
                fit(
                    method,
                    architecture,
                    train,
                    val,
                    root / f"seed_{seed}" / method,
                    {**settings, "seed": seed},
                    device,
                    args.resume,
                )
    if args.command in ("benchmark", "evaluate"):
        evaluator_dir = root / "evaluator"
        classifier_path = evaluator_dir / "classifier.pt"
        if classifier_path.exists():
            saved = load_checkpoint(classifier_path, device)
            if saved["architecture"] != architecture or saved["settings"] != settings:
                raise ValueError("Evaluator configuration mismatch")
            classifier = Classifier(channels, classes).to(device)
            classifier.load_state_dict(saved["state_dict"])
            classifier.eval()
            metadata = json.loads((evaluator_dir / "classifier.json").read_text())
        else:
            classifier, metadata = train_evaluator(
                train,
                val,
                test,
                architecture,
                settings,
                evaluator_dir,
                device,
                cfg["evaluator_epochs"],
            )
        print(f"Evaluator official test accuracy: {metadata['test_accuracy']:.4f}", flush=True)
        subset = balanced_test_subset(test, cfg["eval_samples"], classes, 1729)
        images = torch.cat([x for x, _ in make_loader(subset, cfg["batch_size"])])
        real_features, _ = extract(classifier, images, cfg["batch_size"], device)
        np.savez_compressed(
            root / "reference.npz", features=real_features, test_indices=subset.indices
        )
        # Disjoint real-vs-real calibration of the sample-size-dependent distances.
        baseline = balanced_test_subset(
            test, cfg["eval_samples"], classes, 2718, exclude=subset.indices
        )
        baseline_images = torch.cat([x for x, _ in make_loader(baseline, cfg["batch_size"])])
        baseline_features, _ = extract(classifier, baseline_images, cfg["batch_size"], device)
        scale = np.sqrt(np.mean(real_features**2)) + 1e-12
        calibration = distribution_metrics(
            real_features / scale, baseline_features / scale, repeats=cfg["metric_repeats"]
        )
        (root / "real_vs_real.json").write_text(json.dumps(calibration, indent=2) + "\n")
        for seed in cfg["seeds"]:
            for method in methods:
                directory = root / f"seed_{seed}" / method
                checkpoint = load_checkpoint(directory / "last.pt", device)
                if checkpoint["epoch"] != cfg["epochs"]:
                    raise ValueError(
                        f"{method} seed={seed}: incomplete training; resume training first"
                    )
                model = build_model(method, checkpoint["architecture"]).to(device)
                model.load_state_dict(checkpoint["state_dict"])
                steps = (
                    cfg["flow_steps"]
                    if method == "flow"
                    else cfg["diffusion_steps"]
                    if method == "diffusion"
                    else 1
                )
                result = evaluate(
                    model,
                    method,
                    classifier,
                    images,
                    real_features,
                    directory,
                    classes,
                    cfg["batch_size"],
                    device,
                    sample_seed=10000 + seed,
                    steps=steps,
                    repeats=cfg["metric_repeats"],
                )
                result["checkpoint_sha256"] = hashlib.sha256(
                    (directory / "last.pt").read_bytes()
                ).hexdigest()
                result["evaluator_sha256"] = metadata["sha256"]
                result["evaluation_device"] = device
                result["evaluation_threads"] = args.threads
                result["training_seed"] = seed
                result["training_seconds"] = checkpoint["training_seconds"]
                result["epochs"] = checkpoint["epoch"]
                (directory / "metrics.json").write_text(json.dumps(result, indent=2) + "\n")
        write_report(root)


def main():
    from filelock import FileLock

    args, cfg = parse_args()
    root = Path(args.output) / cfg["dataset"]
    root.mkdir(parents=True, exist_ok=True)
    # Concurrent invocations cannot mutate the same experiment.
    with FileLock(str(root / ".experiment.lock")):
        run(args, cfg)


if __name__ == "__main__":
    main()
