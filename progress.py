"""Inspect training progress without loading PyTorch or checkpoints."""

import argparse
import json
from pathlib import Path


def progress(source):
    for dataset in ["mnist", "fashion", "cifar10"]:
        root = Path(source) / dataset
        if not (root / "config.json").exists():
            print(f"{dataset}: not started")
            continue
        cfg = json.loads((root / "config.json").read_text())
        completed_epochs = 0
        evaluated = 0
        total_runs = len(cfg["seeds"]) * 4
        active = []
        for seed in cfg["seeds"]:
            for method in ["gan", "vae", "diffusion", "flow"]:
                directory = root / f"seed_{seed}" / method
                history = directory / "history.json"
                if history.exists():
                    try:
                        rows = json.loads(history.read_text())
                    except json.JSONDecodeError:
                        continue  # A history write may be in flight; checkpoint saves are atomic.
                    epoch = rows[-1]["epoch"]
                    completed_epochs += epoch
                    if epoch < cfg["epochs"]:
                        active.append(f"{method}/seed{seed}: {epoch}/{cfg['epochs']}")
                evaluated += int((directory / "metrics.json").exists())
        print(
            f"{dataset}: {completed_epochs}/{total_runs * cfg['epochs']} epochs, {evaluated}/{total_runs} evaluations; "
            + ", ".join(active)
        )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", default="runs/gpu")
    progress(parser.parse_args().source)
