"""Export results and optional inference weights, excluding optimizers/samples."""

import argparse
import csv
import hashlib
import json
import shutil
from pathlib import Path


def export(source, destination, include_weights=False):
    source, destination = Path(source), Path(destination)
    if not source.exists():
        raise FileNotFoundError(source)
    # A result may only be advertised as complete if every configured training exists.
    combined = []
    overview = []
    manifest = {}
    inference_manifest = {}
    for dataset in ["mnist", "fashion", "cifar10"]:
        root = source / dataset
        if not root.exists():
            continue
        config = json.loads((root / "config.json").read_text())
        previous = destination / dataset / "config.json"
        if previous.exists() and json.loads(previous.read_text()) != config:
            raise ValueError(
                f"Destination already contains a different {dataset} experiment; choose another destination"
            )
        missing = [
            f"seed_{seed}/{method}"
            for seed in config["seeds"]
            for method in ["gan", "vae", "diffusion", "flow"]
            if not (root / f"seed_{seed}" / method / "metrics.json").exists()
        ]
        if missing:
            raise ValueError(f"Incomplete {dataset}: {missing}")
        for path in root.rglob("*"):
            if path.is_file() and path.suffix in (".json", ".csv", ".md", ".png"):
                target = destination / path.relative_to(source)
                target.parent.mkdir(parents=True, exist_ok=True)
                shutil.copy2(path, target)
        for path in root.rglob("*.pt"):
            source_hash = hashlib.sha256(path.read_bytes()).hexdigest()
            manifest[str(path.relative_to(source))] = source_hash
            if include_weights:
                import torch

                checkpoint = torch.load(path, map_location="cpu", weights_only=True)
                inference = {
                    key: checkpoint[key]
                    for key in [
                        "format_version",
                        "method",
                        "architecture",
                        "settings",
                        "epoch",
                        "state_dict",
                    ]
                    if key in checkpoint
                }
                inference["artifact_type"] = (
                    "classifier" if path.name == "classifier.pt" else "generative_inference"
                )
                inference["training_checkpoint_sha256"] = source_hash
                target = destination / path.relative_to(source).with_name(
                    "classifier.pth" if path.name == "classifier.pt" else "model.pth"
                )
                target.parent.mkdir(parents=True, exist_ok=True)
                torch.save(inference, target)
                inference_manifest[str(target.relative_to(destination))] = {
                    "sha256": hashlib.sha256(target.read_bytes()).hexdigest(),
                    "training_checkpoint_sha256": source_hash,
                }
        for row in csv.DictReader((root / "comparison.csv").open()):
            combined.append({"dataset": dataset, **row})
        summary = {row["method"]: row for row in json.loads((root / "summary.json").read_text())}
        evaluator = json.loads((root / "evaluator/classifier.json").read_text())
        overview.append((dataset, evaluator["test_accuracy"], summary))
    if not combined:
        raise ValueError("No completed results to export")
    with (destination / "comparison_all.csv").open("w", newline="") as f:
        writer = csv.DictWriter(f, list(combined[0]), lineterminator="\n")
        writer.writeheader()
        writer.writerows(combined)
    for name in ["runtime_notes.json", "requirements-gpu-lock.txt", "hardware.csv"]:
        if (source / name).exists():
            shutil.copy2(source / name, destination / name)
    (destination / "checkpoint_hashes.json").write_text(json.dumps(manifest, indent=2) + "\n")
    if inference_manifest:
        (destination / "inference_checkpoint_hashes.json").write_text(
            json.dumps(inference_manifest, indent=2) + "\n"
        )
    lines = [
        "# Risultati del confronto",
        "",
        "Ogni dataset ha un valutatore diverso: non confrontare le distanze tra dataset.",
        "",
        "| Dataset | Report | Grafico |",
        "|---|---|---|",
    ]
    for dataset in dict.fromkeys(row["dataset"] for row in combined):
        lines.append(
            f"| {dataset} | [Report]({dataset}/REPORT.md) | [Grafico]({dataset}/comparison.png) |"
        )
    lines += [
        "",
        "## Accuratezza rispetto alla classe richiesta",
        "",
        "Percentuali: media ± deviazione standard tra training indipendenti. "
        "La colonna del valutatore riporta la sua accuratezza sulle immagini reali di test; "
        "la valutazione delle immagini generate dipende da questo classificatore.",
        "",
        "| Dataset | Valutatore | GAN | VAE | Diffusione | Flow matching |",
        "|---|---:|---:|---:|---:|---:|",
    ]
    for dataset, evaluator_accuracy, summary in overview:
        cells = [dataset, f"{100 * evaluator_accuracy:.2f}"]
        for method in ["gan", "vae", "diffusion", "flow"]:
            metric = summary[method]["conditional_accuracy"]
            cell = f"{100 * metric['mean']:.2f}"
            if metric["std_across_training_seeds"] is not None:
                cell += f" ± {100 * metric['std_across_training_seeds']:.2f}"
            cells.append(cell)
        lines.append("| " + " | ".join(cells) + " |")
    lines += [
        "",
        "[Tutti i risultati per training in CSV](comparison_all.csv). "
        "Qualità delle distribuzioni, diversità, tempi e limiti sono nei report dei singoli dataset.",
        "",
    ]
    lines += [
        "",
        "Checkpoint completi e immagini generate: nella directory locale di origine. "
        "Gli hash SHA-256 in checkpoint_hashes.json identificano i pesi usati.",
        "",
    ]
    if include_weights:
        example = sorted(destination.glob("*/seed_*/vae/model.pth"))[0]
        lines += [
            "Pesi di inferenza inclusi come `model.pth` (generativi) e `classifier.pth` (valutatore), tracciati con Git LFS. "
            "Optimizer e RNG rimangono nei checkpoint completi locali.",
            "",
            "```bash",
            "git lfs pull",
            "python sample.py --checkpoint "
            + str(example)
            + " --class-id 3 --count 16 --seed 0 --output samples/vae.png",
            "```",
            "",
        ]
    (destination / "README.md").write_text("\n".join(lines))


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--source", default="runs/cpu")
    p.add_argument("--destination", default="results/cpu")
    p.add_argument(
        "--include-weights",
        action="store_true",
        help="Include inference weights without optimizer/RNG",
    )
    args = p.parse_args()
    export(args.source, args.destination, args.include_weights)
