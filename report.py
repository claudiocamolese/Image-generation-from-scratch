"""Produce a reviewer-readable report and machine-readable result tables."""

import csv
import json
from pathlib import Path

import numpy as np


def write_report(root):
    root = Path(root)
    rows = [json.loads(p.read_text()) for p in sorted(root.glob("seed_*/*/metrics.json"))]
    if not rows:
        raise ValueError(f"No evaluation results under {root}")
    columns = [
        "method",
        "training_seed",
        "epochs",
        "samples",
        "feature_fd",
        "conditional_accuracy",
        "feature_precision",
        "feature_recall",
        "images_per_second",
        "training_seconds",
        "parameters",
        "network_evaluations_per_image",
    ]
    with (root / "comparison.csv").open("w", newline="") as f:
        writer = csv.DictWriter(
            f,
            columns + ["polynomial_mmd_mean", "polynomial_mmd_std_subsets"],
            extrasaction="ignore",
            lineterminator="\n",
        )
        writer.writeheader()
        writer.writerows(
            {
                **row,
                "polynomial_mmd_mean": row["feature_polynomial_mmd"]["mean"],
                "polynomial_mmd_std_subsets": row["feature_polynomial_mmd"]["std"],
            }
            for row in rows
        )
    summary = []
    for method in dict.fromkeys(row["method"] for row in rows):
        group = [row for row in rows if row["method"] == method]
        item = {"method": method, "training_seeds": len(group)}
        for key in columns[4:-2] + ["parameters", "network_evaluations_per_image"]:
            values = np.array([row[key] for row in group])
            item[key] = {
                "mean": float(values.mean()),
                "std_across_training_seeds": float(values.std(ddof=1)) if len(values) > 1 else None,
            }
        mmd = np.array([row["feature_polynomial_mmd"]["mean"] for row in group])
        item["feature_polynomial_mmd"] = {
            "mean": float(mmd.mean()),
            "std_across_training_seeds": float(mmd.std(ddof=1)) if len(mmd) > 1 else None,
        }
        summary.append(item)
    (root / "summary.json").write_text(json.dumps(summary, indent=2) + "\n")
    cfg = json.loads((root / "config.json").read_text())
    evaluator = json.loads((root / "evaluator/classifier.json").read_text())
    calibration = json.loads((root / "real_vs_real.json").read_text())

    def value(row, key, percentage=False):
        metric = row[key]
        factor = 100 if percentage else 1
        text = f"{factor * metric['mean']:.3f}"
        if metric["std_across_training_seeds"] is not None:
            text += f" ± {factor * metric['std_across_training_seeds']:.3f}"
        return text

    lines = [
        f"# Generative comparison: {cfg['dataset']}",
        "",
        f"{cfg['epochs']} epochs per method, batch size {cfg['batch_size']}, seed {cfg['seeds']}.",
        f"Training images: {cfg['train_limit'] or 'full 80% training split'}; {cfg['eval_samples']} samples per model.",
        "",
        f"Evaluator accuracy on the official test set: {evaluator['test_accuracy']:.2%}.",
        f"Real-vs-real calibration: feature FD = {calibration['feature_fd']:.3f}.",
        "",
        "| Method | Seeds | Feature FD ↓ | Polynomial MMD ↓ | Conditional acc. % ↑ | Precision ↑ | Recall ↑ | img/s ↑ |",
        "|---|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for row in summary:
        vals = [
            row["method"],
            str(row["training_seeds"]),
            value(row, "feature_fd"),
            value(row, "feature_polynomial_mmd"),
            value(row, "conditional_accuracy", True),
            value(row, "feature_precision"),
            value(row, "feature_recall"),
            value(row, "images_per_second"),
        ]
        lines.append("| " + " | ".join(vals) + " |")
    lines += [
        "",
        "![Quality and generation cost](comparison.png)",
        "",
        "![Feature-space precision and recall](quality_diversity.png)",
        "",
        "## Interpretation and limitations",
        "",
        "Distances use 64 features from a classifier trained from scratch on the training split, selected on validation and then frozen. "
        "These are not Inception FID/KID scores and cannot be compared with published scores in that feature space. "
        "All methods share the RMS feature scale of the real test reference. "
        "Sensitivity to semantic errors depends on the classifier: interpret scores alongside its accuracy and the sample grids.",
        "",
        "FD measures differences in means and covariances; polynomial MMD uses the unbiased cubic-kernel estimator. "
        "Finite-sample MMD estimates can be negative. Precision/recall use k-NN manifolds (k=3) to assess quality and coverage in the same feature space.",
        "",
        "The ± values are standard deviations across independent training runs, where available. "
        "FD bootstrap intervals in metrics.json describe image resampling, not variation across training runs. "
        "MMD subset standard deviations come from overlapping subsets and are not confidence intervals across training runs.",
        "",
        "Training losses cannot be compared across model families. Unpaired real/generated images are not scored with reconstruction L1/MSE. "
        "Generation timings exclude warmup and include transferring samples to the CPU. "
        "GAN/VAE use one decoder pass; diffusion uses DDIM with eta=0, and flow uses Heun with two network evaluations per step.",
        "",
        "This budget measures the chosen implementations and hyperparameters; it does not establish general superiority of a model family. "
        "A single seed or a few epochs provide a pilot experiment rather than a statistical conclusion. "
        "GAN parameter counts include the generator and discriminator; VAE counts include the encoder and decoder.",
        "",
        "## Samples",
        "",
    ]
    if (root / "dataset.json").exists():
        names = json.loads((root / "dataset.json").read_text())["class_names"]
        lines += [
            "Grid rows, from top to bottom: "
            + ", ".join(f"{i}: {name}" for i, name in enumerate(names))
            + ".",
            "",
        ]
    for row in rows:
        lines += [
            f"### {row['method']}, seed {row['training_seed']}",
            "",
            f"![samples](seed_{row['training_seed']}/{row['method']}/samples.png)",
            "",
        ]
    (root / "REPORT.md").write_text("\n".join(lines).rstrip() + "\n")
    plot_results(root, summary)
    print(f"Report: {root / 'REPORT.md'}", flush=True)


def plot_results(root, summary):
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, axes = plt.subplots(1, 3, figsize=(12, 3.5))
    for ax, key, title in zip(
        axes,
        ["feature_fd", "conditional_accuracy", "images_per_second"],
        ["Domain feature FD ↓", "Conditional accuracy ↑", "Images per second ↑"],
    ):
        ax.bar(
            [r["method"] for r in summary],
            [r[key]["mean"] for r in summary],
            yerr=[r[key]["std_across_training_seeds"] or 0 for r in summary],
            capsize=4,
        )
        ax.set_title(title)
        if key == "images_per_second":
            ax.set_yscale("log")
        ax.grid(axis="y", alpha=0.2)
    fig.tight_layout()
    fig.savefig(root / "comparison.png", dpi=160)
    plt.close(fig)
    fig, ax = plt.subplots(figsize=(5.5, 4.5))
    for row in summary:
        precision, recall = row["feature_precision"], row["feature_recall"]
        ax.errorbar(
            precision["mean"],
            recall["mean"],
            xerr=precision["std_across_training_seeds"] or 0,
            yerr=recall["std_across_training_seeds"] or 0,
            fmt="o",
            capsize=4,
            label=row["method"],
        )
    ax.set(
        xlim=(0, 1),
        ylim=(0, 1),
        xlabel="Feature precision",
        ylabel="Feature recall",
        title="Quality and coverage (mean ± training std)",
    )
    ax.legend()
    ax.grid(alpha=0.2)
    fig.tight_layout()
    fig.savefig(root / "quality_diversity.png", dpi=160)
    plt.close(fig)
