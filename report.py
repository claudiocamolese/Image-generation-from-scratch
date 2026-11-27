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
        f"# Confronto generativo: {cfg['dataset']}",
        "",
        f"{cfg['epochs']} epoche per metodo, batch {cfg['batch_size']}, seed {cfg['seeds']}.",
        f"Immagini di training: {cfg['train_limit'] or 'intero split 80%'}; {cfg['eval_samples']} campioni per modello.",
        "",
        f"Accuratezza del valutatore sul test ufficiale: {evaluator['test_accuracy']:.2%}.",
        f"Calibrazione real-vs-real: feature FD = {calibration['feature_fd']:.3f}.",
        "",
        "| Metodo | Seed | Feature FD ↓ | Polynomial MMD ↓ | Acc. cond. % ↑ | Precision ↑ | Recall ↑ | img/s ↑ |",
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
        "![Confronto qualità e costo](comparison.png)",
        "",
        "![Precision e recall nello spazio di feature](quality_diversity.png)",
        "",
        "## Interpretazione e limiti",
        "",
        "Le distanze sono calcolate nelle 64 feature di un classificatore addestrato da zero sul solo train, scelto sulla validation e poi congelato. "
        "Non sono FID/KID Inception e non vanno confrontate con valori pubblicati in quello spazio. "
        "La scala comune delle feature è la RMS del riferimento reale di test. "
        "La capacità di rilevare difetti semantici dipende dal classificatore: leggere i punteggi insieme alla sua accuratezza e alle griglie.",
        "",
        "FD misura differenze tra media/covarianza; polynomial MMD usa lo stimatore unbiased con kernel cubico. "
        "Valori MMD negativi sono possibili a campione finito. Precision/recall usano manifold k-NN (k=3): qualità e copertura, nello stesso spazio di feature.",
        "",
        "Le barre ± sono deviazioni standard tra training indipendenti, quando presenti. "
        "Gli intervalli bootstrap FD nei metrics.json descrivono il ricampionamento delle immagini, non la variabilità tra training. "
        "La std MMD deriva da sottoinsiemi sovrapposti e non è un intervallo di confidenza del training.",
        "",
        "La loss di training non è confrontabile tra famiglie. Non usiamo L1/MSE tra immagini generate e immagini reali non accoppiate. "
        "I tempi escludono il warmup e includono il trasferimento dei campioni su CPU. "
        "GAN/VAE richiedono una passata del decoder; diffusione usa DDIM eta=0, flow usa Heun (due valutazioni per passo).",
        "",
        "Questo budget misura le prestazioni delle implementazioni e degli iperparametri scelti; non stabilisce una superiorità generale delle famiglie. "
        "Un solo seed o poche epoche costituiscono un pilot, non una conclusione statistica. "
        "GAN include generatore e discriminatore nel conteggio dei parametri, VAE include encoder e decoder.",
        "",
        "## Campioni",
        "",
    ]
    if (root / "dataset.json").exists():
        names = json.loads((root / "dataset.json").read_text())["class_names"]
        lines += [
            "Righe delle griglie dall’alto: "
            + ", ".join(f"{i}: {name}" for i, name in enumerate(names))
            + ".",
            "",
        ]
    for row in rows:
        lines += [
            f"### {row['method']}, seed {row['training_seed']}",
            "",
            f"![campioni](seed_{row['training_seed']}/{row['method']}/samples.png)",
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
