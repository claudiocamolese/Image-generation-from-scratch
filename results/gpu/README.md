# Comparison results

Each dataset has its own evaluator: do not compare feature distances across datasets.

| Dataset | Report | Chart |
|---|---|---|
| mnist | [Report](mnist/REPORT.md) | [Chart](mnist/comparison.png) |
| fashion | [Report](fashion/REPORT.md) | [Chart](fashion/comparison.png) |
| cifar10 | [Report](cifar10/REPORT.md) | [Chart](cifar10/comparison.png) |

## Conditional generation accuracy

Percentages: mean ± standard deviation across independent training runs. The evaluator column reports accuracy on real test images; generated-image evaluation depends on this classifier.

| Dataset | Evaluator | GAN | VAE | Diffusion | Flow matching |
|---|---:|---:|---:|---:|---:|
| mnist | 99.07 | 99.00 ± 0.23 | 98.12 ± 0.60 | 84.83 ± 0.95 | 95.83 ± 0.10 |
| fashion | 90.26 | 89.42 ± 3.56 | 81.95 ± 0.90 | 74.75 ± 3.86 | 86.22 ± 1.94 |
| cifar10 | 68.78 | 34.37 ± 3.91 | 24.98 ± 0.42 | 30.20 ± 2.87 | 43.38 ± 2.12 |

[All per-run results as CSV](comparison_all.csv). Distribution quality, diversity, timings and limitations are detailed in the dataset reports.


Full training checkpoints and generated images remain in the original local run directory. SHA-256 hashes in checkpoint_hashes.json identify the checkpoints used.

Inference weights are included as `model.pth` (generative models) and `classifier.pth` (evaluators), tracked with Git LFS. Optimizer and RNG states remain in the full local training checkpoints.

```bash
git lfs pull
python sample.py --checkpoint results/gpu/mnist/seed_42/vae/model.pth --class-id 3 --count 16 --seed 0 --output samples/vae.png
```
