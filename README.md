# Generative AI from scratch

Conditional **GAN, VAE, DDPM/DDIM and flow matching**, implemented with PyTorch primitives on MNIST, Fashion-MNIST and CIFAR-10. The evaluator is also trained from scratch.

## Results

36 GPU training runs: **30 epochs**, the full training split (80% of the official training data), three seeds and **2,000 generated images** per model and dataset. Diffusion and flow share the same U-Net and both use 100 network evaluations per image.

Accuracy against the requested class (%): **mean ± standard deviation across three training runs**. Evaluator accuracy is measured on real images from the official test set.

| Dataset | Evaluator | GAN | VAE | Diffusion | Flow matching |
|---|---:|---:|---:|---:|---:|
| MNIST | 99.07 | 99.00 ± 0.23 | 98.12 ± 0.60 | 84.83 ± 0.95 | 95.83 ± 0.10 |
| Fashion-MNIST | 90.26 | 89.42 ± 3.56 | 81.95 ± 0.90 | 74.75 ± 3.86 | 86.22 ± 1.94 |
| CIFAR-10 | 68.78 | 34.37 ± 3.91 | 24.98 ± 0.42 | 30.20 ± 2.87 | 43.38 ± 2.12 |

![MNIST: distribution distances, accuracy and speed](results/gpu/mnist/comparison.png)

![Fashion-MNIST: distribution distances, accuracy and speed](results/gpu/fashion/comparison.png)

![CIFAR-10: distribution distances, accuracy and speed](results/gpu/cifar10/comparison.png)

FD/MMD and precision/recall use domain-classifier features: **these are not Inception FID/KID scores**. Compare them only within the same dataset and experiment. CIFAR-10 samples still show artifacts and limited detail; inspect the sample grids alongside the scores.

[Reports, samples and GPU weights](results/gpu/README.md) · [Statistics CSV](results/gpu/comparison_all.csv) · [Protocol and metrics](docs/EXPERIMENTS.md)

## Usage

Python 3.10+ and Git LFS are required. Install PyTorch for your CPU/GPU, then:

```bash
pip install -r requirements.txt
git lfs pull
python sample.py --checkpoint results/gpu/mnist/seed_42/vae/model.pth \
  --class-id 3 --count 16 --seed 0 --output samples/vae.png
```

Reproduce the comparison on two GPUs; `--resume` restores checkpoints, optimizers and RNG states:

```bash
python benchmark.py --jobs 2 --devices cuda:0 cuda:1 \
  --config configs/gpu.yaml --output runs/gpu --cache-data --resume
```

Inference weights are in `results/`. Downloaded datasets, full training checkpoints and evaluation images remain in `data/` and `runs/`, which Git ignores.

## Checks

```bash
pip install -r requirements-dev.txt
python -m pytest -q
ruff check .
ruff format --check .
```
