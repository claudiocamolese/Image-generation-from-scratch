# Generative AI from scratch

**GAN, VAE, DDPM/DDIM e flow matching condizionali**, implementati con primitive PyTorch, su MNIST, Fashion-MNIST e CIFAR-10. Anche il valutatore è addestrato da zero.

## Risultati

36 training GPU: **30 epoche**, intero split di training (80% dei dati ufficiali), tre seed e **2.000 immagini generate** per modello/dataset. Diffusione e flow condividono la U-Net e usano entrambi 100 valutazioni della rete per immagine.

Accuratezza rispetto alla classe richiesta, in percentuale: **media ± deviazione standard tra i tre training**. La colonna “Valutatore” misura la sua accuratezza sulle immagini reali di test.

| Dataset | Valutatore | GAN | VAE | Diffusione | Flow matching |
|---|---:|---:|---:|---:|---:|
| MNIST | 99.07 | 99.00 ± 0.23 | 98.12 ± 0.60 | 84.83 ± 0.95 | 95.83 ± 0.10 |
| Fashion-MNIST | 90.26 | 89.42 ± 3.56 | 81.95 ± 0.90 | 74.75 ± 3.86 | 86.22 ± 1.94 |
| CIFAR-10 | 68.78 | 34.37 ± 3.91 | 24.98 ± 0.42 | 30.20 ± 2.87 | 43.38 ± 2.12 |

![MNIST: distanza delle distribuzioni, accuratezza e velocità](results/gpu/mnist/comparison.png)

![Fashion-MNIST: distanza delle distribuzioni, accuratezza e velocità](results/gpu/fashion/comparison.png)

![CIFAR-10: distanza delle distribuzioni, accuratezza e velocità](results/gpu/cifar10/comparison.png)

Le distanze FD/MMD e precision/recall usano le feature del classificatore di dominio: **non sono FID/KID Inception**. Confrontarle solo nello stesso dataset ed esperimento. CIFAR-10 conserva artefatti e scarsa definizione; leggere i punteggi insieme alle griglie.

[Report, campioni e pesi GPU](results/gpu/README.md) · [Statistiche CSV](results/gpu/comparison_all.csv) · [Baseline CPU](results/cpu/README.md) · [Protocollo e metriche](docs/EXPERIMENTS.md)

## Utilizzo

Python 3.10+ e Git LFS. Installare PyTorch adatto alla propria CPU/GPU, quindi:

```bash
pip install -r requirements.txt
git lfs pull
python sample.py --checkpoint results/gpu/mnist/seed_42/vae/model.pth \
  --class-id 3 --count 16 --seed 0 --output samples/vae.png
```

Riprodurre il confronto su due GPU; `--resume` ripristina checkpoint, optimizer e RNG:

```bash
python benchmark.py --jobs 2 --devices cuda:0 cuda:1 \
  --config configs/gpu.yaml --output runs/gpu --cache-data --resume
```

Per una CPU usare `--config configs/cpu.yaml --output runs/cpu`. I pesi per inferenza sono in `results/`; dataset, checkpoint completi e immagini di valutazione restano in `data/` e `runs/`, ignorati da Git.

## Verifica

```bash
pip install -r requirements-dev.txt
python -m pytest -q
ruff check .
ruff format --check .
```
