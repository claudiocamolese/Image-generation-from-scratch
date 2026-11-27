# Risultati del confronto

Ogni dataset ha un valutatore diverso: non confrontare le distanze tra dataset.

| Dataset | Report | Grafico |
|---|---|---|
| mnist | [Report](mnist/REPORT.md) | [Grafico](mnist/comparison.png) |
| fashion | [Report](fashion/REPORT.md) | [Grafico](fashion/comparison.png) |
| cifar10 | [Report](cifar10/REPORT.md) | [Grafico](cifar10/comparison.png) |

## Accuratezza rispetto alla classe richiesta

Percentuali: media ± deviazione standard tra training indipendenti. La colonna del valutatore riporta la sua accuratezza sulle immagini reali di test; la valutazione delle immagini generate dipende da questo classificatore.

| Dataset | Valutatore | GAN | VAE | Diffusione | Flow matching |
|---|---:|---:|---:|---:|---:|
| mnist | 99.07 | 99.00 ± 0.23 | 98.12 ± 0.60 | 84.83 ± 0.95 | 95.83 ± 0.10 |
| fashion | 90.26 | 89.42 ± 3.56 | 81.95 ± 0.90 | 74.75 ± 3.86 | 86.22 ± 1.94 |
| cifar10 | 68.78 | 34.37 ± 3.91 | 24.98 ± 0.42 | 30.20 ± 2.87 | 43.38 ± 2.12 |

[Tutti i risultati per training in CSV](comparison_all.csv). Qualità delle distribuzioni, diversità, tempi e limiti sono nei report dei singoli dataset.


Checkpoint completi e immagini generate: nella directory locale di origine. Gli hash SHA-256 in checkpoint_hashes.json identificano i pesi usati.

Pesi di inferenza inclusi come `model.pth` (generativi) e `classifier.pth` (valutatore), tracciati con Git LFS. Optimizer e RNG rimangono nei checkpoint completi locali.

```bash
git lfs pull
python sample.py --checkpoint results/gpu/cifar10/seed_42/vae/model.pth --class-id 3 --count 16 --seed 0 --output samples/vae.png
```
