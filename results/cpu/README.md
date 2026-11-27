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
| mnist | 96.81 | 69.93 ± 7.99 | 65.43 ± 1.36 | 12.93 ± 1.19 | 49.10 ± 3.52 |
| fashion | 79.32 | 76.80 ± 0.62 | 69.53 ± 1.20 | 19.70 ± 1.15 | 73.07 ± 2.03 |
| cifar10 | 51.07 | 20.03 ± 3.69 | 19.70 ± 1.15 | 11.67 ± 0.67 | 24.83 ± 2.19 |

[Tutti i risultati per training in CSV](comparison_all.csv). Qualità delle distribuzioni, diversità, tempi e limiti sono nei report dei singoli dataset.


Checkpoint completi e immagini generate: nella directory locale di origine. Gli hash SHA-256 in checkpoint_hashes.json identificano i pesi usati.

Pesi di inferenza inclusi come `model.pth` (generativi) e `classifier.pth` (valutatore), tracciati con Git LFS. Optimizer e RNG rimangono nei checkpoint completi locali.

```bash
git lfs pull
python sample.py --checkpoint results/cpu/cifar10/seed_42/vae/model.pth --class-id 3 --count 16 --seed 0 --output samples/vae.png
```
