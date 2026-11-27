# Generative AI from scratch

Confronto riproducibile di **GAN, VAE, diffusione e flow matching** su **MNIST, Fashion-MNIST e CIFAR-10**, in un unico branch `main`.

Le reti, gli obiettivi e i sampler sono implementati usando soltanto primitive PyTorch: nessun modello generativo preaddestrato, Diffusers, solver ODE esterno o libreria di metriche. Torchvision serve per dataset e salvataggio immagini. Il classificatore di valutazione è anch'esso addestrato da zero.

[Risultati completi su GPU](results/gpu/README.md): **GAN, VAE, DDPM e flow matching**, 30 epoche sull’intero split di training, tre seed indipendenti e 2.000 immagini generate per modello/dataset. Sono inclusi tutti i **9 training VAE**, pesi di inferenza, report e statistiche. I campioni CIFAR-10 mantengono artefatti e scarsa definizione: i risultati descrivono il budget e le architetture scelti.

[Risultati del confronto CPU completato](results/cpu/README.md): 36 training indipendenti, 15 epoche su 12.000 immagini per dataset. Questo budget produce ancora artefatti evidenti su CIFAR-10; il relativo valutatore ha accuratezza 51,07%. Il confronto esteso con intero training set usa `configs/gpu.yaml`.

## Installazione

Python 3.10+ e Git LFS per i checkpoint versionati. Per CPU:

```bash
python -m venv .venv
source .venv/bin/activate
pip install torch torchvision --index-url https://download.pytorch.org/whl/cpu
pip install -r requirements.txt
```

Per GPU installare prima la build PyTorch appropriata. `requirements-lock.txt` registra l'ambiente CPU usato per l'esecuzione locale; le versioni esatte richiedono una versione Python compatibile. I dataset vengono scaricati in `data/`, con verifica d'integrità Torchvision. Non occorrono API key o servizi di tracking.

## Eseguire il confronto

Budget CPU esplicito: 12.000 immagini di training, 2.000 di validation, 15 epoche, 3 seed indipendenti, 1.000 immagini generate per modello/dataset:

```bash
python benchmark.py --config configs/cpu.yaml --output runs/cpu --resume
```

Configurazione estesa: intero split di training, 30 epoche, 3 seed, 2.000 immagini generate:

```bash
python benchmark.py --config config.yaml --output runs/reference --resume
```

Il comando esegue i dataset in sequenza per contenere memoria e carico della macchina. È possibile eseguire dataset diversi in processi indipendenti; un lock impedisce scritture contemporanee sullo stesso esperimento/dataset. Per usare al massimo due dataset contemporaneamente aggiungere `--jobs 2` a `benchmark.py`; aumentare il parallelismo richiede più RAM. Per confrontare i tempi, rivalutare infine i tre dataset in sequenza, senza altri training attivi: `python benchmark.py --command evaluate --config configs/cpu.yaml --output runs/cpu`. `--device auto` usa CUDA quando presente, altrimenti CPU; `--threads 2` limita il parallelismo CPU. La configurazione estesa richiede sensibilmente più tempo e non implica automaticamente convergenza. Non usare lo stesso `--output` per configurazioni diverse.

Esperimento su due GPU distinte, con l’intero training set e cache in RAM:

```bash
python benchmark.py --jobs 2 --devices cuda:0 cuda:1 --datasets cifar10 mnist fashion \
  --config configs/gpu.yaml --output runs/gpu --cache-data --resume
```

La configurazione GPU usa larghezza 32, latente 64, 1.000 timestep di diffusione e 100 valutazioni della U-Net per entrambi i sampler iterativi.

Un singolo dataset o metodo:

```bash
python main.py benchmark --dataset fashion --model vae --config configs/cpu.yaml --output runs/vae
python main.py train --dataset mnist --config configs/cpu.yaml --output runs/mnist --resume
python main.py evaluate --dataset mnist --config configs/cpu.yaml --output runs/mnist
python main.py report --dataset mnist --config configs/cpu.yaml --output runs/mnist
```

Sono accettati anche i vecchi flag `--train --test --dm --mnist` (e `--gan`, `--vae`, `--fm`). Il nuovo entry point non carica automaticamente i vecchi checkpoint: appartengono ad architetture e protocolli differenti.

Generare nuove immagini senza scaricare i dataset (omettere `--class-id` per tutte le classi):

```bash
python sample.py --checkpoint results/gpu/mnist/seed_42/vae/model.pth \
  --class-id 3 --count 16 --seed 0 --output samples/vae_digit3.png
```

## Protocollo sperimentale

- Split deterministico 80/20 del training set ufficiale, con `split_seed=42`; test ufficiale separato. I limiti CPU selezionano un sottoinsieme dello split già mescolato. I sottoinsiemi limitati a 12.000/2.000 esempi vengono materializzati in RAM, preservando esattamente immagini, etichette e ordine, per evitare conversioni PIL a ogni epoca. Ogni metodo vede gli stessi esempi e lo stesso numero di epoche/batch; seed del training indipendenti.
- Dati in `[-1,1]`, risoluzione originale: 1×28×28 per MNIST/Fashion e 3×32×32 per CIFAR-10. Tutti i modelli sono condizionati sulla classe.
- Stesso Adam learning rate, budget in epoche e larghezza di base; non viene affermata parità del numero di parametri o dei FLOP. Il CSV riporta parametri e tempi. Diffusione e flow condividono esattamente la stessa U-Net.
- Ultimo checkpoint per tutte le famiglie: nessuna selezione sul test. Loss di validation diagnostica per VAE, diffusione e flow. Le loss delle quattro famiglie non sono confrontabili numericamente.
- Un classificatore per dataset, stesso per tutti i metodi e seed, usa Adam con learning rate `1e-3` e seed `31415`, viene addestrato sul solo training e scelto per accuratezza sulla validation. Viene poi congelato; la sua accuratezza sul test è dichiarata nel report. La variabilità del classificatore non è inclusa nelle deviazioni standard tra training generativi.
- Riferimento di test bilanciato per classe, identico per tutti i modelli; generazioni bilanciate allo stesso modo e con seed salvato. I campioni usati per le metriche vengono conservati integralmente, senza selezione manuale. La griglia mostra i primi 8 campioni per classe.
- Il test non viene usato per ottimizzare iperparametri. Un confronto serio di configurazioni ottimizzate richiede un budget di ricerca separato, comune ai quattro metodi.

## Modelli e obiettivi

| Metodo | Training | Campionamento |
|---|---|---|
| GAN condizionale | Loss logistica non saturante, un update D e uno G per batch | Un decoder da rumore normale e classe |
| VAE condizionale | ELBO: likelihood gaussiana a varianza 1 (costante additiva omessa) e KL analitica; reparametrizzazione | Decoder da prior normale e classe |
| Diffusione | DDPM, schedule coseno, regressione del rumore epsilon a timestep uniforme | DDIM deterministico, eta=0, 50 valutazioni della rete |
| Flow matching | Percorso lineare `x_t=(1-t)z+t*x`, regressione di velocità `x-z` | Heun, 25 passi e 50 valutazioni della rete |

`models/common.py` contiene decoder, encoder e U-Net residua condizionale con embedding di classe e tempo. `models/generative.py` contiene i quattro obiettivi e sampler. I parametri GAN includono anche il discriminatore; quelli VAE anche l'encoder.

## Metriche: cosa significano

`metrics.py` implementa direttamente:

- **Feature Fréchet distance (FD)**: distanza tra media/covarianza delle feature reali e generate; più bassa è meglio. Include intervallo bootstrap al 95% sui campioni. Ha bias a campione finito: è riportata anche una calibrazione su due insiemi reali disgiunti, entrambi bilanciati per classe e della stessa dimensione. `eval_samples` deve consentire entrambi gli insiemi nel test ufficiale.
- **Polynomial MMD**: stimatore unbiased del kernel cubico `(x·y/d+1)^3`, con media e dispersione su sottoinsiemi casuali. Può essere negativo a campione finito: non viene troncato. La dispersione su sottoinsiemi sovrapposti non rappresenta l'incertezza tra training.
- **Precision/recall delle distribuzioni**: manifold k-NN con `k=3` nello stesso spazio di feature, per distinguere qualità e copertura.
- **Accuratezza condizionale e per classe**, matrice di confusione fra classe richiesta e prevista, distribuzione delle classi previste, numero di classi previste presenti, throughput dopo warmup, numero di valutazioni della rete e tempo di training.

Le feature sono le 64 attivazioni del classificatore di dominio, scalate con la RMS comune del riferimento reale. **Questi valori non sono FID/KID Inception**, non sono confrontabili con punteggi pubblicati in quello spazio e vanno confrontati solo all'interno dello stesso dataset/esperimento. Un classificatore debole rende debole anche il giudizio: controllare sempre la sua accuratezza e le griglie, soprattutto su CIFAR-10.

I report aggregano media e deviazione standard su training indipendenti, senza mescolare dataset. I CI bootstrap dei campioni non sono CI tra training. Le statistiche dipendono dal numero di campioni, dal valutatore e dal budget dichiarato. Non usare L1/MSE fra immagini reali e generate non accoppiate: non è una reconstruction loss valida per questo confronto.

## Risultati e checkpoint

Ogni `runs/<esperimento>/<dataset>/` contiene:

```text
config.json / environment.json       configurazione risolta, versioni, device, comando, Git
reference.npz / real_vs_real.json    riferimento reale e calibrazione
seed_<seed>/<metodo>/last.pt         pesi, optimizer, RNG e progresso
seed_<seed>/<metodo>/history.json    loss e tempi per epoca
seed_<seed>/<metodo>/generated.npz   tutte le immagini, classi e feature generate
seed_<seed>/<metodo>/metrics.json    metriche e intervalli
seed_<seed>/<metodo>/samples.png     griglia classe × rumore
evaluator/                          classificatore, accuratezza e hash
REPORT.md / comparison.csv          report leggibile e righe per training
summary.json / comparison.png       aggregazione tra seed e grafico
```

`--resume` riprende dall'ultima epoca completata, ripristinando optimizer, RNG PyTorch e ordine del DataLoader. Un'interruzione a metà epoca richiede di ripetere solo quell'epoca. Non sovrascrive esperimenti di configurazione differente. Per cambiare budget, creare un nuovo esperimento; `train.fit` supporta l'estensione del numero di epoche quando usato direttamente. I tensori sono caricati con `weights_only=True`.

`runs/` e `data/` sono ignorati da Git: checkpoint e campioni completi rimangono sulla macchina di esecuzione. Gli artefatti compatti del benchmark completato possono essere esportati con `python export_results.py --source runs/cpu --destination results/cpu --include-weights`, senza includere le decine di migliaia di immagini o gli optimizer. `--include-weights` include i checkpoint leggeri `model.pth` per generare immagini con `sample.py`, più i valutatori `classifier.pth`; questi file sono tracciati con Git LFS. Omettere il flag per esportare soltanto report e statistiche.

Per controllare lo stato senza caricare i modelli:

```bash
python progress.py --source runs/cpu
```

## Codice e risultati storici

`main` integra la storia dei branch `Mattia` (GAN) e `claudio` (flow matching). Le architetture e i checkpoint preesistenti restano in `models/gan`, `models/flow_based`, `models/diffusion`, e le figure in `figures/`. Sono conservati come materiale storico; il benchmark controllato usa `models/generative.py`. Non mischiare i vecchi risultati con quelli nuovi: i vecchi training non hanno un protocollo e una provenienza sufficienti per lo stesso confronto.

## Verifica

```bash
python -m pytest -q
# Smoke end-to-end; non costituisce un risultato di qualità:
python main.py benchmark --dataset mnist --output runs/smoke --seeds 42 \
  --epochs 1 --evaluator-epochs 1 --train-limit 512 --val-limit 128 \
  --eval-samples 80 --metric-repeats 3 --diffusion-steps 10 --flow-steps 5 --width 8
```

I test verificano forme e gradienti per immagini grayscale/RGB, KL, integrazione del flow, metriche con risultati analitici e equivalenza esatta tra training continuo e ripreso per tutte e quattro le famiglie.

## Riferimenti

- [Generative Adversarial Nets](https://arxiv.org/abs/1406.2661)
- [Auto-Encoding Variational Bayes](https://arxiv.org/abs/1312.6114)
- [Denoising Diffusion Probabilistic Models](https://arxiv.org/abs/2006.11239) e [DDIM](https://arxiv.org/abs/2010.02502)
- [Flow Matching for Generative Modeling](https://arxiv.org/abs/2210.02747)
- [Demystifying MMD GANs](https://arxiv.org/abs/1801.01401)
- [Improved Precision and Recall](https://arxiv.org/abs/1904.06991)
