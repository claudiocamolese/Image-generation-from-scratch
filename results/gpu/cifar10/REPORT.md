# Confronto generativo: cifar10

30 epoche per metodo, batch 128, seed [42, 43, 44].
Immagini di training: intero split 80%; 2000 campioni per modello.

Accuratezza del valutatore sul test ufficiale: 68.78%.
Calibrazione real-vs-real: feature FD = 0.101.

| Metodo | Seed | Feature FD ↓ | Polynomial MMD ↓ | Acc. cond. % ↑ | Precision ↑ | Recall ↑ | img/s ↑ |
|---|---:|---:|---:|---:|---:|---:|---:|
| diffusion | 3 | 3.568 ± 0.308 | 0.192 ± 0.024 | 30.200 ± 2.869 | 0.907 ± 0.017 | 0.512 ± 0.041 | 174.353 ± 4.007 |
| flow | 3 | 2.874 ± 1.033 | 0.202 ± 0.086 | 43.383 ± 2.124 | 0.907 ± 0.011 | 0.571 ± 0.021 | 171.902 ± 1.247 |
| gan | 3 | 6.373 ± 1.709 | 0.443 ± 0.146 | 34.367 ± 3.912 | 0.915 ± 0.006 | 0.139 ± 0.033 | 44873.699 ± 8164.411 |
| vae | 3 | 14.860 ± 0.207 | 1.115 ± 0.020 | 24.983 ± 0.416 | 0.880 ± 0.008 | 0.046 ± 0.006 | 50838.359 ± 33.445 |

![Confronto qualità e costo](comparison.png)

![Precision e recall nello spazio di feature](quality_diversity.png)

## Interpretazione e limiti

Le distanze sono calcolate nelle 64 feature di un classificatore addestrato da zero sul solo train, scelto sulla validation e poi congelato. Non sono FID/KID Inception e non vanno confrontate con valori pubblicati in quello spazio. La scala comune delle feature è la RMS del riferimento reale di test. La capacità di rilevare difetti semantici dipende dal classificatore: leggere i punteggi insieme alla sua accuratezza e alle griglie.

FD misura differenze tra media/covarianza; polynomial MMD usa lo stimatore unbiased con kernel cubico. Valori MMD negativi sono possibili a campione finito. Precision/recall usano manifold k-NN (k=3): qualità e copertura, nello stesso spazio di feature.

Le barre ± sono deviazioni standard tra training indipendenti, quando presenti. Gli intervalli bootstrap FD nei metrics.json descrivono il ricampionamento delle immagini, non la variabilità tra training. La std MMD deriva da sottoinsiemi sovrapposti e non è un intervallo di confidenza del training.

La loss di training non è confrontabile tra famiglie. Non usiamo L1/MSE tra immagini generate e immagini reali non accoppiate. I tempi escludono il warmup e includono il trasferimento dei campioni su CPU. GAN/VAE richiedono una passata del decoder; diffusione usa DDIM eta=0, flow usa Heun (due valutazioni per passo).

Questo budget misura le prestazioni delle implementazioni e degli iperparametri scelti; non stabilisce una superiorità generale delle famiglie. Un solo seed o poche epoche costituiscono un pilot, non una conclusione statistica. GAN include generatore e discriminatore nel conteggio dei parametri, VAE include encoder e decoder.

## Campioni

Righe delle griglie dall’alto: 0: airplane, 1: automobile, 2: bird, 3: cat, 4: deer, 5: dog, 6: frog, 7: horse, 8: ship, 9: truck.

### diffusion, seed 42

![campioni](seed_42/diffusion/samples.png)

### flow, seed 42

![campioni](seed_42/flow/samples.png)

### gan, seed 42

![campioni](seed_42/gan/samples.png)

### vae, seed 42

![campioni](seed_42/vae/samples.png)

### diffusion, seed 43

![campioni](seed_43/diffusion/samples.png)

### flow, seed 43

![campioni](seed_43/flow/samples.png)

### gan, seed 43

![campioni](seed_43/gan/samples.png)

### vae, seed 43

![campioni](seed_43/vae/samples.png)

### diffusion, seed 44

![campioni](seed_44/diffusion/samples.png)

### flow, seed 44

![campioni](seed_44/flow/samples.png)

### gan, seed 44

![campioni](seed_44/gan/samples.png)

### vae, seed 44

![campioni](seed_44/vae/samples.png)
