# Confronto generativo: fashion

15 epoche per metodo, batch 128, seed [42, 43, 44].
Immagini di training: 12000; 1000 campioni per modello.

Accuratezza del valutatore sul test ufficiale: 79.32%.
Calibrazione real-vs-real: feature FD = 0.036.

| Metodo | Seed | Feature FD ↓ | Polynomial MMD ↓ | Acc. cond. % ↑ | Precision ↑ | Recall ↑ | img/s ↑ |
|---|---:|---:|---:|---:|---:|---:|---:|
| diffusion | 3 | 14.870 ± 1.803 | 0.992 ± 0.124 | 19.700 ± 1.153 | 0.617 ± 0.030 | 0.025 ± 0.013 | 36.398 ± 0.643 |
| flow | 3 | 1.124 ± 0.046 | 0.093 ± 0.009 | 73.067 ± 2.026 | 0.817 ± 0.002 | 0.574 ± 0.037 | 37.590 ± 0.533 |
| gan | 3 | 1.263 ± 0.533 | 0.045 ± 0.034 | 76.800 ± 0.624 | 0.794 ± 0.015 | 0.116 ± 0.043 | 8457.046 ± 2213.447 |
| vae | 3 | 3.164 ± 0.140 | 0.425 ± 0.023 | 69.533 ± 1.201 | 0.770 ± 0.017 | 0.136 ± 0.020 | 9748.973 ± 524.878 |

![Confronto qualità e costo](comparison.png)

![Precision e recall nello spazio di feature](quality_diversity.png)

## Interpretazione e limiti

Le distanze sono calcolate nelle 64 feature di un classificatore addestrato da zero sul solo train, scelto sulla validation e poi congelato. Non sono FID/KID Inception e non vanno confrontate con valori pubblicati in quello spazio. La scala comune delle feature è la RMS del riferimento reale di test. La capacità di rilevare difetti semantici dipende dal classificatore: leggere i punteggi insieme alla sua accuratezza e alle griglie.

FD misura differenze tra media/covarianza; polynomial MMD usa lo stimatore unbiased con kernel cubico. Valori MMD negativi sono possibili a campione finito. Precision/recall usano manifold k-NN (k=3): qualità e copertura, nello stesso spazio di feature.

Le barre ± sono deviazioni standard tra training indipendenti, quando presenti. Gli intervalli bootstrap FD nei metrics.json descrivono il ricampionamento delle immagini, non la variabilità tra training. La std MMD deriva da sottoinsiemi sovrapposti e non è un intervallo di confidenza del training.

La loss di training non è confrontabile tra famiglie. Non usiamo L1/MSE tra immagini generate e immagini reali non accoppiate. I tempi escludono il warmup e includono il trasferimento dei campioni su CPU. GAN/VAE richiedono una passata del decoder; diffusione usa DDIM eta=0, flow usa Heun (due valutazioni per passo).

Questo budget misura le prestazioni delle implementazioni e degli iperparametri scelti; non stabilisce una superiorità generale delle famiglie. Un solo seed o poche epoche costituiscono un pilot, non una conclusione statistica. GAN include generatore e discriminatore nel conteggio dei parametri, VAE include encoder e decoder.

## Campioni

Righe delle griglie dall’alto: 0: T-shirt/top, 1: Trouser, 2: Pullover, 3: Dress, 4: Coat, 5: Sandal, 6: Shirt, 7: Sneaker, 8: Bag, 9: Ankle boot.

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
