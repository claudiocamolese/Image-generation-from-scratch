# Confronto generativo: mnist

15 epoche per metodo, batch 128, seed [42, 43, 44].
Immagini di training: 12000; 1000 campioni per modello.

Accuratezza del valutatore sul test ufficiale: 96.81%.
Calibrazione real-vs-real: feature FD = 0.055.

| Metodo | Seed | Feature FD ↓ | Polynomial MMD ↓ | Acc. cond. % ↑ | Precision ↑ | Recall ↑ | img/s ↑ |
|---|---:|---:|---:|---:|---:|---:|---:|
| diffusion | 3 | 5.621 ± 1.841 | 0.406 ± 0.201 | 12.933 ± 1.193 | 0.599 ± 0.030 | 0.175 ± 0.102 | 36.855 ± 1.122 |
| flow | 3 | 4.534 ± 0.286 | 0.662 ± 0.033 | 49.100 ± 3.517 | 0.774 ± 0.006 | 0.633 ± 0.031 | 36.253 ± 0.549 |
| gan | 3 | 3.006 ± 1.226 | 0.215 ± 0.116 | 69.933 ± 7.988 | 0.746 ± 0.049 | 0.064 ± 0.061 | 8608.008 ± 1185.542 |
| vae | 3 | 11.934 ± 0.349 | 1.648 ± 0.053 | 65.433 ± 1.361 | 0.720 ± 0.004 | 0.230 ± 0.033 | 10259.787 ± 925.252 |

![Confronto qualità e costo](comparison.png)

![Precision e recall nello spazio di feature](quality_diversity.png)

## Interpretazione e limiti

Le distanze sono calcolate nelle 64 feature di un classificatore addestrato da zero sul solo train, scelto sulla validation e poi congelato. Non sono FID/KID Inception e non vanno confrontate con valori pubblicati in quello spazio. La scala comune delle feature è la RMS del riferimento reale di test. La capacità di rilevare difetti semantici dipende dal classificatore: leggere i punteggi insieme alla sua accuratezza e alle griglie.

FD misura differenze tra media/covarianza; polynomial MMD usa lo stimatore unbiased con kernel cubico. Valori MMD negativi sono possibili a campione finito. Precision/recall usano manifold k-NN (k=3): qualità e copertura, nello stesso spazio di feature.

Le barre ± sono deviazioni standard tra training indipendenti, quando presenti. Gli intervalli bootstrap FD nei metrics.json descrivono il ricampionamento delle immagini, non la variabilità tra training. La std MMD deriva da sottoinsiemi sovrapposti e non è un intervallo di confidenza del training.

La loss di training non è confrontabile tra famiglie. Non usiamo L1/MSE tra immagini generate e immagini reali non accoppiate. I tempi escludono il warmup e includono il trasferimento dei campioni su CPU. GAN/VAE richiedono una passata del decoder; diffusione usa DDIM eta=0, flow usa Heun (due valutazioni per passo).

Questo budget misura le prestazioni delle implementazioni e degli iperparametri scelti; non stabilisce una superiorità generale delle famiglie. Un solo seed o poche epoche costituiscono un pilot, non una conclusione statistica. GAN include generatore e discriminatore nel conteggio dei parametri, VAE include encoder e decoder.

## Campioni

Righe delle griglie dall’alto: 0: 0 - zero, 1: 1 - one, 2: 2 - two, 3: 3 - three, 4: 4 - four, 5: 5 - five, 6: 6 - six, 7: 7 - seven, 8: 8 - eight, 9: 9 - nine.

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
