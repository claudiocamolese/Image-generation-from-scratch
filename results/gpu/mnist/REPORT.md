# Confronto generativo: mnist

30 epoche per metodo, batch 128, seed [42, 43, 44].
Immagini di training: intero split 80%; 2000 campioni per modello.

Accuratezza del valutatore sul test ufficiale: 99.07%.
Calibrazione real-vs-real: feature FD = 0.047.

| Metodo | Seed | Feature FD ↓ | Polynomial MMD ↓ | Acc. cond. % ↑ | Precision ↑ | Recall ↑ | img/s ↑ |
|---|---:|---:|---:|---:|---:|---:|---:|
| diffusion | 3 | 1.263 ± 0.131 | 0.097 ± 0.011 | 84.833 ± 0.952 | 0.675 ± 0.016 | 0.879 ± 0.013 | 222.322 ± 7.569 |
| flow | 3 | 0.315 ± 0.140 | 0.021 ± 0.016 | 95.833 ± 0.104 | 0.815 ± 0.027 | 0.858 ± 0.030 | 223.377 ± 12.073 |
| gan | 3 | 0.240 ± 0.025 | 0.008 ± 0.002 | 99.000 ± 0.229 | 0.869 ± 0.026 | 0.752 ± 0.035 | 65095.855 ± 17198.160 |
| vae | 3 | 3.048 ± 0.066 | 0.328 ± 0.008 | 98.117 ± 0.601 | 0.875 ± 0.005 | 0.372 ± 0.025 | 60533.742 ± 64.296 |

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
