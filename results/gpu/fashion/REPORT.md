# Confronto generativo: fashion

30 epoche per metodo, batch 128, seed [42, 43, 44].
Immagini di training: intero split 80%; 2000 campioni per modello.

Accuratezza del valutatore sul test ufficiale: 90.26%.
Calibrazione real-vs-real: feature FD = 0.042.

| Metodo | Seed | Feature FD ↓ | Polynomial MMD ↓ | Acc. cond. % ↑ | Precision ↑ | Recall ↑ | img/s ↑ |
|---|---:|---:|---:|---:|---:|---:|---:|
| diffusion | 3 | 2.291 ± 0.995 | 0.193 ± 0.091 | 74.750 ± 3.859 | 0.694 ± 0.070 | 0.719 ± 0.047 | 224.283 ± 4.940 |
| flow | 3 | 0.613 ± 0.125 | 0.036 ± 0.010 | 86.217 ± 1.944 | 0.865 ± 0.012 | 0.798 ± 0.037 | 226.807 ± 9.714 |
| gan | 3 | 1.270 ± 0.178 | 0.066 ± 0.011 | 89.417 ± 3.564 | 0.902 ± 0.003 | 0.172 ± 0.063 | 65614.269 ± 16963.227 |
| vae | 3 | 1.712 ± 0.050 | 0.102 ± 0.007 | 81.950 ± 0.904 | 0.830 ± 0.007 | 0.258 ± 0.010 | 60692.182 ± 69.531 |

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
