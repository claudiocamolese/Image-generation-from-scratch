# Generative comparison: fashion

30 epochs per method, batch size 128, seed [42, 43, 44].
Training images: full 80% training split; 2000 samples per model.

Evaluator accuracy on the official test set: 90.26%.
Real-vs-real calibration: feature FD = 0.042.

| Method | Seeds | Feature FD ↓ | Polynomial MMD ↓ | Conditional acc. % ↑ | Precision ↑ | Recall ↑ | img/s ↑ |
|---|---:|---:|---:|---:|---:|---:|---:|
| diffusion | 3 | 2.291 ± 0.995 | 0.193 ± 0.091 | 74.750 ± 3.859 | 0.694 ± 0.070 | 0.719 ± 0.047 | 224.283 ± 4.940 |
| flow | 3 | 0.613 ± 0.125 | 0.036 ± 0.010 | 86.217 ± 1.944 | 0.865 ± 0.012 | 0.798 ± 0.037 | 226.807 ± 9.714 |
| gan | 3 | 1.270 ± 0.178 | 0.066 ± 0.011 | 89.417 ± 3.564 | 0.902 ± 0.003 | 0.172 ± 0.063 | 65614.269 ± 16963.227 |
| vae | 3 | 1.712 ± 0.050 | 0.102 ± 0.007 | 81.950 ± 0.904 | 0.830 ± 0.007 | 0.258 ± 0.010 | 60692.182 ± 69.531 |

![Quality and generation cost](comparison.png)

![Feature-space precision and recall](quality_diversity.png)

## Interpretation and limitations

Distances use 64 features from a classifier trained from scratch on the training split, selected on validation and then frozen. These are not Inception FID/KID scores and cannot be compared with published scores in that feature space. All methods share the RMS feature scale of the real test reference. Sensitivity to semantic errors depends on the classifier: interpret scores alongside its accuracy and the sample grids.

FD measures differences in means and covariances; polynomial MMD uses the unbiased cubic-kernel estimator. Finite-sample MMD estimates can be negative. Precision/recall use k-NN manifolds (k=3) to assess quality and coverage in the same feature space.

The ± values are standard deviations across independent training runs, where available. FD bootstrap intervals in metrics.json describe image resampling, not variation across training runs. MMD subset standard deviations come from overlapping subsets and are not confidence intervals across training runs.

Training losses cannot be compared across model families. Unpaired real/generated images are not scored with reconstruction L1/MSE. Generation timings exclude warmup and include transferring samples to the CPU. GAN/VAE use one decoder pass; diffusion uses DDIM with eta=0, and flow uses Heun with two network evaluations per step.

This budget measures the chosen implementations and hyperparameters; it does not establish general superiority of a model family. A single seed or a few epochs provide a pilot experiment rather than a statistical conclusion. GAN parameter counts include the generator and discriminator; VAE counts include the encoder and decoder.

## Samples

Grid rows, from top to bottom: 0: T-shirt/top, 1: Trouser, 2: Pullover, 3: Dress, 4: Coat, 5: Sandal, 6: Shirt, 7: Sneaker, 8: Bag, 9: Ankle boot.

### diffusion, seed 42

![samples](seed_42/diffusion/samples.png)

### flow, seed 42

![samples](seed_42/flow/samples.png)

### gan, seed 42

![samples](seed_42/gan/samples.png)

### vae, seed 42

![samples](seed_42/vae/samples.png)

### diffusion, seed 43

![samples](seed_43/diffusion/samples.png)

### flow, seed 43

![samples](seed_43/flow/samples.png)

### gan, seed 43

![samples](seed_43/gan/samples.png)

### vae, seed 43

![samples](seed_43/vae/samples.png)

### diffusion, seed 44

![samples](seed_44/diffusion/samples.png)

### flow, seed 44

![samples](seed_44/flow/samples.png)

### gan, seed 44

![samples](seed_44/gan/samples.png)

### vae, seed 44

![samples](seed_44/vae/samples.png)
