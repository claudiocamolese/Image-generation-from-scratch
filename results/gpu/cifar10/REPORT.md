# Generative comparison: cifar10

30 epochs per method, batch size 128, seed [42, 43, 44].
Training images: full 80% training split; 2000 samples per model.

Evaluator accuracy on the official test set: 68.78%.
Real-vs-real calibration: feature FD = 0.101.

| Method | Seeds | Feature FD ↓ | Polynomial MMD ↓ | Conditional acc. % ↑ | Precision ↑ | Recall ↑ | img/s ↑ |
|---|---:|---:|---:|---:|---:|---:|---:|
| diffusion | 3 | 3.568 ± 0.308 | 0.192 ± 0.024 | 30.200 ± 2.869 | 0.907 ± 0.017 | 0.512 ± 0.041 | 174.353 ± 4.007 |
| flow | 3 | 2.874 ± 1.033 | 0.202 ± 0.086 | 43.383 ± 2.124 | 0.907 ± 0.011 | 0.571 ± 0.021 | 171.902 ± 1.247 |
| gan | 3 | 6.373 ± 1.709 | 0.443 ± 0.146 | 34.367 ± 3.912 | 0.915 ± 0.006 | 0.139 ± 0.033 | 44873.699 ± 8164.411 |
| vae | 3 | 14.860 ± 0.207 | 1.115 ± 0.020 | 24.983 ± 0.416 | 0.880 ± 0.008 | 0.046 ± 0.006 | 50838.359 ± 33.445 |

![Quality and generation cost](comparison.png)

![Feature-space precision and recall](quality_diversity.png)

## Interpretation and limitations

Distances use 64 features from a classifier trained from scratch on the training split, selected on validation and then frozen. These are not Inception FID/KID scores and cannot be compared with published scores in that feature space. All methods share the RMS feature scale of the real test reference. Sensitivity to semantic errors depends on the classifier: interpret scores alongside its accuracy and the sample grids.

FD measures differences in means and covariances; polynomial MMD uses the unbiased cubic-kernel estimator. Finite-sample MMD estimates can be negative. Precision/recall use k-NN manifolds (k=3) to assess quality and coverage in the same feature space.

The ± values are standard deviations across independent training runs, where available. FD bootstrap intervals in metrics.json describe image resampling, not variation across training runs. MMD subset standard deviations come from overlapping subsets and are not confidence intervals across training runs.

Training losses cannot be compared across model families. Unpaired real/generated images are not scored with reconstruction L1/MSE. Generation timings exclude warmup and include transferring samples to the CPU. GAN/VAE use one decoder pass; diffusion uses DDIM with eta=0, and flow uses Heun with two network evaluations per step.

This budget measures the chosen implementations and hyperparameters; it does not establish general superiority of a model family. A single seed or a few epochs provide a pilot experiment rather than a statistical conclusion. GAN parameter counts include the generator and discriminator; VAE counts include the encoder and decoder.

## Samples

Grid rows, from top to bottom: 0: airplane, 1: automobile, 2: bird, 3: cat, 4: deer, 5: dog, 6: frog, 7: horse, 8: ship, 9: truck.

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
