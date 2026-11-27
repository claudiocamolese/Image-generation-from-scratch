# Generative comparison: mnist

30 epochs per method, batch size 128, seed [42, 43, 44].
Training images: full 80% training split; 2000 samples per model.

Evaluator accuracy on the official test set: 99.07%.
Real-vs-real calibration: feature FD = 0.047.

| Method | Seeds | Feature FD ↓ | Polynomial MMD ↓ | Conditional acc. % ↑ | Precision ↑ | Recall ↑ | img/s ↑ |
|---|---:|---:|---:|---:|---:|---:|---:|
| diffusion | 3 | 1.263 ± 0.131 | 0.097 ± 0.011 | 84.833 ± 0.952 | 0.675 ± 0.016 | 0.879 ± 0.013 | 222.322 ± 7.569 |
| flow | 3 | 0.315 ± 0.140 | 0.021 ± 0.016 | 95.833 ± 0.104 | 0.815 ± 0.027 | 0.858 ± 0.030 | 223.377 ± 12.073 |
| gan | 3 | 0.240 ± 0.025 | 0.008 ± 0.002 | 99.000 ± 0.229 | 0.869 ± 0.026 | 0.752 ± 0.035 | 65095.855 ± 17198.160 |
| vae | 3 | 3.048 ± 0.066 | 0.328 ± 0.008 | 98.117 ± 0.601 | 0.875 ± 0.005 | 0.372 ± 0.025 | 60533.742 ± 64.296 |

![Quality and generation cost](comparison.png)

![Feature-space precision and recall](quality_diversity.png)

## Interpretation and limitations

Distances use 64 features from a classifier trained from scratch on the training split, selected on validation and then frozen. These are not Inception FID/KID scores and cannot be compared with published scores in that feature space. All methods share the RMS feature scale of the real test reference. Sensitivity to semantic errors depends on the classifier: interpret scores alongside its accuracy and the sample grids.

FD measures differences in means and covariances; polynomial MMD uses the unbiased cubic-kernel estimator. Finite-sample MMD estimates can be negative. Precision/recall use k-NN manifolds (k=3) to assess quality and coverage in the same feature space.

The ± values are standard deviations across independent training runs, where available. FD bootstrap intervals in metrics.json describe image resampling, not variation across training runs. MMD subset standard deviations come from overlapping subsets and are not confidence intervals across training runs.

Training losses cannot be compared across model families. Unpaired real/generated images are not scored with reconstruction L1/MSE. Generation timings exclude warmup and include transferring samples to the CPU. GAN/VAE use one decoder pass; diffusion uses DDIM with eta=0, and flow uses Heun with two network evaluations per step.

This budget measures the chosen implementations and hyperparameters; it does not establish general superiority of a model family. A single seed or a few epochs provide a pilot experiment rather than a statistical conclusion. GAN parameter counts include the generator and discriminator; VAE counts include the encoder and decoder.

## Samples

Grid rows, from top to bottom: 0: 0 - zero, 1: 1 - one, 2: 2 - two, 3: 3 - three, 4: 4 - four, 5: 5 - five, 6: 6 - six, 7: 7 - seven, 8: 8 - eight, 9: 9 - nine.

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
