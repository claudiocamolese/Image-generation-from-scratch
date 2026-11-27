# Experimental protocol and reproducibility

The completed benchmark uses `configs/gpu.yaml`: four methods, three datasets, seeds 42/43/44 and 30 epochs per run.

## Protocol

- Deterministic 80/20 split of the official training set, with `split_seed=42`; the official test set stays separate. Training uses 48,000 images for MNIST/Fashion-MNIST and 40,000 for CIFAR-10. Every method sees the same examples and number of epochs/batches, with independent training seeds.
- Inputs are in `[-1,1]`, at native resolution: 1×28×28 for MNIST/Fashion-MNIST and 3×32×32 for CIFAR-10. All models are class-conditional.
- Adam learning rate `2e-4`, base width 32 and latent dimension 64. Equal epochs and width do not imply equal parameter counts or FLOPs; the CSV records parameters and times. Diffusion and flow share the same U-Net.
- The final checkpoint is used for every family, without selection on the test set. Validation losses are diagnostic for VAE, diffusion and flow. Loss values cannot be compared across model families.
- One classifier per dataset is shared by all methods and seeds. It uses Adam at `1e-3`, seed `31415` and up to 20 epochs, with selection by validation accuracy, then stays frozen. Its official test accuracy is reported. Evaluator variability is not included in standard deviations across generative training runs.
- A class-balanced reference of 2,000 test images is shared across models. A second, disjoint balanced set of 2,000 real images provides calibration. Generated sets also contain 2,000 balanced samples, with saved seeds. All evaluation samples are retained without manual selection; grids show the first eight samples per class.
- The test set is not used for hyperparameter optimization. Comparing tuned configurations would require a separate, shared search budget.

## Models and objectives

| Method | Training | Sampling |
|---|---|---|
| Conditional GAN | Non-saturating logistic loss; one discriminator and one generator update per batch | One decoder pass from normal noise and a class label |
| Conditional VAE | ELBO: unit-variance Gaussian likelihood (additive constant omitted), analytic KL and reparameterization | Decoder from the normal prior and a class label |
| Diffusion | DDPM, 1,000-step cosine schedule, epsilon regression at uniformly sampled timesteps | Deterministic DDIM, eta=0, 100 network evaluations |
| Flow matching | Linear path `x_t=(1-t)z+t*x`, velocity regression against `x-z` | Heun, 50 steps and 100 network evaluations |

`models/common.py` defines the decoder, encoder and residual conditional U-Net with class/time embeddings. `models/generative.py` implements the four objectives and samplers. GAN parameter counts include the discriminator; VAE counts include the encoder.

## Metrics and interpretation

`metrics.py` implements:

- **Feature Fréchet distance (FD)** between real/generated feature means and covariances; lower is better. A 95% bootstrap interval describes image resampling. The estimator has finite-sample bias, so reports include real-vs-real calibration on equally sized disjoint sets.
- **Polynomial MMD**, using the unbiased cubic-kernel estimator `(x·y/d+1)^3`, with mean and dispersion across random subsets. Finite-sample estimates can be negative and are not clipped. Dispersion across overlapping subsets does not measure uncertainty across training runs.
- **Distribution precision/recall**, using k-NN manifolds with `k=3` in the same feature space to assess quality and coverage.
- **Conditional and per-class accuracy**, requested/predicted class confusion matrices, predicted class counts, generation throughput after warmup, network evaluations and training time. Generation timing includes transferring samples to the CPU.

The features are 64 activations from the domain classifier, normalized by the shared RMS scale of the real reference. **These are not Inception FID/KID scores** and cannot be compared with published scores in that feature space. Compare only within the same dataset and experiment. A weak evaluator limits the interpretation: inspect its accuracy and sample grids, especially on CIFAR-10.

Reports aggregate means and standard deviations across independent training runs. Image bootstrap intervals are not confidence intervals across training runs. Scores depend on the sample count, evaluator and declared budget. Unpaired real/generated images are not scored with reconstruction L1/MSE.

## Outputs and checkpoints

Each `runs/<experiment>/<dataset>/` contains:

```text
config.json / environment.json       resolved settings, versions, device, command, Git
reference.npz / real_vs_real.json    real reference and calibration
seed_<seed>/<method>/last.pt         weights, optimizer, RNG states and progress
seed_<seed>/<method>/history.json    losses and times per epoch
seed_<seed>/<method>/generated.npz   generated images, labels and features
seed_<seed>/<method>/metrics.json    metrics and intervals
seed_<seed>/<method>/samples.png     class × noise grid
evaluator/                          classifier, accuracy and hashes
REPORT.md / comparison.csv          readable report and per-run rows
summary.json / comparison.png       aggregation across seeds and chart
```

`--resume` continues from the last completed epoch, restoring optimizer state, PyTorch RNG states and DataLoader order. An interruption within an epoch requires repeating that epoch. Configuration mismatches are rejected. Use a new experiment directory to change the CLI training budget; `train.fit` also supports extending epochs directly. Checkpoints load with `weights_only=True`.

`runs/` and `data/` are ignored by Git; full checkpoints and samples remain on the execution machine. Export compact artifacts with:

```bash
python export_results.py --source runs/gpu --destination results/gpu --include-weights
```

This includes inference `model.pth` files for `sample.py` and evaluator `classifier.pth` files, tracked with Git LFS, without full optimizer states or generated-image arrays. Omit `--include-weights` to refresh reports and statistics without exporting weights. Hash manifests link exported weights to their training checkpoints. `results/gpu/requirements-gpu-lock.txt` and `hardware.csv` record the training environment.

Inspect progress without loading models:

```bash
python progress.py --source runs/gpu
```

## References

- [Generative Adversarial Nets](https://arxiv.org/abs/1406.2661)
- [Auto-Encoding Variational Bayes](https://arxiv.org/abs/1312.6114)
- [Denoising Diffusion Probabilistic Models](https://arxiv.org/abs/2006.11239) and [DDIM](https://arxiv.org/abs/2010.02502)
- [Flow Matching for Generative Modeling](https://arxiv.org/abs/2210.02747)
- [Demystifying MMD GANs](https://arxiv.org/abs/1801.01401)
- [Improved Precision and Recall](https://arxiv.org/abs/1904.06991)
