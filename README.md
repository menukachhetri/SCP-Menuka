# Conditional GAN (cGAN) on CIFAR-10 — Scientific Programming Project

TU Bergakademie Freiberg · Praktikum Wissenschaftliches Rechnen · WS 2025/26

This repository implements, trains, improves, and evaluates a **Conditional
Generative Adversarial Network** for class-conditional image generation on
**CIFAR-10** (32x32 RGB, 10 classes).

> **STATUS:** Baseline and controlled improved models have each completed 100
> epochs. Training diagnostics, direct sample comparisons, matched FID/KID
> evaluation, and classifier-based conditional label evaluation are complete.
> Latent interpolation and class-variation grids are implemented; run
> `cluster/teachingq_latent_space.pbs` to produce them from the final
> checkpoints. All reproducible results are versioned under `results/`.

## Project contributor

- **[Hussnain Raza (@hussnain-raza-dr)](https://github.com/hussnain-raza-dr)**
  — primary contributor, credited with **100% of the software implementation
  and technical project work**.

---

## ⚠️ Assignment inconsistency (documented on purpose)

The official assignment PDF is internally inconsistent about the dataset:

| Where in the PDF | Says |
| --- | --- |
| Project Overview | "Tiny ImageNet dataset" |
| Dataset section | **CIFAR-10** (explicit code: `datasets.CIFAR10`) |
| Baseline architecture | Generator outputs **32x32x3** — matches CIFAR-10 |
| Example config snippet | `num_classes: 15`, `image_size: 64` — matches *neither* CIFAR-10 nor the 32x32 architecture |

**Decision (until the instructor clarifies):** follow the *detailed* CIFAR-10
specification, because it is stated explicitly, backed by runnable code, and
consistent with the 32x32 baseline architecture. That means:

- dataset = CIFAR-10
- `num_classes = 10`
- `image_size = 32`
- generator channel plan `256 -> 128 -> 64 -> 3` (from the architecture section,
  not the `[512,256,128,64]` example snippet, which belongs to a 64x64 pipeline)

If the instructor says "use Tiny ImageNet / 64x64 / 15 classes", only the config
files need to change — the code is written to read those numbers from YAML.

---

## Repository layout

```
project/
├── README.md                 # this file
├── requirements.txt          # pinned versions (fill with `pip freeze` at the end)
├── .gitignore
├── config/
│   ├── baseline_config.yaml  # official baseline hyperparameters
│   └── improved_config.yaml  # your improved-model config
├── data/
│   └── dataloader.py         # CIFAR-10 loading, normalization, augmentation   [Phase 3]
├── models/
│   ├── generator.py          # baseline + improved generators                  [Phase 4/6/11]
│   ├── discriminator.py      # baseline + improved discriminators              [Phase 5/6/11]
│   └── cgan.py               # ties G+D together, sampling helpers             [Phase 6]
├── training/
│   ├── train.py              # CLI training loop, checkpoints, logging         [Phase 6/8]
│   └── losses.py             # BCE / (later) WGAN-GP, LSGAN                     [Phase 6/11]
├── evaluation/
│   ├── evaluate.py           # sample generation, metrics                      [Phase 9/14]
│   ├── latent_space.py       # latent interpolation + class-variation grids    [Phase 9]
│   └── visualize.py          # loss curves, sample-progression grids           [Phase 9]
├── utils/
│   └── seed.py               # global seed / determinism                       [done]
├── checkpoints/              # saved weights (git-ignored)
└── results/                  # generated images, plots, logs (git-ignored)
```

## Setup

```bash
python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

## Training usage

```bash
# train baseline
python -m training.train --config config/baseline_config.yaml

# train improved projection-discriminator experiment
python -m training.train --config config/improved_config.yaml

# resume an interrupted baseline run
python -m training.train --config config/baseline_config.yaml \
  --resume checkpoints/baseline/latest.pt

# generate samples / plots
python -m evaluation.evaluate --config config/baseline_config.yaml \
  --checkpoint checkpoints/baseline/final.pt
```

## Reproducibility

All randomness is seeded via `utils/seed.py`. Every hyperparameter lives in a
YAML config, never hard-coded, so a run is fully described by
`(config file, seed, code commit hash)`.

## Hardware / runtime

To be measured on the TU Freiberg cluster (Phase 1 + Phase 8). Do not run heavy
training on the login node.

## TU Freiberg Python environment

The cluster has no PyTorch module. This project therefore uses the available
Python 3.11.7 module, the CUDA 11.8 module, and a project-local `.venv`. CUDA
11.8 is selected for compatibility with the cluster's GPU nodes.

Create or update the environment once on the login node:

```bash
cd "$HOME/projects/SCP-Menuka"
bash cluster/setup_environment.sh
```

The setup installs the pinned CUDA 11.8 builds of PyTorch 2.7.1 and
torchvision 0.22.1, followed by the remaining packages in `requirements.txt`.
The login node normally has no visible GPU, so CUDA must be verified through
the PBS diagnostic job below.

## CIFAR-10 data check

The Phase 3 data pipeline downloads CIFAR-10, creates reproducible train/test
loaders, maps RGB tensors from `[0, 1]` to `[-1, 1]`, and optionally applies a
horizontal flip to real training images only. On the cluster, the dataset is
stored under `$SCRATCH/cgan-cifar10` rather than inside the Git repository.

Submit the short CPU data check:

```bash
qsub cluster/teachingq_data_check.pbs
qstat -u "$USER"
```

After it finishes, inspect `cgan_data_check.out` and
`cgan_data_check.err`. A denormalized real-image grid is saved as
`results/data_check/real_cifar10_samples.png`.

## Conditional Generator check

The baseline Generator concatenates each noise vector with a learned class
embedding and applies the assignment's required shape progression:

| Operation | Tensor shape |
| --- | --- |
| Noise and label embedding | `[B,100] + [B,50] -> [B,150]` |
| Linear projection and reshape | `[B,256,4,4]` |
| Transposed convolution + BatchNorm + ReLU | `[B,128,8,8]` |
| Transposed convolution + BatchNorm + ReLU | `[B,64,16,16]` |
| Transposed convolution + Tanh | `[B,3,32,32]` |

Submit the short GPU forward/backward check:

```bash
qsub cluster/teachingq_generator_check.pbs
qstat -u "$USER"
```

The check validates output shape and range, finite gradients, and that changing
the class label changes the output. It also saves
`results/generator_check/untrained_generator_samples.png`. These samples are
expected to look like noise because the Generator has not been trained yet.

## Conditional Discriminator check

The baseline Discriminator follows the reverse spatial progression:

| Operation | Tensor shape |
| --- | --- |
| Input RGB images | `[B,3,32,32]` |
| Convolution + LeakyReLU | `[B,64,16,16]` |
| Convolution + BatchNorm + LeakyReLU | `[B,128,8,8]` |
| Convolution + BatchNorm + LeakyReLU | `[B,256,4,4]` |
| Flatten + label embedding | `[B,4096] + [B,50] -> [B,4146]` |
| Linear + Sigmoid | `[B,1]` probability |

Submit the integrated real/fake forward/backward check:

```bash
qsub cluster/teachingq_discriminator_check.pbs
qstat -u "$USER"
```

The check reads one real CIFAR-10 batch, creates a detached fake batch with the
Generator, verifies both probability tensors, computes the baseline binary
cross-entropy test loss, and confirms finite Discriminator gradients. It does
not update model weights or train either network.

## One-step cGAN training check

The baseline adversarial objectives are

`L_D = BCE(D(x,y), 1) + BCE(D(G(z,y),y), 0)`

and the non-saturating Generator objective is

`L_G = BCE(D(G(z,y),y), 1)`.

The Discriminator update receives detached fake images, so it cannot modify the
Generator. During the Generator update, Discriminator parameters are frozen so
gradients flow through its operations to the generated images without changing
the Discriminator itself.

Submit the one-step GPU integration check:

```bash
qsub cluster/teachingq_training_step_check.pbs
qstat -u "$USER"
```

The check performs exactly one Adam update for each network using the baseline
learning rates, beta values, and 1:1 ratio. It verifies finite losses and
gradients, non-zero parameter updates, and zero Discriminator parameter drift
during the Generator-only update. A diagnostic grid is saved at
`results/training_step/one_step_samples.png`; it should still look like noise
after only one optimization step.

## Multi-epoch trainer smoke test

The full trainer records epoch metrics in both CSV and JSON, writes a resolved
configuration, creates fixed-noise sample grids, and atomically saves latest,
periodic, and final checkpoints. A checkpoint contains both networks, both Adam
optimizers, training history, fixed samples, and random-number-generator states.

Before a long run, submit the bounded smoke job:

```bash
qsub cluster/teachingq_smoke_train.pbs
qstat -u "$USER"
```

It trains two epochs with 20 batches per epoch and then launches a new Python
process that resumes `latest.pt` for a third epoch with five batches. Each PBS
job writes to unique `results/smoke_<job-id>/` and
`checkpoints/smoke_<job-id>/` directories. Its final line must be
`Smoke training and resume checks: PASSED` before starting the 100-epoch
baseline.

## Baseline comparison plots

After baseline training, create report- and presentation-ready plots with a
short CPU job:

```bash
qsub cluster/teachingq_baseline_plots.pbs
qstat -u "$USER"
```

The job reads the complete epoch history and the identical fixed-noise grids
saved during training. It writes high-resolution PNG and vector PDF versions of:

- `baseline_loss_curves`
- `baseline_discriminator_probabilities`
- `baseline_training_summary`
- `baseline_sample_progression` for epochs 1, 25, 50, 75, and 100

All outputs are stored under `results/baseline/plots/`. The small report plots
and `history.csv` may be versioned; checkpoints and per-epoch sample grids stay
ignored by Git.

## Improved projection Discriminator

The first controlled improvement targets the weak class conditioning visible in
the baseline samples. Instead of concatenating a 50-dimensional label embedding
only at the final classifier, the improved Discriminator computes

`logit(x, y) = u(h(x)) + <v_y, h(x)>`,

where `h(x)` is the globally pooled convolutional feature vector, `u` is the
unconditional real/fake head, and `v_y` is the learned embedding for class `y`.
The Generator, BCE objective, optimizer settings, data pipeline, random seed,
batch size, and 100-epoch schedule remain identical to the baseline. This keeps
the experiment attributable to one changed factor.

Before the full improved run, submit its independent GPU smoke test:

```bash
qsub cluster/teachingq_improved_smoke.pbs
qstat -u "$USER"
```

The job validates projection conditioning on real and generated CIFAR-10
images, performs one complete optimization step, trains two bounded epochs, and
resumes in a new process for epoch three. Do not submit the full improved job
unless the output ends with:

```text
Improved projection-cGAN smoke and resume checks: PASSED
```

The smoke test and separate 100-epoch improved run have passed on the teaching
cluster. The final checkpoint is stored at `checkpoints/improved/final.pt`, and
the epoch-level measurements are stored at `results/improved/history.csv`.

## Improved and direct comparison plots

After both 100-epoch runs, submit the short CPU-only comparison job:

```bash
qsub cluster/teachingq_compare_models.pbs
qstat -u "$USER"
```

It first creates the improved experiment's loss, probability, training-summary,
and fixed-noise progression plots under `results/improved/plots/`. It then
creates direct baseline-versus-improved artifacts under `results/comparison/`:

- smoothed Generator and Discriminator loss comparisons;
- smoothed `D(real)` and `D(fake)` comparisons;
- final-20-epoch loss and probability summaries;
- side-by-side class-balanced sample progressions at epochs 1, 25, 50, 75,
  and 100; and
- `baseline_vs_improved_summary.csv` containing raw final, tail-average,
  duration, batch-count, and minimum-loss measurements for both experiments.

The sample figure compares class-balanced grids. Each experiment keeps its own
fixed latent grid constant across epochs; it does not claim that the two runs
share identical latent vectors. Training loss is diagnostic and is not treated
as a stand-alone image-quality metric.

## FID/KID image-quality evaluation

Install the image-metric dependency and cache the Inception weights on the
login node before submitting the GPU job:

```bash
bash cluster/setup_environment.sh
```

Then submit the matched evaluation:

```bash
FID_JOB=$(qsub cluster/teachingq_fid_kid.pbs)
echo "$FID_JOB"
qstat "$FID_JOB"
tail -F "logs/cgan_fid_kid_${FID_JOB}.out"
```

The protocol compares 10,000 class-balanced generated images from each final
checkpoint against all 10,000 CIFAR-10 test images. Both generators receive
the identical label order and latent-noise sequence (seed 42). The job computes
2048-dimensional Inception features once per image, reports FID and KID (100
subsets of 1,000), and writes:

- `results/evaluation/fid_kid_results.csv`
- `results/evaluation/fid_kid_results.json` with the full protocol and versions
- `results/evaluation/baseline_vs_improved_fid_kid.png`
- `results/evaluation/baseline_vs_improved_fid_kid.pdf`

Lower FID and KID indicate a closer generated-image distribution under this
fixed protocol. These unconditional distribution metrics do not by themselves
measure whether every generated image matches its requested class label.

The completed run produced FID 36.6484 and KID 0.023617 for the baseline,
compared with FID 33.7851 and KID 0.020316 for the projection-conditioned
model. Under the fixed protocol, the improved model reduced FID by 7.8% and
KID by 14.0%.

## Conditional label-consistency evaluation

Label consistency is measured with a dedicated CIFAR-10 ResNet-18 classifier.
The classifier uses a deterministic stratified split of the original training
set: 45,000 images for training and 5,000 for validation. The validation split
selects the checkpoint; the untouched 10,000-image test set is used once for
the final classifier-quality check. At least 85% test accuracy is required.

First train and validate the classifier:

```bash
CLASSIFIER_JOB=$(qsub cluster/teachingq_classifier.pbs)
echo "$CLASSIFIER_JOB"
qstat "$CLASSIFIER_JOB"
tail -F "logs/cgan_classifier_${CLASSIFIER_JOB}.out"
```

Only after its output ends with `CIFAR-10 label-evaluation classifier: PASSED`,
submit the generated-image label check:

```bash
LABEL_JOB=$(qsub cluster/teachingq_label_consistency.pbs)
echo "$LABEL_JOB"
qstat "$LABEL_JOB"
tail -F "logs/cgan_label_check_${LABEL_JOB}.out"
```

The second job gives both generators the same 10,000 class-balanced labels and
latent vectors. It reports overall and per-class requested-label accuracy,
requested-label confidence, predicted-label confidence, and normalized
confusion matrices. Outputs are stored under `results/evaluation/`:

- `label_consistency_summary.csv`
- `label_consistency_per_class.csv`
- `label_consistency_results.json`
- `baseline_vs_improved_label_consistency.{png,pdf}`
- `label_consistency_confusion_matrices.{png,pdf}`

This is a classifier-based proxy for conditional fidelity, not a replacement
for human semantic assessment. The classifier checkpoint remains ignored by
Git because it is a large derived artifact; its SHA-256 and measured test
accuracy are recorded with the evaluation results.

## Latent interpolation and class variation

Two qualitative grids show how the final Generators use their two inputs.
Both models receive identical latent vectors and labels (seed 42), so each
figure is a paired, side-by-side comparison:

- **`latent_interpolation`** — one row per class. The label stays fixed while
  the latent vector moves from a start vector `z_a` to an end vector `z_b` in
  10 steps (`α = 0 … 1`). Smooth changes along a row indicate a continuous
  latent space; sudden jumps point to disconnected modes.
- **`class_variation`** — one row per fixed latent vector (`z1 … z8`), one
  column per CIFAR-10 class. Only the label changes along a row, so the
  object category should change while attributes such as colour, pose, and
  background stay similar.

The job needs only the two final checkpoints and runs on CPU in a few
minutes:

```bash
LATENT_JOB=$(qsub cluster/teachingq_latent_space.pbs)
echo "$LATENT_JOB"
qstat "$LATENT_JOB"
tail -F "logs/cgan_latent_space_${LATENT_JOB}.out"
```

The output must end with `Latent-space artifact checks: PASSED`. Outputs are
stored under `results/evaluation/`:

- `latent_interpolation.{png,pdf}`
- `class_variation.{png,pdf}`
- `latent_space_results.json` with the protocol, checkpoint SHA-256 hashes, and
  mean/max adjacent-frame L1 distances along each interpolation path

The default is linear interpolation. With a 100-dimensional Gaussian latent,
the linear midpoint has only about 70% of a typical sample's norm; add
`--interpolation-method slerp` to the job's Python command to keep
intermediate vectors at a typical norm instead.

## TU Freiberg PBS diagnostic job

The first cluster job is a short environment check for the `teachingq` queue.
It requests one GPU for ten minutes and reports the compute node, loaded
modules, Python version, GPU information, PyTorch/CUDA status, and repository
syntax. It does **not** start GAN training while the implementation is still a
scaffold.

On the cluster login node:

```bash
cd "$HOME/projects/SCP-Menuka"
git pull --ff-only
qsub cluster/teachingq_gpu_check.pbs
qstat -u "$USER"
```

After the job finishes, inspect both output files:

```bash
cat cgan_gpu_check.out
cat cgan_gpu_check.err
```

Do not run the PBS script with `bash`; submit it with `qsub` so PBS allocates
the requested compute node and GPU.

## Long baseline and improved PBS jobs

The two training configurations have separate `teachingq` submission scripts:

| Experiment | PBS script | Configuration |
| --- | --- | --- |
| Baseline | `cluster/teachingq_baseline.pbs` | `config/baseline_config.yaml` |
| Improved | `cluster/teachingq_improved.pbs` | `config/improved_config.yaml` |

Both scripts request one GPU, four CPU cores, 16 GB RAM, and up to 12 hours.
They load the Python 3.11.7 and CUDA 11.8 modules, require the project `.venv`,
verify PyTorch/CUDA access, record the Git commit, and write job-specific logs
under `logs/`.

The baseline and improved 100-epoch runs are complete. For a fresh repetition,
the improved script remains eligible only after
`teachingq_improved_smoke.pbs` passes. Do not submit smoke and full training
together.

For a fresh repetition, submit the improved experiment from the repository root:

```bash
qsub cluster/teachingq_improved.pbs
qstat -u "$USER"
```
