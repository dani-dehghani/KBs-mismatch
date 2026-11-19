# KBs Mismatch: Semantic Codebook Drift

Research code and reports for **Keeping Meaning Aligned on a Budget: Drift
Detection and Realignment for AI-Native Communication**.

The project studies what happens when a transmitter and receiver start with the
same semantic codebook but later learn from different local data streams. The
repository includes the clean image-classification baseline, aligned codebooks,
channel and decoder-distance comparisons, independent local learning, direct-image
messages, noisy periodic realignment, a two-noise 3D erasure/round sweep, and
a validation-calibrated drift-metric/detector comparison.

**Start here:** [Review and reproduce the results](START_HERE.md). For a quick
review, download the [English interactive explorer](https://github.com/dani-dehghani/KBs-mismatch/releases/download/research-results-2026-11-07-v2/channel_explorer_english.zip)
and open its HTML file locally; no Python installation is required.

## Status

| Phase | Deliverable | Status |
| --- | --- | --- |
| 1 | CIFAR-10 ResNet-18 classifier baseline | Complete |
| 2 | Identical initial transmitter/receiver codebooks | Complete |
| 3a | Switchable clean/noise/erasure semantic channel | Complete |
| 3a extension | Five prototype distances, full validation/test comparison | Complete |
| 3b | Asymmetric head/codebook updates, clean channel, no realignment | Complete |
| 3b ablation | Direct image embeddings; no transmitter codebook lookup | Complete |
| 3c | Combined noise/erasure with periodic receiver-codebook realignment | Complete |
| 3c ablation | Direct image messages with the same channel and alignment | Complete |
| 3d | Two-noise erasure/round sweep and offline interactive explorer | Complete |
| Experiment 2 | Ten drift signals, validation-frozen thresholds, ROC and detection delay | Complete for the clean-channel recorded trajectories |
| 4 | Event-triggered correction and additional budget-aware realignment methods | Planned |

The original aligned codebooks still have independent storage and exactly equal
values. The new local-learning experiments keep those source files unchanged
and save diverging copies in a separate experiment directory.

## Experiment 2: drift-metric comparison

[Read the English report](output/pdf/drift_metric_comparison_report.pdf) or
[open the results and reproduction guide](docs/experiment2_results.md).
Six cross-endpoint diagnostics and four receiver-observable signals are evaluated
on the saved local-learning trajectories, with prototype and direct task messages.
Thresholds are selected on validation; every test point uses all 10,000 images.
The class-usage KL alarm detects all declared 5-percentage-point degradation rounds
in this run, with 0/264 and 3/265 false alarms for prototype and direct messages,
respectively. There are only three positive trajectories per path; this is a
bounded retrospective result, not a general-purpose online detector.

```bash
uv run python scripts/verify_drift_metrics.py
uv run python scripts/build_drift_metric_report.py
```

## Main results

| Metric | Result |
| --- | ---: |
| Best validation classifier accuracy | **88.04%** |
| Test classifier accuracy | **87.07%** |
| Validation codebook accuracy | **86.56%** |
| Test codebook accuracy (`L0`) | **85.36%** |
| Transmitter/receiver agreement | **100.00%** |
| Initial cosine drift | **0.0** |
| Initial Euclidean drift | **0.0** |

These values are from the canonical seed-42 run. The best classifier checkpoint
was selected at epoch 9 of 10.

## Method overview

1. CIFAR-10 is split deterministically into 45,000 training, 5,000 validation,
   and 10,000 test images.
2. An ImageNet-pretrained ResNet-18 is used as a frozen feature extractor.
3. A trainable head maps the 512-dimensional backbone feature to a
   128-dimensional representation and then to 10 class logits.
4. After classifier training, one normalized prototype is computed for each
   CIFAR-10 class by averaging only its training-set representations.
5. The resulting `10 x 128` tensor is cloned into independent transmitter and
   receiver codebook files.
6. Codebook prediction selects the class prototype with maximum cosine
   similarity to the image representation.

The classifier/codebook accuracy gap is not semantic drift. It comes from using
two different decision rules: a trained linear classifier versus nearest class
prototype decoding.

## Repository layout

```text
configs/
  baseline/cifar10.yaml        canonical CIFAR-10 experiment
  drift/cifar10_blur.yaml       asymmetric local-learning protocol
  smoke/synthetic.yaml         fast, download-free pipeline check
src/semantic_drift/
  cli.py                       classifier training command
  codebook_cli.py              aligned-codebook command
  config.py                    typed YAML configuration loader
  data.py                      CIFAR-10 and synthetic data loaders
  models.py                    ResNet-18 and smoke-test models
  training.py                  training, evaluation, and checkpoint logging
  codebook.py                  prototype construction and aligned evaluation
  drift_data.py                training-only corruption streams / frozen-feature cache
  local_drift.py               local head/prototype updates and drift diagnostics
  local_drift_cli.py           validation-first training and locked test evaluation
  direct_embedding.py          receiver-only decoding of raw image embeddings
  direct_embedding_cli.py      paired replay without transmitter prototype selection
tests/                         unit and end-to-end smoke tests
scripts/                       PDF report builders
results/                       tracked experiment summaries
phase1/                        baseline reports
phase2/                        aligned-codebook reports
output/pdf/                    English research reports
output/interactive_en/          standalone offline 3D explorer
third_party/                   vendored Plotly.js for offline use
START_HERE.md                  shortest review and reproduction routes
Nafas_Mohebi_work-1.pdf        original project brief
```

The recorded CIFAR-10 files, model checkpoint, and codebook tensors are included
through Git Large File Storage (Git LFS), including the canonical frozen-feature
cache used by the numerical audits. Virtual environments, temporary renders
and personal Persian teaching companions are excluded from the current tree.
Install the portable environment using `uv.lock`.

## Requirements

- Python 3.11 or newer
- [`uv`](https://docs.astral.sh/uv/) (recommended)
- [Git LFS](https://git-lfs.com/)
- Internet access for cloning/pulling LFS objects and installing dependencies
- Fresh baseline training additionally downloads ImageNet pretrained weights
- CPU, CUDA GPU, or Apple Silicon MPS

The full baseline resizes CIFAR-10 images to `224 x 224`. CPU execution is
supported but can be slow. The recorded run used Apple MPS.

## Installation

Clone the repository and install the locked dependencies:

```bash
git lfs install
git clone https://github.com/dani-dehghani/KBs-mismatch.git
cd KBs-mismatch
git lfs pull
python3 scripts/verify_download.py
uv sync --extra dev --extra report
```

Activate the environment only if you want to run commands without `uv run`:

```bash
source .venv/bin/activate
```

### Installation with pip

If `uv` is not available:

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
python -m pip install -e '.[dev,report]'
```

### Optional local macOS environment snapshot

The repository's Releases page also contains a compressed snapshot of the
original Apple Silicon development environment, caches, and temporary report
renders. This archive is not required to run the project and is not portable to
Linux, Windows, or Intel macOS. Prefer `uv sync` for normal installation.

See [`LOCAL_ENVIRONMENT.md`](LOCAL_ENVIRONMENT.md) for the download link,
contents, checksum, and restoration instructions.

## Quick verification

Run the synthetic smoke experiment. It exercises the complete software pipeline
without downloading CIFAR-10:

```bash
uv run semantic-drift --config configs/smoke/synthetic.yaml
uv run pytest
uv run ruff check .
```

The synthetic dataset is only a software check and must not be reported as a
research result.

## Reproduce the CIFAR-10 classifier baseline

The repository includes the recorded CIFAR-10 data through Git LFS. If those
objects were not pulled, torchvision downloads CIFAR-10 automatically. The
official torchvision ImageNet weights are obtained if they are not cached:

```bash
uv run semantic-drift --config configs/baseline/cifar10.yaml
```

The command trains for 10 epochs, selects the checkpoint with the highest
validation accuracy, evaluates it once on the test set, and writes:

```text
outputs/cifar10-resnet18-pretrained-baseline/
  config.json       resolved experiment configuration
  metrics.csv       train/validation metrics for every epoch
  best.pt           best-validation model checkpoint
  summary.json      best epoch and final test metrics
```

Useful overrides:

```bash
# Force CPU execution
uv run semantic-drift --config configs/baseline/cifar10.yaml --device cpu

# Short diagnostic run
uv run semantic-drift --config configs/baseline/cifar10.yaml --epochs 1

# Write artifacts to another directory
uv run semantic-drift \
  --config configs/baseline/cifar10.yaml \
  --output-dir /path/to/experiment-output
```

See [`results/baseline.md`](results/baseline.md) for the canonical run definition
and recorded result.

## Build and evaluate the aligned codebooks

After the classifier checkpoint exists, build the class prototypes:

```bash
uv run semantic-codebook \
  --config configs/baseline/cifar10.yaml \
  --checkpoint outputs/cifar10-resnet18-pretrained-baseline/best.pt
```

The command uses deterministic evaluation transforms and only the 45,000-image
training split to create the prototypes. It then verifies exact tensor equality,
independent storage, transmitter/receiver agreement, classifier accuracy, and
nearest-prototype accuracy.

Generated artifacts, including the recorded run committed through Git LFS:

```text
outputs/cifar10-resnet18-pretrained-baseline/aligned_codebook/
  initial_codebook.pt        canonical normalized prototypes
  transmitter_codebook.pt    independent transmitter copy
  receiver_codebook.pt       independent receiver copy
  class_prototypes.csv       class counts and prototype norms
  summary.json               equality, drift, and accuracy metrics
```

See [`results/aligned_codebook.md`](results/aligned_codebook.md) for the complete
tracked experiment record.

## Simulate the semantic channel

The transmitter sends its selected normalized `128`-dimensional prototype as
the semantic message. The receiver decodes the received vector by maximum
cosine similarity against its codebook. Run all three channel states with:

```bash
uv run semantic-channel \
  --config configs/baseline/cifar10.yaml \
  --checkpoint outputs/cifar10-resnet18-pretrained-baseline/best.pt \
  --codebook-dir outputs/cifar10-resnet18-pretrained-baseline/aligned_codebook \
  --modes clean gaussian erasure \
  --noise-std 0.1 \
  --erasure-probability 0.7
```

The modes are independently selectable, so channel effects can be switched on
or off without changing the implementation:

```bash
# Channel effects off
uv run semantic-channel ... --modes clean

# Additive Gaussian noise on
uv run semantic-channel ... --modes gaussian --noise-std 0.1

# Independent per-dimension erasure on
uv run semantic-channel ... --modes erasure --erasure-probability 0.7
```

In erasure mode, every message dimension is independently set to zero with the
specified probability. Random channel effects are reproducible through the
experiment seed or an explicit `--seed`. Results are written to
`outputs/cifar10-resnet18-pretrained-baseline/channel_simulation/` as JSON and
CSV files.

The recorded seed-42 test results are:

| Channel | Receiver accuracy | Tx/Rx agreement |
| --- | ---: | ---: |
| Clean | 85.36% | 100.00% |
| Gaussian noise (`std=0.1`) | 85.20% | 99.81% |
| 70% dimension erasure | 79.61% | 92.50% |

See [`results/channel_simulation.md`](results/channel_simulation.md) for the
method and complete recorded metrics.

### Revised channel report and requested figures (seed 42)

- [Revised English PDF](phase3/semantic_channel_simulation.pdf)
- [Accuracy vs erasure rate (PNG)](output/figures/channel_sweep/accuracy_vs_erasure_rate.png)
- [Accuracy vs noise power (PNG)](output/figures/channel_sweep/accuracy_vs_noise_power.png)
- [Vector figures (SVG)](output/figures/channel_sweep/)
- [All 42 measured conditions (CSV)](outputs/cifar10-resnet18-pretrained-baseline/channel_sweep/metrics.csv)

Every point uses **all 10,000 CIFAR-10 test images**, including completely
erased messages. The 45,000 training images trained the head and supplied the
prototype embeddings. The separate 5,000 validation images selected epoch 9;
validation/test embeddings were not averaged into the prototypes. Validation
influences the selected checkpoint, so it indirectly influences the encoder.
The model and codebooks remain fixed during this channel experiment.

For a nonzero received vector, L2 normalization is `y / ||y||_2` (with a
`1e-12` denominator floor in the implementation). Cosine similarity is
`sum(y_j*c_j) / (sqrt(sum(y_j^2))*sqrt(sum(c_j^2)))`. The receiver chooses the
prototype with the highest score. Normalization preserves vector direction;
it does not reconstruct erased components.

An **exactly all-zero** received message now triggers a **uniform random
choice among all 10 prototypes**, instead of always choosing class index 0.
This uses a separate RNG derived from master seed 42 (fallback seed 43), with
one candidate per test position. True labels and transmitter predictions are
not used in that choice. At 100% erasure the observed accuracy is 9.68%; the
expected random-guess accuracy is 10%. The earlier three reference accuracies
above are unchanged because those runs had no all-zero messages.

Noise power means **variance per dimension**, `P_n = sigma^2`, in linear units.
Thus the earlier `noise_std=0.1` corresponds to `P_n=0.01`, not `0.1`.
For a unit-length 128-D message, total expected noise energy is `128*P_n`,
and SNR is `1/(128*P_n)` for positive power. The noise plot uses a labeled
linear region from 0 to 0.0001 and a logarithmic region above 0.0001.

Reproduce both sweeps (23 erasure rates, 18 noise powers, one clean reference):

```bash
uv sync --extra dev --extra report
uv run semantic-channel \
  --config configs/baseline/cifar10.yaml \
  --checkpoint outputs/cifar10-resnet18-pretrained-baseline/best.pt \
  --codebook-dir outputs/cifar10-resnet18-pretrained-baseline/aligned_codebook \
  --sweep --seed 42 --device cpu
uv run python scripts/plot_channel_sweep.py
uv run python scripts/build_channel_report.py
```

`--erasure-rates` and `--noise-powers` accept custom numeric grids. Sweeps always
evaluate both impairments separately, irrespective of `--modes`; `--modes` is
used for single-setting evaluation. `--sweep` rejects a configured evaluation
batch limit. Its default output directory is `channel_sweep/`, leaving the
original `channel_simulation/` results intact. The plot/report builders expect
the recorded full-test seed-42 grid; custom grids can be inspected in CSV/JSON.
The saved config's `train_size`, `val_size`, and `test_size` are synthetic-data
defaults only; actual CIFAR-10 counts are recorded under `dataset_sizes`.

Each setting reuses seed-42 draws: nested masks for erasure and a common
standard-normal noise realization scaled by `sqrt(P_n)` for noise. These are
single-seed measurements, not estimates of variation across seeds. No
misalignment experiment was performed: tensor equality was verified and no
asymmetric updates were applied. Test curves characterize this fixed system;
future method or hyperparameter selection should use validation data.

## Compare alternative prototype distances

The fixed-model comparison evaluates **cosine, Euclidean, Manhattan, Chebyshev,
and correlation** on the same L2-normalized vectors. It keeps the encoder and
training-derived prototypes unchanged. No semantic drift or retraining is introduced.

Two experiments separate the effects:

- `receiver_only`: the transmitter remains cosine; change only the decoder.
- `matched_endpoints`: use each candidate rule at both transmitter and receiver.

The selection rule is recorded before evaluating candidates: equal-weight mean
validation accuracy for clean, noise power `0.01`, and erasure probability `0.7`.
The selected rule is saved before test encoding. Each condition uses all 5,000
validation or 10,000 test images, respectively. The full grid has 42 conditions;
there are 840 result rows across both splits, both designs and five rules.

**Cosine remains the default.** It ties normalized Euclidean at a validation
reference score of 84.63% in both designs. Their test predictions agree at every
evaluated setting. With unit vectors, `L2_distance^2 = 2 * cosine_distance`, so
Euclidean is a consistency control, not an independent improvement.

Receiver-only test results (all 10,000 images per cell, seed 42):

| Receiver distance | Clean | Noise power 0.01 | Erasure 70% |
| --- | ---: | ---: | ---: |
| Cosine | 85.36% | 85.20% | 79.61% |
| Euclidean | 85.36% | 85.20% | 79.61% |
| Manhattan | 85.36% | 84.93% | 70.44% |
| Chebyshev | 85.36% | 70.22% | 53.47% |
| Correlation | 85.36% | 85.21% | 79.48% |

Correlation's 0.01-percentage-point noise advantage is **one additional correct
image**, not evidence of statistical superiority. Rankings depend on channel
conditions; the reference weighting does not describe a measured deployment
distribution. This is a single-checkpoint, single-seed comparison on a test set
already used in prior reports, not a new untouched holdout.

Reproduce the comparison without retraining:

```bash
uv sync --extra dev --extra report
uv run python -m semantic_drift.distance_benchmark --seed 42 --device cpu
uv run python scripts/build_distance_report.py
```

For a single receiver rule using the existing channel command:

```bash
uv run semantic-channel \
  --config configs/baseline/cifar10.yaml \
  --checkpoint outputs/cifar10-resnet18-pretrained-baseline/best.pt \
  --codebook-dir outputs/cifar10-resnet18-pretrained-baseline/aligned_codebook \
  --receiver-metric manhattan --modes clean gaussian erasure \
  --noise-std 0.1 --erasure-probability 0.7 --seed 42 --device cpu
```

The transmitter stays cosine in `semantic-channel`. Non-cosine runs automatically
use a metric-suffixed output directory (e.g. `channel_simulation_manhattan/`),
unless `--output-dir` is explicit, preserving the canonical cosine results.
All-zero messages use the same label-independent random fallback for every rule.

- [English comparison PDF](output/pdf/distance_comparison_report.pdf)
- [Erasure comparison figure](output/figures/distance_comparison/accuracy_vs_erasure_rate.png)
- [Noise comparison figure](output/figures/distance_comparison/accuracy_vs_noise_power.png)
- [Recorded results and methods](results/distance_comparison.md)
- [All measurements](outputs/cifar10-resnet18-pretrained-baseline/distance_comparison/metrics.csv)

## Independent local learning: clean-channel drift without realignment

Both endpoints begin with the original epoch-9 model and identical codebooks.
Only one endpoint learns at a time; the other stays frozen. The experiment then
reverses the roles. The message remains the selected transmitter prototype,
decoded using cosine similarity. **Channel noise, erasure and realignment are OFF.**

The active endpoint trains its projection/classifier and updates its prototypes
from local training data. A no-update condition turns local learning OFF;
`tx_only_clean` / `rx_only_clean` enable learning on clean images, while
`tx_only_blur` / `rx_only_blur` use progressively blurred training images.
These conditions are selected in `configs/drift/cifar10_blur.yaml`.

Round-20 receiver accuracy on **all 10,000 clean test images** per run:

| Condition | Accuracy, mean +/- sample SD | Mean cosine prototype drift |
| --- | ---: | ---: |
| No updates | 85.36% +/- 0.00 | 0.0000 |
| Only Tx learns, clean local data | 84.40% +/- 0.30 | 0.0121 |
| Only Tx learns, gradual local blur | 58.61% +/- 1.30 | 0.1274 |
| Only Rx learns, clean local data | 85.36% +/- 0.00 | 0.0128 |
| Only Rx learns, gradual local blur | 85.36% +/- 0.00 | 0.1238 |

Seeds 42, 43 and 44 vary local ownership and minibatch order, not the initial
checkpoint. Each trial runs 20 rounds, with a round-0 reference. In Tx-only blur,
the transmitter itself reaches 61.51% mean accuracy; the further **2.90 percentage
points** of net loss occur during receiver decoding. At round 20, all three Tx
runs send a dog prototype that the frozen receiver interprets as cat. All ten
receiver-only class mappings remain correct despite geometric drift. This is
why prototype distance alone must not be interpreted as an accuracy loss.

### Run the experiment

After installation and `git lfs pull`, run from the repository root:

```bash
uv run python -m semantic_drift.local_drift_cli \
  --config configs/drift/cifar10_blur.yaml --stage all --feature-device auto
```

The recorded run extracted frozen backbone features on Apple MPS and trained
the small heads on CPU. The canonical frozen-feature cache is now included
through Git LFS for exact replay; a separate fresh experiment can regenerate it. A first run
on CPU is supported but feature extraction takes longer. No new pretrained
weight download is needed when the baseline checkpoint is present.

The stages may also be run separately:

```bash
# Only local-training and validation/probe feature extraction
uv run python -m semantic_drift.local_drift_cli --stage prepare --feature-device auto
# Train all conditions/seeds and lock their validation/probe trajectories
uv run python -m semantic_drift.local_drift_cli --stage validation
# Only after the validation lock: extract test features and score every round
uv run python -m semantic_drift.local_drift_cli --stage test --feature-device auto
uv run python scripts/replay_recorded.py local
uv run python scripts/build_drift_report.py
```

The default configuration is `configs/drift/cifar10_blur.yaml`. Completed trials
are reused, not silently retrained. For a fresh experiment, or to change device,
software version, hyperparameters or stream design, copy the YAML and change
**both `output_dir` and `cache_dir`**. Do not overwrite the recorded experiment.
Use the same `--feature-device` for the prepare and test stages. Device/software
differences can alter numerical results, particularly near decision boundaries.
The audit/report scripts above target the recorded canonical run and require
the included canonical feature cache for the independent replay audit.

The original 45,000-image training split supplies a balanced pool of 6,000
images, partitioned into disjoint Tx/Rx ownership of 3,000 each per seed. A round
uses 1,280 images (128/class), one epoch, ten batches. Sampling is without
replacement within a round, but images can be revisited across rounds.
The old validation split is partitioned into 3,500 validation, 1,000 probe and
500 unused anchor images; none enters local updates. Every test point uses the
entire separate 10,000-image test set. This test set was used in earlier phases,
so it is not a newly untouched holdout.

Artifacts are stored under
`outputs/cifar10-resnet18-pretrained-baseline/drift_no_realignment_blur_v1/`:

- Resolved protocol, source hashes and per-seed original image indices.
- Every active head/codebook snapshot; original baseline supplies the frozen endpoint.
- Validation lock, full CSV/JSON results and independent replay audit.
- 945 rows: 15 trials x 21 rounds x 3 evaluation splits.

The `.pt` snapshots and canonical frozen features are included through Git LFS.
No original checkpoint or aligned codebook is modified. Use the portable replay
commands in [START_HERE.md](START_HERE.md) to verify this recorded experiment.

- [English local-learning report](output/pdf/local_drift_report.pdf)
- [Accuracy versus round](output/figures/local_drift/accuracy_vs_round.png)
- [Prototype drift versus round](output/figures/local_drift/prototype_drift_vs_round.png)
- [Agreement and representation similarity](output/figures/local_drift/agreement_and_representation.png)
- [Detailed protocol, results and limitations](results/local_drift.md)

## Direct embeddings: remove transmitter prototype selection

This separate ablation sends the image's **raw 128-dimensional post-projection
embedding**, without selecting a transmitter class or replacing the embedding
with a transmitter prototype. The receiver alone uses a codebook and cosine
similarity. Channel noise, erasure and realignment remain OFF.

Removing the transmitter codebook **does not freeze the transmitter projection**.
In Tx-learning conditions, the projection still changes through supervised local
training with an auxiliary classifier; that classifier is not used to transmit
or decode the message. In Rx-learning conditions, the transmitter stays frozen.

The evaluation replays the same saved heads, receiver codebooks and images as
the local-learning experiment above. No retraining is needed: the historical
transmitter-codebook update was never part of the head's training loss.

Round-20 receiver accuracy, mean +/- sample SD over seeds 42, 43 and 44,
using **all 10,000 clean test images** per point:

| Active endpoint / local images | Old prototype path | Direct embedding path | Paired change (percentage points) |
| --- | ---: | ---: | ---: |
| No updates | 85.36% +/- 0.00 | 85.36% +/- 0.00 | 0.00 +/- 0.00 |
| Tx / clean | 84.40% +/- 0.30 | 84.40% +/- 0.30 | 0.00 +/- 0.22 |
| Tx / gradual blur | 58.61% +/- 1.30 | 68.03% +/- 1.90 | +9.43 +/- 1.38 |
| Rx / clean | 85.36% +/- 0.00 | 84.92% +/- 0.29 | -0.44 +/- 0.29 |
| Rx / gradual blur | 85.36% +/- 0.00 | 80.84% +/- 0.42 | -4.52 +/- 0.42 |

The Tx-clean paired change before rounding is -0.0033 percentage points.
The new path removes prototype selection, not all transmitter representation
errors. It improves the Tx-blur condition but worsens the Rx-blur condition;
this is not a universal improvement or a significance claim.

After completing the canonical local-learning experiment (including its
included canonical feature cache), run from the repository root:

```bash
uv sync --extra dev --extra report
uv run python -m semantic_drift.direct_embedding_cli
uv run python scripts/replay_recorded.py direct
uv run python scripts/build_direct_embedding_report.py
```

Results are written separately under
`outputs/cifar10-resnet18-pretrained-baseline/direct_embedding_blur_v1/`.
There are 945 rows (3 splits x 5 conditions x 3 seeds x 21 rounds), including
315 full-test points. The independent verifier replays every row and checks
paired gains/losses, prediction hashes, confusion matrices, source integrity
and aggregation. The original reports and experiment artifacts are preserved.
The code, English report and recorded artifacts are included in this repository.

- [English direct-embedding report](output/pdf/direct_embedding_local_learning_report.pdf)
- [Detailed method, results and limitations](results/direct_embedding.md)
- [Accuracy versus round](output/figures/direct_embedding/accuracy_vs_round.png)
- [Paired accuracy changes](output/figures/direct_embedding/paired_accuracy_change.png)

## Combined noise, erasure and periodic realignment

The transmitter codebook is active in this experiment: messages are selected
128-dimensional prototypes. Both Gaussian noise (standard deviation 0.1) and
70% independent coordinate erasure affect every task-message path. Three policies
share exactly the same task-channel draws: realignment OFF, periodic realignment
with intact updates, and periodic realignment with impaired updates.

At rounds 5, 10, 15 and 20, ON policies send all ten prototypes in a known class
order. Receiver-only replacements persist into subsequent local EMA updates.
This is full-codebook exchange, not full-model synchronization or an online
drift detector. The intact-update policy is a diagnostic control; its task
channel is still impaired.

Round-20 accuracy on all 10,000 test images, mean over seeds 42/43/44:

| Local learning | Alignment OFF | ON / intact updates | ON / impaired updates |
| --- | ---: | ---: | ---: |
| Tx / gradual blur | 26.21% | 28.95% | 13.21% |
| Rx / gradual blur | 61.12% | 66.67% | 23.39% |

The unprotected impaired-update policy hurts accuracy in this run; realignment
must not be presumed beneficial when the correction payload is damaged. Each ON
trial attempts four exchanges totaling 163,840 raw payload bits (20,480 bytes),
excluding link-layer overhead. The report includes all five learning conditions,
sample SD, paired differences, whole-run averages, and a no-learning control.

After the canonical local-learning experiment and its frozen-feature cache are
available, run from the repository root:

```bash
uv run python -m semantic_drift.realignment_cli
uv run python scripts/replay_recorded.py prototype-channel
uv run python scripts/build_noisy_realignment_report.py
```

The runner uses `configs/drift/noisy_realignment.yaml` and refuses to overwrite
existing output. For a fresh run, copy the config, change `output_dir`, and pass
`--config your-copy.yaml`. `noise_enabled` and `erasure_enabled` are independent
switches; `methods` controls alignment policies. The audit/report scripts target
the recorded canonical directory. If results already exist, run those two
commands to verify/rebuild rather than rerunning into the same directory.

The independent audit replayed all 1,890 validation/test rows, including 945
complete-test evaluations, and checked corrected receiver states and paired
predictions. Original source artifacts remain unchanged and are included here.

- [English noise/erasure/realignment PDF](output/pdf/noisy_channel_realignment_report.pdf)
- [Protocol, results, limitations and reproduction](results/noisy_realignment.md)
- [Accuracy across rounds](output/figures/noisy_realignment/accuracy_vs_round.png)
- [No-learning control](output/figures/noisy_realignment/no_learning_control.png)

## Direct image messages with the same noisy channel and realignment

This Option-1 ablation removes transmitter prototype lookup only from task
messages. The transmitter codebook is retained for the existing periodic
alignment exchanges. The primary payload is the original 128-dimensional
image embedding. A unit-normalized direct payload controls for transmitted
energy when comparing against earlier unit prototype messages.

At round 20, raw-message accuracy for Tx blurred learning is 58.17% with
alignment OFF, 52.89% with intact updates, and 17.82% with impaired updates.
For Rx blurred learning the respective values are 68.70%, 73.42%, and 28.15%.
Each is a three-seed mean, evaluated on all 10,000 test images per seed.
Raw vectors have greater energy than the earlier prototypes; their differences
must not be attributed solely to removal of transmitter lookup.

```bash
uv run python -m semantic_drift.direct_noisy_cli
uv run python scripts/replay_recorded.py direct-channel
uv run python scripts/build_direct_noisy_report.py
```

The runner requires the audited preceding experiment artifacts and refuses an
existing output directory. For recorded results, run only the verifier and
builder. Source receiver states are identical to the previous experiment;
all 3,780 new validation/test rows were independently replayed. See the method
notes for fresh-run configuration and the portable audit command in
[START_HERE.md](START_HERE.md). Recorded results are included here.

- [English direct-message channel/realignment PDF](output/pdf/direct_embedding_noisy_realignment_report.pdf)
- [Protocol, results and reproduction](results/direct_noisy_realignment.md)
- [Accuracy trajectories](output/figures/direct_noisy_realignment/direct_accuracy_vs_round.png)

## Two-noise 3D sweep and interactive explorer

[English report](output/pdf/channel_erasure_3d_report.pdf) |
[Offline explorer ZIP](https://github.com/dani-dehghani/KBs-mismatch/releases/download/research-results-2026-11-07-v2/channel_explorer_english.zip) |
[Static figures and data ZIP](https://github.com/dani-dehghani/KBs-mismatch/releases/download/research-results-2026-11-07-v2/channel_erasure_3d_figures.zip)

The fixed grid covers rounds 0–20, erasure probabilities 0, 0.1, ..., 1,
and **Gaussian standard deviations 0.1 and 0.01** (powers 0.01 and 0.0001 before
coordinate erasure). There are 3 payloads, 5 learning conditions, 3 alignment
policies and 2 noise levels: 90 surfaces and 20,790 mean points. Every point
averages seeds 42, 43, 44, each scored on the complete 10,000-image test set.
The 62,370 per-seed rows reuse the same test images; they are not new samples.

Task messages are prototype, direct raw embedding, or direct unit embedding.
Clean/blurred Tx learning, clean/blurred Rx learning, and no-learning controls
are available. Realignment OFF, ON/intact and ON/impaired share task-channel
draws. Alignment occurs after learning at rounds 5, 10, 15 and 20; corrected
receiver states persist. Fully erased task messages choose a seeded random
class; fully erased alignment rows retain the previous receiver prototype.

The explorer provides comparison selectors, per-case visibility, two noise
levels, seed display, hover details, a point table, camera controls, CSV and
PNG export. The Realignment selector is always enabled. Download and extract
the ZIP, then open `channel_explorer.html`; GitHub's preview does not run HTML.

```bash
# Rebuild presentations from recorded data; no training needed
uv run python scripts/build_channel_surface_report.py
uv run python scripts/build_channel_explorer.py
# Independent reconstruction of all 20,790 receiver states and stratified replay
uv run python scripts/replay_recorded.py surface
```

The independent audit checks all 62,370 row calculations, all mean/SD cells,
all receiver states, 3,240 stratified prediction rows, all 5,670 full-erasure
rows, and exact agreement with 2,835 earlier reference rows. See
`outputs/cifar10-resnet18-pretrained-baseline/channel_surface_v1/audit.json`.
The runner `python -m semantic_drift.channel_surface` uses a fixed protocol and
refuses to overwrite its existing canonical output. It is not required for
reviewing or rebuilding the supplied figures. See [START_HERE.md](START_HERE.md)
for download checks, portable audits and how to preserve recorded results.

## Generate the PDF reports

Run the experiments first so the report builders can read their metrics and
artifacts. Then execute:

```bash
uv run python scripts/build_baseline_report.py
uv run python scripts/build_aligned_codebook_report.py
uv run python scripts/build_channel_report.py
uv run python scripts/build_distance_report.py
uv run python scripts/build_drift_report.py
uv run python scripts/build_direct_embedding_report.py
uv run python scripts/build_noisy_realignment_report.py
uv run python scripts/build_direct_noisy_report.py
uv run python scripts/build_channel_surface_report.py
uv run python scripts/build_channel_explorer.py
```

The generated files are written to `output/pdf/`. Ready-to-read copies are also
included in `phase1/` and `phase2/`:

- Phase 1: English baseline report
- Phase 2: English aligned-codebook report
- Phase 3: Revised English channel report with both robustness figures

## Configuration

Experiments are controlled by YAML files. The canonical baseline configuration
defines:

- deterministic seed and train/validation split
- dataset roots and transforms
- pretrained model and frozen-backbone policy
- projection dimension and class count
- optimizer, learning rate, weight decay, and scheduler
- epoch count, batch size, device policy, and output directory

Create a new YAML file under `configs/` rather than editing a reported canonical
configuration in place.

## Testing and code quality

```bash
uv run pytest
uv run ruff check .
```

The GitHub Actions workflow runs these checks automatically on pushes and pull
requests. Tests use the synthetic dataset and do not download CIFAR-10.

## Reproducibility notes

- Python dependencies are locked in `uv.lock`.
- Random generators and deterministic data splits are seeded.
- Validation selects the checkpoint; the test set is reserved for final
  evaluation.
- Codebook prototypes use training embeddings only.
- The recorded raw outputs, checkpoint, and dataset are stored with Git LFS;
  future runs should only be committed when they represent a deliberate result.
- Baseline/channel/distance comparisons use seed 42. Local-learning and later
  studies use seeds 42, 43, 44 with one shared trained initialization; their
  sample SD is descriptive, not a confidence interval.
- The same test set is reused across research phases. Validation selected the
  checkpoint and distance rule; the later grids are descriptive comparisons.
- Historical absolute paths remain in locked provenance. The portable replay
  wrapper resolves those checksum paths inside the current checkout and writes
  new audits under `tmp/verification/`, preserving recorded source artifacts.

## Roadmap

1. CIFAR-10 classifier baseline - complete
2. Shared initial transmitter/receiver codebooks - complete
3. Abstract task-message channel - complete for clean/noise/erasure modes
4. Asymmetric transmitter and receiver updates - complete
5. Drift-metric/threshold comparison - complete for recorded clean-channel trajectories; full-synchronization bounds - planned
6. Periodic full-prototype exchange - complete; anchor/Procrustes and adapter methods - planned
7. Receiver-side detection and cost-aware triggering
8. Three-seed channel/realignment sweeps and interactive plotting - complete
