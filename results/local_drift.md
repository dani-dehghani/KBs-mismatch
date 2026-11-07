# Independent local learning without realignment

This implements the clean-channel, asymmetric-local-learning experiment in the
project brief (`Nafas_Mohebi_work-1.pdf`, pp. 5-7). It does not implement an online
drift detector, alignment method, full-sync baseline or communication-budget study.

## Fixed protocol

- Source: canonical epoch-9 ResNet-18 checkpoint and aligned `10 x 128` codebook.
- Seeds: 42, 43, 44; partition seed 31415; 20 rounds plus round 0.
- Fixed ResNet backbone. Train the active projection and classifier on CPU with
  AdamW, constant learning rate 0.001, weight decay 0.0005, label smoothing 0.1.
- Independently stored endpoints; one learns and the other remains frozen.
- Conditions: no update, Tx-only clean, Tx-only blur, Rx-only clean, Rx-only blur.
- Cosine selection and decoding; transmit the selected unit prototype, not the
  continuous image embedding. No noise, erasure, synchronization or realignment.
- Initial codebook tensor SHA-256:
  `144bf74665c951e470b361081082e83645685a94d343b2f873047574ab3c5599`.

The full settings and original image indices are recorded in `protocol.json`.

## Local stream and evaluation partitions

A balanced 6,000-image pool is sampled from the original 45,000 training images.
Each seed gives the endpoints disjoint 3,000-image pools (300 per class). The
active endpoint samples 128 images per class per round: 1,280 examples, one epoch,
ten minibatches of 128. Samples are unique within a round but can recur later.
This is controlled continued learning on finite replay pools, not a stream of
20 x 1,280 distinct new images.

In blur conditions, PIL Gaussian blur is applied at the original 32x32 resolution,
before the baseline deterministic resize/crop/ImageNet normalization:

| Rounds | Blur radius |
| --- | ---: |
| 1-4 | 0 |
| 5-8 | 0.5 |
| 9-12 | 1.0 |
| 13-16 | 1.5 |
| 17-20 | 2.0 |

Clean controls always use radius zero and share the same endpoint ownership and
sample order as their paired blur conditions. The first four updates match exactly.
This custom training-only corruption is **not CIFAR-10-C** and is not channel noise.

The old 5,000-image validation split is partitioned into 3,500 validation,
1,000 balanced probe and 500 balanced unused anchor images. They are disjoint
from all local training IDs. All evaluation images stay clean. Only training
labels affect gradients or prototype updates. Test labels only score predictions.
Every test point evaluates all 10,000 images, 1,000 per class, without batch limits.

All local training and validation/probe trajectories finish before test features
are extracted and test scores computed. A hash manifest locks the configuration
and trajectories before scoring. No hyperparameter or checkpoint choice was made
using this run's test results; every saved round is reported.

## Prototype update

After each head update, recompute the current embeddings for the round's local
training window. For each class, form the raw embedding mean and normalize it:

```text
local_mean_unit[k] = normalize(mean(z_i for local training label i == k))
c_new[k] = normalize(0.8 * c_old[k] + 0.2 * local_mean_unit[k])
```

Here `normalize(v) = v / ||v||_2` for a nonzero vector. Invalid or missing class
prototypes stop the run. Round 0 uses the original saved prototypes unchanged.
This combines supervised head learning and prototype EMA; it is not a pure
encoder-only or codebook-only ablation. The classifier supplies the training
loss, but the task-message path uses prototypes instead of classifier logits.

## Full-test results at round 20

Mean +/- sample SD over three local-stream seeds, all sharing one initial checkpoint.
SD is descriptive variation, not a confidence interval; percent SD is in percentage points.

| Condition | Tx accuracy (%) | Rx accuracy (%) | Tx/Rx agreement (%) | Cosine drift | Euclidean drift |
| --- | ---: | ---: | ---: | ---: | ---: |
| No updates | 85.36 +/- 0.00 | 85.36 +/- 0.00 | 100.00 +/- 0.00 | 0.0000 +/- 0.0000 | 0.0000 +/- 0.0000 |
| Tx-only clean | 84.40 +/- 0.30 | 84.40 +/- 0.30 | 100.00 +/- 0.00 | 0.0121 +/- 0.0021 | 0.1545 +/- 0.0127 |
| Tx-only blur | 61.51 +/- 1.41 | 58.61 +/- 1.30 | 85.73 +/- 0.63 | 0.1274 +/- 0.0019 | 0.5028 +/- 0.0036 |
| Rx-only clean | 85.36 +/- 0.00 | 85.36 +/- 0.00 | 100.00 +/- 0.00 | 0.0128 +/- 0.0018 | 0.1587 +/- 0.0109 |
| Rx-only blur | 85.36 +/- 0.00 | 85.36 +/- 0.00 | 100.00 +/- 0.00 | 0.1238 +/- 0.0023 | 0.4958 +/- 0.0049 |

The Tx-only blur decline decomposes arithmetically into 23.85 points of upstream
task-decision degradation and 2.90 points of net receiver-decoding loss. The first
term includes changes to both projection and Tx prototypes; it is not a causal
estimate of encoder forgetting alone. Added errors and rescued errors are saved
separately, since a mismatched decoder can accidentally correct a wrong Tx choice.

All ten class mappings remain identity through round 19. At round 20, in each
Tx-only blur seed, the Tx dog prototype (index 5) is decoded as cat (index 3).
The other nine mappings remain correct. The Rx-only class map remains identity
through round 20, despite geometric movement. A prototype-message channel has
only ten possible messages per round, so continuously growing distances can
coexist with unchanged accuracy until an argmax boundary changes. The two update
directions need not share boundaries: the nearest-neighbor map is directional.

The receiver's own image-classification accuracy is also saved as
`receiver_self_accuracy`. It is an offline diagnostic and is **not** receiver
task-message accuracy; the receiver does not see the original image in the
communication path.

## Diagnostic definitions

```text
cos(a, b) = dot(a, b) / (||a||_2 * ||b||_2)
prototype cosine drift = mean_k (1 - cos(c_Tx[k], c_Rx[k]))
prototype Euclidean drift = mean_k ||c_Tx[k] - c_Rx[k]||_2
agreement = mean_i (Tx_selected_class[i] == Rx_decoded_class[i])
task accuracy = correct labels / evaluated images
```

For each unit-normalized pair, squared L2 distance equals twice cosine distance;
these metrics are related, not independent confirmation. Probe cosine similarity
compares the two embeddings of each of the same 1,000 probe images. Linear CKA
centers the two probe representation matrices across examples and computes
`||X.T @ Y||_F^2 / (||X.T @ X||_F * ||Y.T @ Y||_F)` (biased linear estimator).
These diagnostics have offline access to both endpoints and are not deployed
receiver-only detectors.

## Reproduction and artifacts

See the README's local-learning section for installation, staged commands,
device/cache rules and clean rerun instructions. The recorded run cached the
frozen backbone on Apple MPS and trained the small heads on CPU. The cache is
recreated from the original checkpoint and dataset and is intentionally excluded
from Git. The original checkpoint/codebooks are not modified.

Outputs: `outputs/cifar10-resnet18-pretrained-baseline/drift_no_realignment_blur_v1/`.
The 945 measurement rows cover 15 trials x 21 rounds x three splits. Saved `.pt`
trajectories contain every active state, prototype and sampled training index.
The existing `outputs/**/*.pt` Git LFS rule covers these files when published.

`scripts/verify_local_drift.py` checks coverage, disjoint partitions, source and
snapshot hashes, unit prototypes, unchanged frozen endpoints and paired clean
controls. It independently replays all 315 test-round decisions from saved heads
and an explicit ten-class mapping (3.15 million predictions). Audit results are
saved in `audit.json`. The software suite has 41 passing tests after this phase.

Figures: `output/figures/local_drift/`; English report:
`output/pdf/local_drift_report.pdf`. Plot lines show means and bands show +/- one
sample SD. Focused axes are labeled. Coincident curves are not artificially offset.

## Limits

One custom corruption, one initial checkpoint, three stream seeds and 20 rounds
do not establish universal drift behavior. The local images already participated
in baseline training. The old validation set selected the baseline checkpoint,
and the test set was evaluated in earlier reports; neither is newly untouched.
Clean evaluation measures retention/communication, not adaptation accuracy on a
corrupted test domain. There is no pure-head/prototype ablation, online detector,
threshold calibration, full-sync comparison, realignment or overhead result yet.
