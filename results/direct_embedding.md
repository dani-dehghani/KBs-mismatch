# Direct embeddings without transmitter prototype selection

## Question and controlled change

Does removing the transmitter's intermediate prototype decision change receiver
accuracy during independent local learning? This is a paired re-evaluation of
the saved trajectories from `configs/drift/cifar10_blur.yaml`, not new training.

- Old path: image -> Tx embedding -> Tx nearest prototype -> prototype message
  -> Rx cosine/codebook decision.
- New path: image -> Tx embedding -> unchanged embedding message -> Rx
  cosine/codebook decision.

The new message is the raw 128-dimensional post-projection embedding
`z_T = ReLU(W_T h(x) + b_T)`, not the 512-dimensional backbone feature, class
logits, or a codebook index. Receiver prediction is
`argmax_k dot(z_T, c_R[k]) / (norm(z_T) * norm(c_R[k]))`.

The new decoder accepts no transmitter codebook, classifier or labels. The old
Tx codebook is loaded only to reconstruct the historical comparator. Raw messages
are unchanged during transmission; normalization occurs for receiver cosine
comparison. All actual messages were nonzero. A zero message would use a
label-independent uniform random class fallback (private RNG, seed 43).

## What transmitter training still means

The ResNet-18 backbone is frozen. Local supervised training updates the projection
that creates the embedding and an auxiliary classifier that supplies the training
loss. The classifier is not used for transmission or receiver decoding.
Removing the transmitter codebook does not freeze this projection or eliminate
representation errors. For a fixed image, a trained projection can produce a
different embedding. In Rx-only conditions the entire transmitter remains fixed.

The original codebook update never affected the head's loss or gradients, so
reusing its saved head trajectory exactly isolates the message-path change.
No new training run or untouched holdout is claimed.

## Fixed protocol and data

The original checkpoint, receiver codebooks, local streams, seeds, rounds and
evaluation images are identical across the old and new paths. Only one endpoint
learns at a time. Noise, component erasure and realignment are disabled.

- Original baseline: 45,000 training images, 5,000 validation images, 10,000 test
  images; the existing validation-selected epoch-9 checkpoint is reused.
- Local training: 6,000 images from the original training split, divided into
  disjoint 3,000-image Tx/Rx pools per seed; each active round uses 1,280 images
  (128 per class), one epoch, ten batches of 128. Images can repeat across rounds.
- Diagnostic partitions of the former validation set: 3,500 validation,
  1,000 probes, and 500 unused anchors. None enters local fitting.
- Every test point: all 10,000 clean test images, including 1,000 per class.
- Seeds 42, 43 and 44 vary local ownership/sampling, not the initial model.
- Twenty update rounds plus round zero. Five conditions: no updates, Tx clean,
  Tx gradual blur, Rx clean and Rx gradual blur.
- AdamW: learning rate 0.001, weight decay 0.0005, label smoothing 0.1.
- Training-only PIL Gaussian blur radii: 0, 0.5, 1, 1.5 and 2 in successive
  four-round blocks. This is custom corruption, not CIFAR-10-C.
- When Rx learns, its prototypes use the original update
  `normalize(0.8 * old + 0.2 * normalized_local_class_mean)`.

The direct evaluator replays validation/probe states and locks its protocol
before scoring test images. No metric, hyperparameter, or checkpoint is selected
using this new test table. However, the test set has been used in previous
reports and is not an untouched holdout.

## Round-20 results

Values below are mean +/- sample standard deviation over three seeds.
Each accuracy is `100 * correctly_predicted_test_images / 10000`.
Paired changes are calculated per seed before averaging.

| Condition | Old prototype accuracy (%) | Direct accuracy (%) | Paired change (pp) |
| --- | ---: | ---: | ---: |
| No updates | 85.36 +/- 0.00 | 85.36 +/- 0.00 | 0.00 +/- 0.00 |
| Tx clean | 84.40 +/- 0.30 | 84.40 +/- 0.30 | 0.00 +/- 0.22 |
| Tx gradual blur | 58.61 +/- 1.30 | 68.03 +/- 1.90 | +9.43 +/- 1.38 |
| Rx clean | 85.36 +/- 0.00 | 84.92 +/- 0.29 | -0.44 +/- 0.29 |
| Rx gradual blur | 85.36 +/- 0.00 | 80.84 +/- 0.42 | -4.52 +/- 0.42 |

The Tx-clean paired change is -0.003333 percentage points before rounding.
Rounded equal means do not imply identical predictions.

| Blurred condition | Seed | Old correct | Direct correct | Newly correct | Newly incorrect |
| --- | ---: | ---: | ---: | ---: | ---: |
| Tx | 42 | 5712 | 6632 | 1453 | 533 |
| Tx | 43 | 5953 | 6770 | 1422 | 605 |
| Tx | 44 | 5917 | 7008 | 1579 | 488 |
| Rx | 42 | 8536 | 8132 | 230 | 634 |
| Rx | 43 | 8536 | 8066 | 212 | 682 |
| Rx | 44 | 8536 | 8055 | 223 | 704 |

Removing the intermediate prototype decision improves Tx-blur accuracy, but
the Rx-blur result demonstrates that this is not a universal improvement.
The old receiver saw only ten possible prototype messages. The new receiver sees
image-specific embeddings, so correct decoding of the old ten prototype messages
does not guarantee correct classification of all image embeddings.

## Interpretation and limitations

- There is no new-path Tx class decision, hence no new-path transmitter accuracy
  or Tx/Rx class agreement. The report's agreement is between the old and new
  **receiver predictions on the same images**.
- Cross-endpoint probe representation similarity/linear CKA are unchanged because
  the same heads are reused. They are offline diagnostics, not online detectors.
- Historical Tx/Rx prototype distances are explicitly marked historical in raw
  outputs; a Tx-codebook drift metric is not an active diagnostic of the new path.
- One trained initialization and three local-stream seeds do not establish
  statistical significance or broad generalization. SD is not a confidence interval.
- No added noise, erasure, realignment, bandwidth optimization or metric retuning
  is evaluated. Both simulated payloads contain 128 float32 values (512 raw bytes,
  excluding framing); no compressed-index or bandwidth-saving claim is made.
- Raw and normalized messages give identical clean cosine predictions in this
  evaluation; that does not establish equivalence under additive noise.

## Reproduction and evidence

Complete the canonical local-learning experiment and regenerate its feature
cache first (see the root README). Then run:

```bash
uv sync --extra dev --extra report
uv run python -m semantic_drift.direct_embedding_cli
uv run python scripts/replay_recorded.py direct
uv run python scripts/build_direct_embedding_report.py
```

New output directory:
`outputs/cifar10-resnet18-pretrained-baseline/direct_embedding_blur_v1/`.

It contains the locked protocol, validation/test and combined CSV/JSON metrics,
summary, and independent audit. There are 945 rows: 3 splits x 5 conditions x
3 seeds x 21 rounds. These are 4,567,500 repeated image evaluations, not distinct
images; the 315 full-test points account for 3,150,000 of those evaluations.

The independent verifier does not import the new evaluator. It explicitly
reconstructs projection embeddings and both decoding paths for every row,
checks raw-message/prediction hashes, class counts, confusion matrices, paired
gains and losses, source integrity and aggregation. The test suite contains
55 passing tests including 14 new direct-embedding cases.

The English PDF is `output/pdf/direct_embedding_local_learning_report.pdf`.
Figures and their provenance are in `output/figures/direct_embedding/`.
Original reports, checkpoint, aligned books and local-learning source artifacts
remain unchanged. The code, English report and recorded artifacts are included
in this repository.
