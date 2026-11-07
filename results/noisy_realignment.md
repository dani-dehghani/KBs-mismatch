# Simultaneous noise, erasure and periodic prototype realignment

## Scope

The transmitter's codebook remains active. It sends its selected normalized
128-dimensional class prototype, not the original image embedding. The task
channel adds independent Gaussian noise (standard deviation 0.1, variance 0.01),
then independently zeroes each coordinate with probability 0.70:

`received = mask * (message + 0.1 * epsilon)`

`epsilon ~ Normal(0, 1)` and `mask ~ Bernoulli(0.30)` coordinate-wise.
There is no energy rescaling or mask-aware reconstruction.

Three policies are compared on identical task messages and channel draws:

1. `off`: no realignment.
2. `periodic_clean`: realignment ON; task messages impaired, alignment payload intact.
3. `periodic_impaired`: realignment ON; both task and alignment messages impaired.

All ten prototypes are sent at rounds 5, 10, 15 and 20, after local learning and
before evaluation. Receiver prototypes are overwritten with the unit-normalized
received rows. Their class order is known in advance. An all-zero alignment row
is rejected and its previous receiver prototype retained. All-zero task messages
instead use a uniform random class, without ground-truth or transmitter labels.
Neither zero-vector event occurred in the measured run; tests cover both rules.

This is a fixed-period **full-codebook** exchange baseline, not full-model
synchronization, partial prototype selection, or event-triggered realignment.
The period, number of prototypes and channel strengths are declared experimental
choices, not numerical requirements specified by the project brief.

## Paired learning trajectories and persistent correction

The existing seeds 42, 43 and 44 and all 20 rounds plus round zero are reused.
Conditions: no learning; Tx-only clean/blur; Rx-only clean/blur. Head training is
independent of the codebook, so saved projection/classifier states are replayed
exactly, not retrained. Tx states are never changed by alignment.

Receiver corrections persist into later rounds. In Rx-learning trials, the next
prototype update starts from the corrected receiver book and uses the existing
`normalize(0.8 current + 0.2 normalized_local_class_mean)` rule. It does not reset
to a previously saved unaligned receiver codebook. Reconstructing the OFF
trajectory reproduced all historical prototype tensors exactly.

Random streams are independent for task noise, task masks, fallback, and alignment
payloads. Conditions and policies share task draws at each seed/round/split;
draws change between rounds. Seed IDs control both the saved local data streams
and derived channel draws, so SD includes their coupled variability, not a
factorial decomposition. The initial trained model is identical across seeds.

## Data and results

Every test point uses all 10,000 CIFAR-10 test images, 1,000 per class. Test
images remain clean; channel messages are corrupted. There are 945 full-test
points (15 trials x 21 rounds x 3 policies). The same number of validation
points uses all 3,500 images in the existing descriptive validation partition.
The 1,000 reserved probes and 500 anchors are not used for alignment here.

The original 45,000-image training split supplied the local pool of 6,000 images,
split into disjoint 3,000-image endpoint ownership. Each active round uses 1,280
images (128/class), one local epoch. The frozen ResNet-18 is unchanged; projection
and auxiliary classifier training used AdamW, learning rate 0.001, weight decay
0.0005, label smoothing 0.1. Custom training-only PIL blur radii are 0, 0.5, 1,
1.5 and 2 for successive four-round blocks. This is not CIFAR-10-C.

Round-20 full-test accuracy (%), mean +/- sample SD over three seeds:

| Condition | OFF | ON / intact updates | ON / impaired updates |
| --- | ---: | ---: | ---: |
| No local learning | 66.67 +/- 0.33 | 66.67 +/- 0.33 | 23.39 +/- 0.34 |
| Tx clean | 65.84 +/- 0.21 | 66.54 +/- 0.30 | 23.21 +/- 0.75 |
| Tx gradual blur | 26.21 +/- 0.69 | 28.95 +/- 0.48 | 13.21 +/- 0.79 |
| Rx clean | 66.56 +/- 0.53 | 66.67 +/- 0.33 | 23.39 +/- 0.34 |
| Rx gradual blur | 61.12 +/- 0.21 | 66.67 +/- 0.33 | 23.39 +/- 0.34 |

Accuracy is `100 * correct / 10000`. Final points are measured immediately after
the scheduled round-20 exchange. Identical ON values in Rx-only and no-learning
trials result from the same frozen Tx book, shared channel draws, and complete
round-20 overwrite; their intermediate corrected trajectories are not identical.

The mean accuracy across rounds 1-20 (excluding round zero), first averaged within
seed then across seeds, avoids relying only on a post-exchange final point:

| Condition | OFF | ON / intact updates | ON / impaired updates |
| --- | ---: | ---: | ---: |
| No local learning | 66.07 | 66.07 | 30.95 |
| Tx clean | 65.54 | 65.92 | 30.72 |
| Tx gradual blur | 48.29 | 49.34 | 26.65 |
| Rx clean | 65.94 | 66.08 | 40.87 |
| Rx gradual blur | 64.61 | 65.99 | 36.98 |

Full precision, per-seed SD, paired differences, gains/losses, pre/post-event
accuracy and confusion matrices are in `summary.json` and `metrics.json`.

## Interpretation and cost

Intact exchange improves the blurred-learning conditions, but impaired
replacement harms them. The no-learning control also loses accuracy after
impaired exchange, despite initially aligned books. Thus, under this unprotected
replacement policy, the alignment channel can create mismatch itself. This is
not evidence that all realignment algorithms fail; reconstruction, protection,
retransmission, robust updates and different channel levels were not compared.

All three policies retain task-channel impairment; the intact-update diagnostic
does not mean a clean task channel. These numbers must not be compared to the
previous clean-channel or single-impairment accuracies as if only alignment had
changed. Alignment does not undo Tx class-selection errors.

One exchange sends `10 * 128 * 32 = 40,960` raw payload bits (5,120 bytes).
Four exchanges cost 163,840 bits = 20,480 bytes per trial for either ON policy;
OFF costs zero alignment payload. Counts exclude headers, protection,
acknowledgments and retransmissions. No optimal-budget claim is made.

All parameters were fixed before scoring. Validation was descriptive, not used
to tune these parameters; protocol/states were locked before new test scoring.
The test set was used in earlier phases, so this is not an untouched holdout.
Three coupled local/channel seeds and one initial checkpoint do not establish
statistical significance; SD is not a confidence interval. No online detector,
full-model synchronization baseline or budget/noise sweep is included.

## Reproduction and audit

Complete the canonical local-learning run and regenerate its frozen-feature
cache first. From the repository root, for a new output directory:

```bash
uv sync --extra dev --extra report
uv run python -m semantic_drift.realignment_cli
```

The default config is `configs/drift/noisy_realignment.yaml`. The runner refuses
to overwrite an existing result. For another run, copy the YAML, change
`output_dir`, then pass `--config path/to/copied.yaml`. Boolean `noise_enabled`
and `erasure_enabled` independently switch task/affected alignment impairments;
the `methods` list includes `"off"` and the requested ON policies. Quote `"off"`
in YAML to avoid conversion to a boolean.

For the recorded canonical run, verification and report rebuilding are:

```bash
uv run python scripts/replay_recorded.py prototype-channel
uv run python scripts/build_noisy_realignment_report.py
```

These audit/report scripts target the canonical output directory. They do not
silently follow a changed `output_dir` from an alternate runner config.

Evidence directory:
`outputs/cifar10-resnet18-pretrained-baseline/noisy_realignment_v1/`.
Files include `protocol.json`, `receiver_states.pt`, `events.json`,
`validation_complete.json`, validation/test/combined metrics, `summary.json`
and `audit.json`. No original experiment artifact was modified.

The independent verifier imports neither the new channel/realignment module nor
its runner. It reconstructed all receiver states, channel payloads and predictions
for all 1,890 rows (12,757,500 repeated image evaluations), including 945 full-test
points. It verified sample coverage, hashes, confusion matrices, paired changes,
event costs, persistent Rx updates and exact clean-OFF historical results.

English PDF: `output/pdf/noisy_channel_realignment_report.pdf`.
Figures and source hashes: `output/figures/noisy_realignment/`.
The code, recorded artifacts and English report are included in the repository.
