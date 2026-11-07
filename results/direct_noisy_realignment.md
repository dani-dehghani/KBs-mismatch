# Direct image messages with noise, erasure and periodic realignment

Option 1 removes transmitter prototype lookup from the **task-message path only**.
The transmitter codebook remains available for the preceding experiment's
periodic alignment exchanges. Receiver decoding still uses its current codebook.
There is no transmitter class prediction in the direct task path.

## Recorded protocol

- Same trained heads and exactly the same audited receiver states as
  `noisy_realignment_v1`; no additional training.
- Seeds 42, 43, 44; five local-learning conditions; rounds 0 through 20.
- Primary payload: raw 128-dimensional ReLU image embedding.
- Control payload: the same image embedding normalized to unit length before
  transmission; no transmitter prototype selection in either payload.
- Gaussian noise standard deviation 0.1, then independent coordinate erasure
  with probability 0.70; surviving coordinates are not rescaled.
- Three alignment policies: OFF, intact updates, impaired updates. The two ON
  policies exchange all ten prototypes after local learning at rounds 5, 10,
  15 and 20. Nonzero received rows replace the corresponding receiver rows and
  are normalized. Zero alignment rows retain their previous values.
- Fully zero task messages select a uniformly random class with a seeded
  fallback. None occurred. Nonzero ties use the first maximum.
- Paired task noise and erasure masks across designs, payloads and policies;
  alignment uses a separate random stream.
- All 10,000 test images per test point; 3,500 validation images per validation
  point. No new test-based selection. Test data were used in prior reports.

Saved head and receiver trajectories can be reused because task predictions
do not enter local learning or alignment, and the head loss does not depend
on the codebook. The new verifier replays task predictions independently and
checks the prior audited receiver states by hash.

## Round-20 results

Accuracy percent, mean +/- sample SD over three seeds. Round 20 is immediately
after a scheduled alignment exchange.

| Raw image embedding | OFF | ON / intact | ON / impaired |
| --- | ---: | ---: | ---: |
| No local learning | 73.42 +/- 0.52 | 73.42 +/- 0.52 | 28.15 +/- 0.69 |
| Tx clean learning | 71.65 +/- 0.46 | 71.96 +/- 0.52 | 27.48 +/- 1.64 |
| Tx blurred learning | 58.17 +/- 2.17 | 52.89 +/- 2.24 | 17.82 +/- 1.33 |
| Rx clean learning | 73.21 +/- 0.32 | 73.42 +/- 0.52 | 28.15 +/- 0.69 |
| Rx blurred learning | 68.70 +/- 0.39 | 73.42 +/- 0.52 | 28.15 +/- 0.69 |

| Unit image embedding | OFF | ON / intact | ON / impaired |
| --- | ---: | ---: | ---: |
| No local learning | 61.19 +/- 0.45 | 61.19 +/- 0.45 | 22.20 +/- 0.16 |
| Tx clean learning | 59.35 +/- 0.48 | 60.05 +/- 0.61 | 21.87 +/- 0.67 |
| Tx blurred learning | 48.25 +/- 1.87 | 43.83 +/- 1.32 | 15.23 +/- 0.67 |
| Rx clean learning | 60.86 +/- 0.77 | 61.19 +/- 0.45 | 22.20 +/- 0.16 |
| Rx blurred learning | 55.39 +/- 0.19 | 61.19 +/- 0.45 | 22.20 +/- 0.16 |

Intact exchange helps Rx blur but harms Tx blur under direct-image messaging.
Impaired unprotected replacement harms every condition here. This does not
establish that every possible realignment method would fail.

Raw embeddings have greater energy than unit prototypes: the no-learning
mean squared norm is 150.49, and Tx-blur round-20 mean squared norm is 240.56.
Consequently, raw versus prototype is not a matched-SNR comparison. At matched
unit energy, direct Tx-blur OFF accuracy improves over the prototype path
(48.25% versus 26.21%), whereas no-learning OFF accuracy falls (61.19% versus
66.67%). Neither message design is universally better.

Every design sends 128 float32 values per task (4,096 bits). Four alignment
exchanges add 163,840 payload bits (20 KiB), excluding framing and protection.

## Reproduce or verify

Run from the repository root with the saved local-learning caches and the
audited `direct_embedding_blur_v1` and `noisy_realignment_v1` outputs present:

```bash
uv sync --extra dev --extra report
uv run python -m semantic_drift.direct_noisy_cli
uv run python scripts/replay_recorded.py direct-channel
uv run python scripts/build_direct_noisy_report.py
```

The runner refuses to overwrite existing output. When the recorded output is
already present, run only the verifier and report builder after dependency
installation. For a fresh run, copy
`configs/drift/direct_noisy_realignment.yaml`, change `output_dir`, and pass
`--config your-copy.yaml`. The verifier/report builder target the canonical
recorded directory; adapt their `DATA`/`OUT` constants to examine a separate run.
Changing channel switches requires first producing and auditing a matching
source realignment run; this ablation inherits that source's protocol.

Historical protocols include absolute checksum paths from the recorded machine.
The portable wrapper in `scripts/replay_recorded.py` maps only that root to the
current checkout, without changing expected hashes, numerical code or manifests.
New audit files go under `tmp/verification/`; recorded audits are preserved.
See [the review guide](../START_HERE.md) for the supported commands.

## Evidence and checks

Evidence lives under
`outputs/cifar10-resnet18-pretrained-baseline/direct_noisy_realignment_v1/`:
`protocol.json`, `validation_complete.json`, per-split and combined metrics,
`summary.json`, and `audit.json`. Full per-seed values and mean accuracy across
rounds 1-20 are included. The audit independently replayed 3,780 rows comprising
25,515,000 repeated image evaluations, including 1,890 complete-test points.
These are repeated observations of the same images, not new distinct images.

Raw and unit clean decisions are mathematically equivalent; one repeated
validation decision differed at a float32 tie (seed 43, Tx blur, round 20,
impaired-alignment codebook). No such clean-control differences occurred on
test. The original numeric outputs are retained. Source artifacts were not
modified. Three seeds share one initial trained checkpoint; reported SD is
descriptive and no significance claim is made.

- [Six-page English PDF](../output/pdf/direct_embedding_noisy_realignment_report.pdf)
- [Accuracy trajectories](../output/figures/direct_noisy_realignment/direct_accuracy_vs_round.png)
- [Vector figure](../output/figures/direct_noisy_realignment/direct_accuracy_vs_round.svg)

The experiment, English report and recorded artifacts are included in the repository.
