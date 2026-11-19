# Experiment 2 - drift metrics and threshold detection

[English report](../output/pdf/drift_metric_comparison_report.pdf) | [Protocol](experiment2_protocol.md) | [Evidence](../outputs/cifar10-resnet18-pretrained-baseline/drift_metric_comparison_v1) | [Figures](../output/figures/drift_metric_comparison)

This is a clean-channel, no-realignment replay of the saved local-learning study.
It compares six cross-endpoint diagnostics and four receiver-observable signals,
for both prototype task messages and direct image embeddings. It is different
from the earlier five-distance comparison of class decoding rules.

## Main finding

The validation-selected receiver alarm is **KL divergence of current receiver
class usage from its aligned validation reference**. It uses predicted classes,
not true labels. Alarm when the signal is strictly greater than the frozen threshold.

| Full test evaluation | Prototype messages | Direct embeddings |
| --- | ---: | ---: |
| Frozen threshold | 0.007939512421764498 | 0.016634678889833658 |
| True positives / false negatives | 36 / 0 | 35 / 0 |
| False positives / true negatives | 0 / 264 | 3 / 262 |
| False-alarm rate | 0.00% | 1.13% |
| Missed-detection rate | 0.00% | 0.00% |
| Detected episodes | 3 of 3 | 3 of 3 |
| Mean detection delay | 0 rounds | 0 rounds |
| Pooled Spearman with task error | 0.852 | 0.839 |

These counts refer to condition-seed-rounds, not individual images. Every accuracy
uses all 10,000 test images. Each payload contributes 300 rounds after excluding
round 0. A positive event is a drop of at least **5 percentage points** from that
split's aligned accuracy. Detection at onset does not mean prediction in advance.
All positive episodes in this run are Tx-learning/blur trajectories.

Prototype distance can increase while task accuracy remains unchanged. The
validation-selected prototype-L2 operating point misses 21/36 positive rounds and
has a seven-round delay in the primary prototype-message experiment. This is why
geometric drift alone is insufficient as a task-failure alarm. L2 and cosine have
the same selected primary confusion counts; no meaningful superiority is claimed.

Receiver usage KL is not universally reliable: class-prior change can trigger it
without task degradation, and class-balanced mistakes can leave it unchanged.
Three seeds share one initialization and the same data partitions; repeated rounds
and images are dependent. This test set has been used in earlier phases. Thresholds
are calibrated on 3,500 validation images and frozen before new test metric scoring;
the same drift trajectories, rather than unseen drift seeds, are evaluated on test.
The original checkpoint used the full 5,000 validation images before their later
3,500/1,000/500 split. No noise robustness or online corrective loop is claimed.

## Reproduce

From the repository root after `git lfs install` and `git lfs pull`:

```bash
uv sync --extra dev --extra report
# Verify the recorded experiment without retraining:
uv run python scripts/verify_drift_metrics.py
# Regenerate the English PDF and all scientific figures:
uv run python scripts/build_drift_metric_report.py
# Recompute scores and thresholds into an unused directory:
uv run python -m semantic_drift.drift_metric_cli --output tmp/experiment2_replay
uv run python scripts/verify_drift_metrics.py --output tmp/experiment2_replay
```

The runner refuses to overwrite any existing result directory, verifies input
hashes, and records a validation-selection lock before test scoring. It uses the
recorded CPU feature caches and trajectories; no training or data download occurs
in this phase. Noise/erasure/realignment configurations are rejected in this runner.

`metrics.json` and `metrics.csv` contain all 1,260 accuracy/metric observations.
`validation_selection.json` contains thresholds, candidate grids, reference class
histogram and validation-only rankings. `summary.json` includes Pearson/Spearman,
AUROC, confusion counts and episode timing, both pooled and per seed/condition.
`threshold_curves.csv` has 8,076 validation-grid operating points. `audit.json`
records the independent full replay and checksum verification.

The report includes four main figures. Two additional standalone figures show
**delay versus threshold for all ten metrics**, one per payload. Dotted curves give
detected episodes; undefined delay is retained for missed episodes.

The next experiment should validate this signal on new local-learning trajectories
and smaller realistic message windows, then test a receiver-side trigger and measure
correction benefit versus communication cost. Those are not implemented here.
