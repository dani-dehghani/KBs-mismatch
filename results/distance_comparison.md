# Prototype distance comparison

The benchmark compares five fixed decision rules on the existing aligned
codebooks. It does not re-train the encoder, optimize metric-specific prototypes,
or introduce codebook drift. Seed: **42**; zero-message fallback seed: **43**.

## Main conclusion

Retain cosine under the declared reference criterion. Cosine and normalized
Euclidean tie at 84.63% validation mean accuracy in both experiments. They have
zero prediction disagreements across all evaluated validation/test conditions.
Correlation is close; Manhattan and Chebyshev have lower reference scores.
This does not establish a winner for every possible channel operating point.

## Two experiments

1. **Receiver only:** keep cosine image-to-prototype assignment at the transmitter;
   apply each candidate distance to exactly the same received messages.
2. **Matched endpoints:** apply the candidate distance both to image-to-prototype
   assignment and to receiver decoding. Different transmitter decisions can change
   clean accuracy without any semantic drift.

Each message is the selected normalized class prototype, not the raw image
embedding. Tx/Rx codebooks remain exactly equal, with training-derived means.

## Complete-test reference results

Each cell uses all **10,000 test images**, including all-zero messages.
Noise power is variance per component: power 0.01 means standard deviation 0.1.

| Experiment | Distance | Clean | Noise power 0.01 | Erasure 70% |
| --- | --- | ---: | ---: | ---: |
| Receiver only | Cosine | 85.36% | 85.20% | 79.61% |
| Receiver only | Euclidean | 85.36% | 85.20% | 79.61% |
| Receiver only | Manhattan | 85.36% | 84.93% | 70.44% |
| Receiver only | Chebyshev | 85.36% | 70.22% | 53.47% |
| Receiver only | Correlation | 85.36% | 85.21% | 79.48% |
| Matched endpoints | Cosine | 85.36% | 85.20% | 79.61% |
| Matched endpoints | Euclidean | 85.36% | 85.20% | 79.61% |
| Matched endpoints | Manhattan | 84.55% | 84.12% | 69.99% |
| Matched endpoints | Chebyshev | 80.17% | 66.32% | 51.47% |
| Matched endpoints | Correlation | 85.23% | 85.08% | 79.35% |

Correlation's receiver-only advantage at power 0.01 is a net **one image**
(85.21% versus 85.20%), not a supported claim of statistical superiority.
At total erasure, every method uses the same uniform random fallback and obtains
9.68% test accuracy (expected chance accuracy: 10%).

## Selection without selecting on test

The protocol was written before candidate scoring. The primary score is the
equal-weight mean validation accuracy on the three previously reported reference
conditions: clean, power 0.01 and 70% erasure. These weights are not a measured
distribution of channel conditions. They exclude arbitrary over-weighting from
the number or spacing of points in the full sweep.

All 5,000 validation images are evaluated at every condition. Selection is
persisted before test embeddings are computed. All tied methods are reported;
the first in the declared order is retained as the default.

| Distance | Receiver-only validation mean | Matched-endpoints validation mean |
| --- | ---: | ---: |
| Cosine | 84.63% | 84.63% |
| Euclidean | 84.63% | 84.63% |
| Manhattan | 81.49% | 80.75% |
| Chebyshev | 70.79% | 66.75% |
| Correlation | 84.50% | 84.41% |

The 45,000 training images trained the head and supplied prototype means.
Validation selected the checkpoint and now the distance rule. No model or
prototype is fitted on test images. However, the same test set was used in prior
reports, so these results are not from a newly untouched holdout.

## Distance definitions

For nonzero query `x` and class prototype `c`, use `u=x/||x||_2` and
`v=c/||c||_2` for **every** candidate. Select the smallest distance:

- Cosine: `1 - dot(u, v)`.
- Euclidean (L2): `sqrt(sum((u_j-v_j)^2))`.
- Manhattan (L1): `sum(abs(u_j-v_j))`.
- Chebyshev (L-infinity): `max(abs(u_j-v_j))`.
- Correlation: cosine distance after centering each vector across its components.

For unit vectors, squared Euclidean distance is twice cosine distance; their
rankings are mathematically identical. The implementation compares directly
computed values and records disagreements rather than forcing them to match.
There were zero such disagreements in this run.

Normalization preserves direction; it neither reconstructs erased dimensions
nor removes noise. Correlation additionally removes the component-wise mean.
All-zero queries use a shared random fallback. Constant nonzero queries also
use that fallback for correlation, where their centered direction is undefined.

Formulas follow the official SciPy documentation for
[cosine](https://docs.scipy.org/doc/scipy/reference/generated/scipy.spatial.distance.cosine.html),
[Euclidean](https://docs.scipy.org/doc/scipy/reference/generated/scipy.spatial.distance.euclidean.html),
[Manhattan](https://docs.scipy.org/doc/scipy/reference/generated/scipy.spatial.distance.cityblock.html),
[Chebyshev](https://docs.scipy.org/doc/scipy/reference/generated/scipy.spatial.distance.chebyshev.html),
and [correlation](https://docs.scipy.org/doc/scipy/reference/generated/scipy.spatial.distance.correlation.html).
The implementation uses PyTorch, without adding a SciPy dependency.

## Full robustness grid and comparability

There are 42 channel conditions: one clean, 23 erasure rates (0 to 1 in steps of
0.05, plus 0.97 and 0.99), and 18 Gaussian powers
`[0, 0.0001, 0.0004, 0.001, 0.0025, 0.005, 0.01, 0.02, 0.04, 0.08, 0.16,
0.32, 0.64, 1, 2, 4, 10, 100]`.

Every condition/method uses common seed-42 CPU draws. Erasure masks are nested;
noise uses the same standard-normal draws scaled by the standard deviation.
In the matched-endpoint experiment, selected prototypes may differ, but masks
and additive noise draws stay the same at each image position.

The figures use common 0-100% vertical axes. Noise power has a clearly labeled
linear-to-logarithmic horizontal scale. Lines connect measured points; there
are no estimated uncertainty bands. Chebyshev's erasure curve is non-monotonic;
this observation does not mean that erasure generally improves communication.

The revised figures make cosine visible as a teal line, with Euclidean shown by
open squares on the exact same path. Under each main panel, a small panel shows
Euclidean and correlation accuracy minus cosine accuracy, in percentage points.
Zero means equal accuracy; positive values mean higher accuracy than cosine.
The detail panels share the same focused vertical scale across both figures.
They show measured differences, not shifted accuracy curves or uncertainty bands.
All five methods remain in the main panels; no experiment values were changed.

All 42 cosine test-condition correct counts exactly reproduce the earlier
channel-sweep results. Raw rows also record Tx/Rx agreement and paired corrections
versus cosine. The report builder checks coverage, unique result keys, exact
accuracy numerators/denominators, validation scores and paired-count identities.

## Reproduce

From the repository root after pulling Git LFS files:

```bash
uv sync --extra dev --extra report
uv run python -m semantic_drift.distance_benchmark --seed 42 --device cpu
uv run python scripts/build_distance_report.py
uv run pytest
uv run ruff check .
```

The benchmark stores `protocol.json`, `validation_selection.json`, `metrics.csv`
and `summary.json` under
`outputs/cifar10-resnet18-pretrained-baseline/distance_comparison/`.
There are 840 unique rows: 2 splits x 2 experiments x 42 settings x 5 distances.
The protocol includes checkpoint and codebook hashes; summary coverage includes
label/embedding hashes and per-class sample counts.

The PDF is `output/pdf/distance_comparison_report.pdf`. Both comparative figures
are available as PNG and SVG under `output/figures/distance_comparison/`.
The original channel report and baseline outputs are unchanged.

## Scope and limitations

This is a single trained checkpoint and a single channel seed, not a multi-seed
estimate or a statistical-significance claim. Small differences need repeated
channel seeds and, if generalizing across training runs, multiple trained models.
The comparison fixes the existing class-mean prototypes rather than optimizing
each method separately. Unnormalized L1/L-infinity, Mahalanobis/learned distances,
mask-aware erasure decoding and metric-specific prototype fitting are not tested.
Choose an application-relevant operating region and validation criterion before
using these exploratory test curves to propose a new method.
