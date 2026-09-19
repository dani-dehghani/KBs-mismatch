# Semantic Channel Simulation

## Revision 2: supervisor feedback

The [revised PDF](../phase3/semantic_channel_simulation.pdf) supersedes the
first channel report. It adds the L2-normalization and cosine formulas,
explicit data-split roles, full-test curves, and uniform random fallback for
zero received vectors. No misalignment experiment was performed.

The new sweep uses all 10,000 test images per condition, master seed 42,
23 erasure probabilities, 18 Gaussian noise powers, and one clean reference.
Noise power is the per-dimension variance, not the standard deviation.

| Condition | Test accuracy | Completely zero received messages |
| --- | ---: | ---: |
| Clean | 85.36% | 0 |
| Erasure probability 0.70 | 79.61% | 0 |
| Erasure probability 0.90 | 50.88% | 0 |
| Erasure probability 0.95 | 32.96% | 35 |
| Erasure probability 0.99 | 12.61% | 3,257 |
| Erasure probability 1.00 | 9.68% | 10,000 |
| Noise power 0.01 (std 0.1) | 85.20% | 0 |
| Noise power 0.04 (std 0.2) | 75.99% | 0 |
| Noise power 1.00 (std 1.0) | 21.71% | 0 |
| Noise power 100.00 (std 10.0) | 11.51% | 0 |

The fallback draws a uniform prototype index with a separate derived seed 43,
without observing the true label or transmitter decision. Zero messages stay
in the denominator. Expected chance accuracy is 10%; a finite random run need
not equal that exactly. The revised evaluator reproduces all three original
reference results below, because none had zero messages.

New evidence: `outputs/cifar10-resnet18-pretrained-baseline/channel_sweep/`.
Figures: `output/figures/channel_sweep/` (300-dpi PNG and vector SVG).
The JSON records actual split sizes, all class counts, tensor hashes and
channel/fallback RNG policies. The sweep rejects partial-test runs. The two
figures use common random draws across parameter settings and no smoothing.

Reproduction commands are in the README section "Revised channel report and
requested figures (seed 42)". The following sections document the original
three-point reference experiment and remain valid.

## Objective

Measure how two switchable channel impairments affect semantic decoding while
the transmitter and receiver still use identical aligned codebooks. This
isolates channel errors from semantic codebook drift.

## Signal path

1. The frozen ResNet-18 model maps each CIFAR-10 test image to a 128-dimensional
   embedding.
2. The transmitter selects the nearest normalized class prototype by cosine
   similarity.
3. That selected prototype is the semantic message sent through the channel.
4. The channel either preserves, perturbs, or erases components of the message.
5. The receiver selects the nearest prototype in its own aligned codebook by
   cosine similarity.

No test image or label is used to build or update either codebook.

## Channel modes

- **Clean:** message is transmitted unchanged; channel impairments are off.
- **Gaussian:** independent zero-mean Gaussian noise with standard deviation
  `0.1` is added to every message dimension.
- **Erasure:** every message dimension is independently set to zero with
  probability `0.7`.

All stochastic operations use seed 42. The same 10,000 CIFAR-10 test messages
are used in all modes.

## Results

| Metric | Clean | Gaussian (`std=0.1`) | Erasure (`p=0.7`) |
| --- | ---: | ---: | ---: |
| Test samples | 10,000 | 10,000 | 10,000 |
| Transmitter accuracy | 85.36% | 85.36% | 85.36% |
| Receiver accuracy | 85.36% | 85.20% | 79.61% |
| Transmitter/receiver agreement | 100.00% | 99.81% | 92.50% |
| Receiver prediction change rate | 0.00% | 0.19% | 7.50% |
| Observed erased dimensions | 0.00% | 0.00% | 70.03% |
| All-zero messages | 0.00% | 0.00% | 0.00% |

The 5.75 percentage-point drop from clean transmission to 70% erasure is a
channel effect, not codebook drift: the transmitter and receiver codebooks are
still exactly equal in this experiment.

## Reproduce

```bash
uv run semantic-channel \
  --config configs/baseline/cifar10.yaml \
  --checkpoint outputs/cifar10-resnet18-pretrained-baseline/best.pt \
  --codebook-dir outputs/cifar10-resnet18-pretrained-baseline/aligned_codebook \
  --modes clean gaussian erasure \
  --noise-std 0.1 \
  --erasure-probability 0.7
```

Machine-readable results are stored in
`outputs/cifar10-resnet18-pretrained-baseline/channel_simulation/metrics.csv`
and `summary.json`.
