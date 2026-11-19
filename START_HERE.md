# Review and reproduce the research

## 1. Review the results without installing Python

- [Download the English offline explorer](https://github.com/dani-dehghani/KBs-mismatch/releases/download/research-results-2026-11-07-v2/channel_explorer_english.zip).
  Extract it and open `channel_explorer.html` in a modern browser. GitHub's
  file preview does not execute HTML. This works offline after download.
  Open the generated file under `output/interactive_en/`; HTML files in
  `scripts/` are source templates and are not the deliverable.
- [Latest English 3D report](output/pdf/channel_erasure_3d_report.pdf), including
  the clean-versus-blurred training comparison table.
- [All English reports](output/pdf/), from the baseline to direct-image messages.
- [Release downloads](https://github.com/dani-dehghani/KBs-mismatch/releases/tag/research-results-2026-11-07-v2)
  provide the English report bundle, explorer and static figures/data ZIP.

In the explorer, choose **Realignment → ON / intact updates** or
**ON / impaired updates** to view one policy. Choose **All three policies
(compare)** for OFF/intact/impaired together. Other selectors compare noise,
payload, learning endpoint or clean/blurred training. Use the checkboxes to
hide cases. Hover points for settings, counts, accuracy and sample SD; click
to pin, or inspect with the Round/Erasure selectors. CSV/PNG exports are built in.

The two noise values are standard deviations, **0.1 and 0.01**, not powers.
Each accuracy uses all 10,000 CIFAR-10 test images per seed. Three seeds share
one initial model. The test set was used in earlier phases; this is a descriptive
comparison, not an untouched holdout or a claim of statistical significance.

## 2. Download the complete recorded project

Install Git, [Git LFS](https://git-lfs.com/), Python 3.11+ and
[uv](https://docs.astral.sh/uv/). Then run:

```bash
git lfs install
git clone https://github.com/dani-dehghani/KBs-mismatch.git
cd KBs-mismatch
git lfs pull
python3 scripts/verify_download.py
uv sync --extra dev --extra report
```

On Windows, use `python` or `py` instead of `python3` as appropriate. These
commands run from the repository root. The dataset, trained checkpoint,
codebooks, local-learning snapshots, receiver states and canonical frozen
features are included through LFS. **GitHub's Download ZIP is not a substitute
for `git lfs pull`: it may contain small pointer files instead of large data.**
The checksum verifier reports missing/changed files and detects these pointers.

Recorded data are about 1 GiB; allow additional disk space for Git's LFS cache
and the Python environment. Install dependencies with `uv sync` on your own
platform. The old optional macOS environment archive is not needed.

## 3. Rebuild figures and verify the download

No model training or feature extraction is needed for these commands:

```bash
uv run pytest
uv run ruff check .
uv run python scripts/build_channel_explorer.py
uv run python scripts/build_channel_surface_report.py
```

The explorer is written to `output/interactive_en/`, with a portable ZIP at
`output/channel_explorer_english.zip`. The PDF is written to
`output/pdf/channel_erasure_3d_report.pdf`. Other English report builders are
listed in the [main README](README.md#generate-the-pdf-reports).
Figures use stored measurements. Rebuilding a report does not repeat training.

`scripts/verify_download.py` checks the byte size and SHA-256 of the published
inventory; it does not replay predictions. Use the following separate commands
for independent numerical checks of the recorded experiments:

```bash
uv run python scripts/replay_recorded.py local
uv run python scripts/replay_recorded.py direct
uv run python scripts/replay_recorded.py prototype-channel
uv run python scripts/replay_recorded.py direct-channel
uv run python scripts/replay_recorded.py surface
```

These can take substantially longer than viewing/building figures. The wrapper
runs the unchanged verifier scripts, resolving historical absolute **checksum
paths** into the current checkout. It does not change expected hashes or
numerical algorithms. New audits are written under `tmp/verification/`, keeping
the recorded audit chain intact. The surface verifier reconstructs every
receiver state and replays a stratified subset of predictions, as stated in
its audit; it does not replay all 62,370 prediction rows.

Dependencies are locked in `uv.lock`. Numerical differences can occur across
PyTorch versions/platforms near decision boundaries; exact replay audits fail
instead of silently accepting different predictions. The original canonical
frozen features are supplied to avoid platform-dependent feature extraction.

## 4. Train a new experiment

The saved model is already trained. For a new baseline, use a separate directory:

```bash
uv run semantic-drift --config configs/baseline/cifar10.yaml --output-dir outputs/my-baseline
```

The baseline uses a pretrained frozen ResNet-18 and trains the small projection
and classifier head. The README documents building the initial codebooks,
channel switches and all subsequent experiments. Local-learning parameters
are in `configs/drift/cifar10_blur.yaml`; noise/erasure/realignment settings are
in `configs/drift/noisy_realignment.yaml`.

For new local-learning experiments, copy the YAML and change both `output_dir`
and `cache_dir`. For dependent experiments, point their copied configurations
to your new upstream run and choose new output directories. Preserve the
canonical outputs: downstream provenance hashes depend on them. The 3D runner
uses a fixed, recorded protocol; modifying its grid is a new experiment and
requires a separate output directory and a new audit.

## What is intentionally excluded

Personal Persian explanation files, personal notes, duplicate downloads,
temporary renders, virtual environments and machine caches are excluded.
The canonical frozen-feature cache is an explicit exception because it supports
exact recorded-result replay. The original project brief and English scientific
reports are retained. Removing previously tracked Persian files from the current
tree does not rewrite old Git history.

## New: Experiment 2 - drift-metric comparison

- [Eight-page English report](output/pdf/drift_metric_comparison_report.pdf)
- [Results, limitations and exact reproduction commands](docs/experiment2_results.md)
- [Prespecified metric and threshold rules](docs/experiment2_protocol.md)
- [Standalone scientific figures](output/figures/drift_metric_comparison)

The report compares ten signals on the saved clean-channel trajectories. It does
not change earlier head/codebook training, channel results or interactive plots.
