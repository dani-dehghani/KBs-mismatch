SEMANTIC CHANNEL EXPLORER — ENGLISH EDITION

Extract the ZIP, then open channel_explorer.html in a modern WebGL-capable browser.
Everything is embedded. No installation, Python, internet or server is required.
Do not open scripts/channel_explorer_en.html: that is an unbuilt source template.
The ready-to-use file is output/interactive_en/channel_explorer.html.
GitHub's file preview does not execute HTML: download the ZIP before opening it.

Choose a comparison, task payload, local-learning condition, noise level and
realignment policy. Realignment is always selectable: choose OFF, ON / intact
updates, ON / impaired updates, or All three policies (compare).
Checkboxes above the plot show/hide individual cases. At most three surfaces
are compared at a time so that measured points remain inspectable.

Drag to rotate and scroll to zoom. Hover a point to see all settings, accuracy,
three-seed counts, sample SD, all-zero messages and alignment-event status.
Click to pin a point, or use the Round and Erasure selectors beneath the chart.
Download PNG exports the current plot. Download selected data exports all grid
points of the visible cases as CSV, including each seed's counts.

Noise values 0.1 and 0.01 are STANDARD DEVIATIONS; their powers before erasure
are 0.01 and 0.0001. Each seed uses all 10,000 CIFAR-10 test images per point.
These are saved results, not a live simulation or a new untouched test set.
The three seeds share the initial trained model. SD is not a confidence interval.

Rebuild from the repository root:
  uv sync --extra dev --extra report
  uv run python scripts/build_channel_explorer.py

Data: outputs/cifar10-resnet18-pretrained-baseline/channel_surface_v1/metrics.csv
The companion provenance JSON contains hashes and build coverage.
