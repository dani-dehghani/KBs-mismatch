"""Build a portable offline scientific figure from verified, measured results."""

import csv
import json
import statistics
import zipfile
from pathlib import Path

from semantic_drift.drift_data import file_hash, write_json

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "outputs/cifar10-resnet18-pretrained-baseline/channel_surface_v1"
OUT = ROOT / "output/interactive_en/channel_explorer.html"


def main():
    audit = json.loads((DATA / "audit.json").read_text())
    assert audit["passed"]
    assert file_hash(DATA / "metrics.csv") == audit["metrics_sha256"]
    assert file_hash(DATA / "summary.json") == audit["summary_sha256"]
    summary = json.loads((DATA / "summary.json").read_text())
    keyed = {}
    with (DATA / "metrics.csv").open() as f:
        for r in csv.DictReader(f):
            key = (
                r["payload"],
                r["condition"],
                r["method"],
                float(r["noise_std"]),
                int(r["round"]),
                float(r["erasure"]),
            )
            keyed.setdefault(key, {})[int(r["seed"])] = (
                int(r["correct"]),
                int(r["zero_task_messages"]),
            )
    packed = {}
    for r in summary:
        key = tuple(
            r[k] for k in ("payload", "condition", "method", "noise_std", "round", "erasure")
        )
        trials = keyed[key]
        counts = [trials[s][0] for s in (42, 43, 44)]
        percentages = [n / 100 for n in counts]
        assert abs(statistics.mean(percentages) - r["mean_accuracy_percent"]) < 1e-10
        assert abs(statistics.stdev(percentages) - r["sample_sd_pp"]) < 1e-10
        series = "|".join(map(str, key[:4]))
        grid = packed.setdefault(series, [None] * 231)
        idx = round(r["erasure"] * 10) * 21 + r["round"]
        assert grid[idx] is None
        grid[idx] = counts + [trials[s][1] for s in (42, 43, 44)]
    assert len(packed) == 90 and all(all(p is not None for p in grid) for grid in packed.values())
    template = ROOT / "scripts/channel_explorer_en.html"
    library = ROOT / "third_party/plotly-2.35.2.min.js"
    html = template.read_text()
    html = html.replace("/*__PLOTLY__*/", library.read_text().replace("</script>", "<\\/script>"))
    html = html.replace("/*__DATA__*/{}", json.dumps(packed, separators=(",", ":")))
    html = html.replace("__SOURCE_HASH__", audit["metrics_sha256"])
    OUT.parent.mkdir(parents=True, exist_ok=True)
    OUT.write_text(html)
    write_json(
        OUT.with_suffix(".provenance.json"),
        {
            "source_metrics_sha256": audit["metrics_sha256"],
            "source_summary_sha256": audit["summary_sha256"],
            "html_sha256": file_hash(OUT),
            "plotly_sha256": file_hash(library),
            "template_sha256": file_hash(template),
            "surfaces": 90,
            "grid_points": 20790,
            "per_seed_counts_verified": 62370,
            "accuracy": "Each seed correct/10000 * 100; mean and sample SD from three seeds.",
            "network_dependencies": False,
            "language": "English",
        },
    )
    with zipfile.ZipFile(
        ROOT / "output/channel_explorer_english.zip", "w", zipfile.ZIP_DEFLATED
    ) as archive:
        for path in (OUT, OUT.with_suffix(".provenance.json"), OUT.parent / "README.txt"):
            archive.write(path, path.name)
    print(f"Built {OUT}: {OUT.stat().st_size:,} bytes; 90 measured surfaces, no network dependency")


if __name__ == "__main__":
    main()
