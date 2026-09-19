"""Export the two requested seed-42 full-test channel figures from recorded rows."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parents[1]
DEFAULT_SOURCE = ROOT / "outputs/cifar10-resnet18-pretrained-baseline/channel_sweep/summary.json"
DEFAULT_OUTPUT = ROOT / "output/figures/channel_sweep"
TEAL = "#087F8C"
NAVY = "#102A43"


def plot_sweep(source: Path = DEFAULT_SOURCE, output: Path = DEFAULT_OUTPUT) -> None:
    evidence = json.loads(source.read_text())
    if not evidence["full_test_set"] or evidence["seed"] != 42:
        raise ValueError("These report figures require seed 42 and the complete test set.")
    if not all(r["samples"] == 10000 for r in evidence["results"]):
        raise ValueError("Every plotted point must cover all 10,000 CIFAR-10 test images.")
    output.mkdir(parents=True, exist_ok=True)
    clean = next(r for r in evidence["results"] if r["mode"] == "clean")
    baseline = clean["receiver_accuracy"] * 100
    plt.rcParams.update(
        {
            "font.family": "DejaVu Sans",
            "font.size": 11,
            "axes.spines.top": False,
            "axes.spines.right": False,
            "svg.fonttype": "none",
            "pdf.fonttype": 42,
        }
    )
    for mode, field, name, title in [
        (
            "erasure",
            "erasure_probability",
            "accuracy_vs_erasure_rate",
            "Test accuracy vs erasure rate",
        ),
        (
            "gaussian",
            "noise_power_per_dimension",
            "accuracy_vs_noise_power",
            "Test accuracy vs noise power",
        ),
    ]:
        rows = sorted((r for r in evidence["results"] if r["mode"] == mode), key=lambda r: r[field])
        x = [r[field] * (100 if mode == "erasure" else 1) for r in rows]
        y = [100 * r["receiver_accuracy"] for r in rows]
        fig, ax = plt.subplots(figsize=(9.0, 5.9))
        fig.subplots_adjust(left=0.105, right=0.97, top=0.79, bottom=0.23)
        fig.text(0.105, 0.945, title, fontsize=19, fontweight="bold", color=NAVY)
        fig.text(
            0.105,
            0.897,
            "CIFAR-10 | all 10,000 test images per point | seed = 42",
            fontsize=11,
            color="#465768",
        )
        ax.plot(
            x,
            y,
            color=TEAL,
            marker="o",
            markersize=4.5,
            linewidth=2.2,
            label="Receiver accuracy",
            zorder=3,
        )
        ax.axhline(
            baseline,
            color="#4A5568",
            linestyle="--",
            linewidth=1.2,
            label=f"Clean reference: {baseline:.2f}%",
        )
        ax.axhline(
            10,
            color="#78828D",
            linestyle=":",
            linewidth=1.3,
            label="Uniform-guess expectation: 10%",
        )
        ax.set_ylim(0, 100)
        ax.set_yticks(range(0, 101, 20))
        ax.set_ylabel("Receiver test accuracy (%)")
        ax.grid(axis="y", color="#DFE5EB", linewidth=0.7)
        ax.legend(
            loc="lower left",
            bbox_to_anchor=(0, 1.005),
            ncol=2,
            fontsize=9,
            frameon=False,
            borderaxespad=0,
        )
        if mode == "erasure":
            ax.set_xlim(0, 100)
            ax.set_xticks(range(0, 101, 10))
            ax.set_xlabel("Per-dimension erasure probability (%)", labelpad=9)
            reference = next(r for r in rows if r[field] == 0.7)
            ax.annotate(
                f"70% erasure: {100 * reference['receiver_accuracy']:.2f}%",
                xy=(70, 100 * reference["receiver_accuracy"]),
                xytext=(32, 57),
                arrowprops={"arrowstyle": "-", "color": TEAL},
                color=NAVY,
                fontsize=10,
            )
            ax.annotate(
                f"100%: {y[-1]:.2f}%",
                xy=(100, y[-1]),
                xytext=(77, 29),
                arrowprops={"arrowstyle": "-", "color": TEAL},
                color=NAVY,
                fontsize=10,
            )
            note = (
                "All-zero received vectors: uniform random prototype selection.\n"
                "One realization per rate; common random masks; lines connect evaluated points."
            )
        else:
            ax.set_xscale("symlog", linthresh=0.0001, linscale=0.5)
            ax.set_xlim(0, 100)
            ax.set_xticks(
                [0, 0.0001, 0.001, 0.01, 0.1, 1, 10, 100],
                ["0", "0.0001", "0.001", "0.01", "0.1", "1", "10", "100"],
            )
            ax.set_xlabel(r"Noise power per dimension $P_n = \sigma^2$ (linear units)", labelpad=9)
            reference = min(rows, key=lambda r: abs(r[field] - 0.01))
            ax.annotate(
                f"Power 0.01 (std 0.1): {100 * reference['receiver_accuracy']:.2f}%",
                xy=(0.01, 100 * reference["receiver_accuracy"]),
                xytext=(0.0003, 57),
                arrowprops={"arrowstyle": "-", "color": TEAL},
                color=NAVY,
                fontsize=10,
            )
            note = (
                "Horizontal scale: linear from 0 to 0.0001, logarithmic above 0.0001.\n"
                "One realization per power; common Gaussian draws; no uncertainty band estimated."
            )
        fig.text(0.105, 0.08, note, fontsize=9, linespacing=1.6, color="#465768")
        for suffix in ("png", "svg"):
            fig.savefig(output / f"{name}.{suffix}", dpi=300, facecolor="white")
        plt.close(fig)
    print(output)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, default=DEFAULT_SOURCE)
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT)
    args = parser.parse_args()
    plot_sweep(args.source, args.output_dir)
