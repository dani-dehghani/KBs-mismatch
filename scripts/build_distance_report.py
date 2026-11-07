"""Build a source-backed PDF and static figures for the distance comparison."""

from __future__ import annotations

import json
import math
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from build_channel_report import NAVY, TEAL, p, table
from reportlab.platypus import Image, PageBreak, Preformatted, SimpleDocTemplate, Spacer

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "outputs/cifar10-resnet18-pretrained-baseline/distance_comparison"
FIGURES = ROOT / "output/figures/distance_comparison"
OUTPUT = ROOT / "output/pdf/distance_comparison_report.pdf"
METRICS = ("cosine", "euclidean", "manhattan", "chebyshev", "correlation")
LABELS = dict(
    zip(
        METRICS,
        ["Cosine", "Euclidean (L2)", "Manhattan (L1)", "Chebyshev (L-infinity)", "Correlation"],
        strict=True,
    )
)
EXPERIMENTS = ("receiver_only", "matched_endpoints")
CONDITIONS = ("clean", "gaussian:0.01", "erasure:0.7")


def pct(value):
    return f"{100 * value:.2f}%"


def row_for(evidence, experiment, metric, condition, split="test"):
    return next(
        r
        for r in evidence["results"]
        if r["experiment"] == experiment
        and r["metric"] == metric
        and r["condition"] == condition
        and r["split"] == split
    )


def verify(evidence):
    protocol = evidence["protocol"]
    assert protocol["seed"] == 42
    assert protocol["metrics"] == list(METRICS)
    assert protocol["experiments"] == list(EXPERIMENTS)
    assert protocol["dataset_sizes"] == {"train": 45000, "validation": 5000, "test": 10000}
    assert protocol["transmitter_sha256"] == protocol["receiver_sha256"]
    assert len(protocol["conditions"]) == 42
    rows = evidence["results"]
    assert len(rows) == 840
    keys = {(r["split"], r["experiment"], r["metric"], r["condition"]) for r in rows}
    assert len(keys) == 840
    for r in rows:
        assert r["samples"] == (10000 if r["split"] == "test" else 5000)
        assert r["receiver_accuracy"] == r["receiver_correct"] / r["samples"]
        base = row_for(evidence, r["experiment"], "cosine", r["condition"], r["split"])
        assert r["receiver_correct"] - base["receiver_correct"] == (
            r["corrected_cosine_errors"] - r["lost_cosine_correct"]
        )
    for experiment in EXPERIMENTS:
        for metric in METRICS:
            expected = (
                sum(
                    row_for(evidence, experiment, metric, c, "validation")["receiver_correct"]
                    for c in CONDITIONS
                )
                / 15000
            )
            actual = evidence["selection"][experiment]["validation_mean_accuracy"][metric]
            assert abs(expected - actual) < 1e-12
    assert evidence["coverage"]["test"]["class_counts"] == [1000] * 10
    assert all(
        r["receiver_correct"] == 968 and r["all_zero_messages"] == 10000
        for r in rows
        if r["split"] == "test" and r["condition"] == "erasure:1"
    )


def plot_comparisons(evidence):
    FIGURES.mkdir(parents=True, exist_ok=True)
    plt.rcParams.update(
        {
            "font.family": "DejaVu Sans",
            "font.size": 10,
            "axes.spines.top": False,
            "axes.spines.right": False,
            "svg.fonttype": "none",
        }
    )
    colors = dict(
        zip(METRICS, ["#087F8C", "#273C75", "#D17A00", "#B23A48", "#7A4DA8"], strict=True)
    )
    markers = dict(zip(METRICS, ["o", "s", "^", "v", "D"], strict=True))
    # Main curves keep their original coordinates. Small differences get their
    # own explicitly labeled axis instead of artificial offsets or jitter.
    test_rows = [r for r in evidence["results"] if r["split"] == "test"]
    cosine = {(r["experiment"], r["condition"]): r for r in test_rows if r["metric"] == "cosine"}
    for r in test_rows:
        if r["metric"] == "euclidean":
            assert (
                r["receiver_correct"] == cosine[r["experiment"], r["condition"]]["receiver_correct"]
            )
    largest_gap = max(
        abs(
            100
            * (
                r["receiver_accuracy"]
                - cosine[r["experiment"], r["condition"]]["receiver_accuracy"]
            )
        )
        for r in test_rows
        if r["metric"] == "correlation"
    )
    detail_limit = max(0.1, math.ceil(largest_gap * 10) / 10)
    for mode, field, stem, xlabel in [
        (
            "erasure",
            "erasure_probability",
            "accuracy_vs_erasure_rate",
            "Per-dimension erasure probability (%)",
        ),
        (
            "gaussian",
            "noise_power_per_dimension",
            "accuracy_vs_noise_power",
            r"Noise power per dimension $P_n = \sigma^2$ (linear units)",
        ),
    ]:
        fig = plt.figure(figsize=(9.2, 10.0))
        outer = fig.add_gridspec(2, 1, left=0.11, right=0.97, top=0.785, bottom=0.15, hspace=0.42)
        main_axes, detail_axes = [], []
        fig.text(
            0.105,
            0.957,
            "Accuracy vs " + ("erasure rate" if mode == "erasure" else "noise power"),
            fontsize=20,
            fontweight="bold",
            color="#102A43",
        )
        fig.text(
            0.105,
            0.919,
            "All 10,000 CIFAR-10 test images per point | seed = 42",
            fontsize=11,
            color="#465768",
        )
        fig.text(
            0.11,
            0.826,
            "Cosine and Euclidean coincide exactly; small panels separate the close curves.",
            fontsize=10,
            color="#465768",
        )
        for panel, experiment, title in zip(
            range(2),
            EXPERIMENTS,
            [
                "A. Receiver only (transmitter remains cosine)",
                "B. Same metric at transmitter and receiver",
            ],
            strict=True,
        ):
            grid = outer[panel].subgridspec(2, 1, height_ratios=[2.8, 1], hspace=0.2)
            ax = fig.add_subplot(grid[0])
            detail = fig.add_subplot(grid[1], sharex=ax)
            main_axes.append(ax)
            detail_axes.append(detail)
            curves = {}
            for metric in METRICS:
                rows = sorted(
                    (
                        r
                        for r in evidence["results"]
                        if r["split"] == "test"
                        and r["experiment"] == experiment
                        and r["metric"] == metric
                        and r["mode"] == mode
                    ),
                    key=lambda r: r[field],
                )
                x = [r[field] * (100 if mode == "erasure" else 1) for r in rows]
                y = [100 * r["receiver_accuracy"] for r in rows]
                curves[metric] = (x, y, rows)
            # Draw cosine on top so its teal path remains identifiable. L2 is
            # displayed by open squares at other measured x positions because
            # its connecting path is exactly the cosine path.
            for metric in ("manhattan", "chebyshev", "correlation", "cosine", "euclidean"):
                x, y, rows = curves[metric]
                ax.plot(
                    x,
                    y,
                    label=LABELS[metric],
                    color=colors[metric],
                    marker=markers[metric],
                    markersize=5 if metric == "euclidean" else 4,
                    markerfacecolor="white" if metric == "euclidean" else colors[metric],
                    markevery=(METRICS.index(metric), 5),
                    linewidth=2,
                    linestyle="None"
                    if metric == "euclidean"
                    else (":" if metric == "correlation" else "-"),
                    zorder={"cosine": 5, "euclidean": 6, "correlation": 4}.get(metric, 3),
                )
            # A common +/- detail scale is used for both experiments and figures.
            detail.axhline(0, color=colors["cosine"], linewidth=1.5)
            for metric in ("euclidean", "correlation"):
                x, _, rows = curves[metric]
                gap = [
                    100
                    * (
                        r["receiver_correct"]
                        - cosine[experiment, r["condition"]]["receiver_correct"]
                    )
                    / r["samples"]
                    for r in rows
                ]
                detail.plot(
                    x,
                    gap,
                    color=colors[metric],
                    marker=markers[metric],
                    markerfacecolor="white" if metric == "euclidean" else colors[metric],
                    markersize=3.5,
                    markevery=(1 if metric == "euclidean" else 3, 5),
                    linewidth=1.5,
                    linestyle="--" if metric == "euclidean" else "-",
                )
            detail.set_ylim(-detail_limit, detail_limit)
            detail.set_yticks([-detail_limit, 0, detail_limit])
            detail.set_ylabel("Gap vs cosine\n(percentage points)", fontsize=9)
            detail.text(
                0.018,
                0.84,
                "Cosine = 0; Euclidean = 0",
                transform=detail.transAxes,
                fontsize=9,
                color=colors["cosine"],
                va="top",
            )
            detail.grid(axis="y", color="#DFE5EB", linewidth=0.7)
            ax.axhline(10, color="#75808A", linestyle=":", linewidth=1)
            ax.set_title(title, loc="left", fontsize=11, pad=8, color="#102A43")
            ax.set_ylim(0, 100)
            ax.set_yticks(range(0, 101, 20))
            ax.set_ylabel("Test accuracy (%)")
            ax.grid(axis="y", color="#DFE5EB", linewidth=0.7)
            ax.tick_params(axis="x", labelbottom=False)
            if mode == "erasure":
                detail.set_xlim(0, 100)
                detail.set_xticks(range(0, 101, 10))
                note = "Main panels: dotted horizontal line = 10% random-guess expectation."
            else:
                detail.set_xscale("symlog", linthresh=0.0001, linscale=0.5)
                detail.set_xlim(0, 100)
                detail.set_xticks(
                    [0, 0.0001, 0.001, 0.01, 0.1, 1, 10, 100],
                    ["0", "0.0001", "0.001", "0.01", "0.1", "1", "10", "100"],
                )
                note = "X axis: linear below 0.0001, logarithmic above."
        detail_axes[-1].set_xlabel(xlabel, labelpad=8)
        handles, labels = main_axes[0].get_legend_handles_labels()
        ordered = {label: handle for label, handle in zip(labels, handles, strict=True)}
        fig.legend(
            [ordered[LABELS[m]] for m in METRICS],
            [LABELS[m] for m in METRICS],
            loc="upper left",
            bbox_to_anchor=(0.096, 0.898),
            ncol=3,
            fontsize=10,
            frameon=False,
        )
        fig.text(
            0.105,
            0.053,
            "Details: only Euclidean and correlation minus cosine; positive = higher accuracy.\n"
            + note
            + "\nSingle seed; original data unchanged; no artificial curve offsets.",
            fontsize=9,
            color="#465768",
            linespacing=1.5,
        )
        for suffix in ("png", "svg"):
            fig.savefig(FIGURES / f"{stem}.{suffix}", dpi=240, facecolor="white")
        plt.close(fig)


def formulas():
    directory = ROOT / "tmp/pdfs/distance_comparison"
    directory.mkdir(parents=True, exist_ok=True)
    target = directory / "formulas.png"
    lines = [
        r"$u=x/\|x\|_2,\quad v=c_k/\|c_k\|_2,\quad \hat k=\arg\min_k d(u,v)$",
        r"$d_{\rm cosine}=1-u^Tv,\qquad d_{\rm L2}=\sqrt{\sum_j(u_j-v_j)^2}$",
        r"$d_{\rm L1}=\sum_j|u_j-v_j|,\qquad d_{\infty}=\max_j|u_j-v_j|$",
        r"$d_{\rm corr}=1-\frac{(u-\bar u\mathbf{1})^T(v-\bar v\mathbf{1})}"
        r"{\|u-\bar u\mathbf{1}\|_2\|v-\bar v\mathbf{1}\|_2}$",
        r"$\|u-v\|_2^2=2(1-u^Tv)=2d_{\rm cosine}\quad (\|u\|_2=\|v\|_2=1)$",
    ]
    fig = plt.figure(figsize=(8.3, 3.3))
    for i, line in enumerate(lines):
        fig.text(0.01, 0.89 - 0.19 * i, line, fontsize=15, color="#102A43", va="center")
    fig.savefig(target, dpi=240, facecolor="white")
    plt.close(fig)
    return Image(str(target), width=499, height=198)


def footer(canvas, doc):
    canvas.setStrokeColor(TEAL)
    canvas.line(48, 46, 547, 46)
    canvas.setFont("Helvetica", 8)
    canvas.setFillColor(NAVY)
    canvas.drawString(48, 32, "KBs Mismatch | Distance comparison | Seed 42")
    canvas.drawRightString(547, 32, str(doc.page))


def main():
    evidence = json.loads((DATA / "summary.json").read_text())
    verify(evidence)
    plot_comparisons(evidence)
    selected = evidence["selection"]
    assert all(selected[e]["tied_best"] == ["cosine", "euclidean"] for e in EXPERIMENTS)

    def reference_table(experiment):
        return table(
            [["Distance", "Clean", "Noise: P = 0.01", "Erasure: 70%"]]
            + [
                [LABELS[m]]
                + [
                    pct(row_for(evidence, experiment, m, c)["receiver_accuracy"])
                    for c in CONDITIONS
                ]
                for m in METRICS
            ],
            [190, 88, 113, 108],
        )

    l2_disagreements = sum(
        r["disagreements_with_cosine"] for r in evidence["results"] if r["metric"] == "euclidean"
    )
    story = [
        p("FIXED-MODEL EXPERIMENT / NO SEMANTIC DRIFT", "Label"),
        p("Comparing prototype distances", "Hero"),
        p("Nafas Mohebi | CIFAR-10 | ResNet-18 | 128-dimensional messages"),
        p(
            "<b>Recommendation:</b> retain cosine as the default. Cosine and normalized "
            "Euclidean tie for the best validation score in both experimental designs. "
            "This is not a claim that cosine wins at every noise power or erasure rate."
        ),
        p(
            "All values below are receiver classification accuracies on <b>all 10,000 test "
            "images</b>. The validation selection was saved before this run encoded the test set."
        ),
        p("A. Change only the receiver distance", "Heading2"),
        reference_table("receiver_only"),
        Spacer(1, 10),
        p(
            "The transmitter still uses cosine. Therefore every method receives exactly the "
            "same corrupted messages. With a clean channel, all methods recover the sent class.",
            "Small",
        ),
        p("B. Change the distance at both endpoints", "Heading2"),
        reference_table("matched_endpoints"),
        Spacer(1, 10),
        p(
            "The image-to-prototype decision also changes here. Clean accuracy can change "
            "even though the codebooks are still identical. This is a decision-rule effect, "
            "not codebook drift.",
            "Small",
        ),
        PageBreak(),
        p("METHOD / WHAT IS BEING COMPARED", "Label"),
        p("Five rules, one representation", "Hero"),
        p(
            "The saved encoder, projection and 10 class prototypes remain fixed. Prototypes "
            "are training-set class means, not re-fitted per metric. All candidate rules "
            "L2-normalize each query and prototype before comparison. This isolates the "
            "distance rule on the existing directional representation; it is not a test of "
            "raw, unnormalized distances or metric-specific prototype training."
        ),
        formulas(),
        p(
            "Here x is an image embedding at the transmitter, or a received message at the "
            "receiver. The bar denotes the mean across a vector's 128 components, not a mean "
            "across images. Smaller distance selects the class. Correlation removes this "
            "component-wise mean before computing directional similarity."
        ),
        p("Why Euclidean is not an independent improvement", "Heading2"),
        p(
            "For unit vectors, squared Euclidean distance equals twice cosine distance. "
            "They therefore have the same ranking, except possible floating-point near-ties. "
            f"This run recorded {l2_disagreements} cosine/Euclidean prediction disagreements "
            "summed over all validation and test conditions and both designs."
        ),
        p("Reading the overlapping curves", "Heading2"),
        p(
            "All five methods are plotted. Cosine is the teal line; Euclidean's open "
            "squares lie exactly on it, so a separate Euclidean path would be identical. "
            "Correlation is very close and can be hidden in the main panels. Each small "
            "panel therefore shows Euclidean and correlation accuracy minus cosine accuracy, "
            "in percentage points. Zero means equal accuracy; positive means higher accuracy. "
            "These are measured differences, not artificial offsets or uncertainty bands.",
            "Small",
        ),
        p("Channel and fallback policy", "Heading2"),
        p(
            "The transmitter sends its selected unit prototype, not the original image "
            "embedding. Gaussian noise has independent zero-mean components with variance "
            "P; its standard deviation is sqrt(P). Erasure independently zeroes each dimension "
            "with probability p. No mask-aware distance, denoising, or channel estimation is used."
        ),
        p(
            "Every exactly all-zero message is assigned a uniform random class using a "
            "separate seed-43 generator. It remains in the accuracy denominator. Correlation "
            "also uses this fallback for nonzero constant queries, whose centered direction "
            "is undefined. The receiver never sees true labels when making either decision."
        ),
        PageBreak(),
        p("ROBUSTNESS / PER-DIMENSION ERASURE", "Label"),
        p("Accuracy under missing dimensions", "Hero"),
        Image(str(FIGURES / "accuracy_vs_erasure_rate.png"), width=499, height=499 * 10 / 9.2),
        Spacer(1, 10),
        p(
            "Both panels evaluate the same 23 erasure probabilities, using nested seed-42 "
            "masks. At 100% erasure, every rule receives a zero vector and uses the same "
            "random decisions; the observed test accuracy is 9.68%, versus a 10% expectation.",
            "Small",
        ),
        p(
            "Chebyshev's curve is non-monotonic: its accuracy falls and then partly "
            "recovers before total erasure. This observation is not evidence that erasure "
            "generally helps. Connecting lines are not additional experiments; single-seed "
            "curves do not establish a universally best distance.",
            "Small",
        ),
        PageBreak(),
        p("ROBUSTNESS / ADDITIVE GAUSSIAN NOISE", "Label"),
        p("Accuracy under noise", "Hero"),
        Image(str(FIGURES / "accuracy_vs_noise_power.png"), width=499, height=499 * 10 / 9.2),
        Spacer(1, 10),
        p(
            "Each panel covers 18 powers, including zero. Every condition resets the "
            "generator to 42; the same standard-normal draws are scaled by sqrt(P). "
            "For unit-length 128-D messages, expected total noise energy is 128P.",
            "Small",
        ),
        p(
            "The ranking can depend on noise strength. Inspect the operating region of "
            "interest; the validation selection below applies only to its declared "
            "three-condition weighting.",
            "Small",
        ),
        PageBreak(),
        p("SELECTION / REPRODUCIBILITY / LIMITATIONS", "Label"),
        p("What 'better' means in this run", "Hero"),
        p(
            "Before scoring candidates, the selection rule was recorded: equal weight on "
            "clean, Gaussian power 0.01, and 70% erasure, the three earlier reference cases. "
            "Each condition uses all 5,000 validation images. The score is their mean "
            "accuracy; the 15,000 condition-image evaluations are not 15,000 distinct images."
        ),
        table(
            [["Distance", "Receiver-only validation", "Both-endpoints validation"]]
            + [
                [LABELS[m]] + [pct(selected[e]["validation_mean_accuracy"][m]) for e in EXPERIMENTS]
                for m in METRICS
            ],
            [190, 155, 154],
        ),
        Spacer(1, 11),
        p(
            "Cosine and Euclidean tie at 84.63% in both designs. The declared tie rule "
            "retains cosine. This weighting is a transparent reference score, not a measured "
            "real-world channel distribution. A deployment-specific criterion should be "
            "chosen in advance and evaluated on validation data."
        ),
        p("Data and uncertainty", "Heading2"),
        p(
            "The 45,000 training images trained the head and supplied prototype means. "
            "The separate 5,000 validation images selected epoch 9 and now the distance rule. "
            "Test images never fit the encoder or prototypes here. However, this test set was "
            "already used in earlier reports, so this is not a new untouched holdout."
        ),
        p(
            "Results use one trained checkpoint and one channel seed. No confidence intervals "
            "or significance claim are supplied. Small differences need multi-seed confirmation. "
            "Other normalization choices, learned distances, mask-aware erasure decoding and "
            "metric-specific prototypes remain outside this comparison."
        ),
        p("Reproduce from the repository root", "Heading2"),
        Preformatted(
            "uv sync --extra dev --extra report\n"
            "uv run python -m semantic_drift.distance_benchmark --seed 42 --device cpu\n"
            "uv run python scripts/build_distance_report.py",
            p("x").style.clone("DistanceCode", fontName="Courier", fontSize=7.6, leading=11),
        ),
        p(
            "Evidence: outputs/cifar10-resnet18-pretrained-baseline/distance_comparison/ "
            "contains protocol.json, validation_selection.json, metrics.csv and summary.json. "
            "There are 840 rows: 2 splits x 2 designs x 42 channel settings x 5 distances. "
            "The protocol records checkpoint/codebook hashes; the summary records sample "
            "coverage and embedding hashes.",
            "Small",
        ),
        p(
            "Distance definitions: SciPy reference pages for "
            + ", ".join(
                f'<link href="https://docs.scipy.org/doc/scipy/reference/generated/'
                f'scipy.spatial.distance.{slug}.html" color="#087F8C">{label}</link>'
                for slug, label in [
                    ("cosine", "cosine"),
                    ("euclidean", "Euclidean"),
                    ("cityblock", "Manhattan"),
                    ("chebyshev", "Chebyshev"),
                    ("correlation", "correlation"),
                ]
            )
            + ". This project implements the formulas in PyTorch.",
            "Small",
        ),
    ]
    OUTPUT.parent.mkdir(parents=True, exist_ok=True)
    SimpleDocTemplate(
        str(OUTPUT),
        pagesize=(595.28, 841.89),
        leftMargin=48,
        rightMargin=48,
        topMargin=43,
        bottomMargin=64,
        title="Prototype distance comparison",
        author="Nafas Mohebi",
    ).build(story, onFirstPage=footer, onLaterPages=footer)
    print(OUTPUT)


if __name__ == "__main__":
    main()
