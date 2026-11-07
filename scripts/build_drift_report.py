"""Rebuild the English local-drift PDF and static figures from audited results."""

from __future__ import annotations

import json
import statistics
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from build_channel_report import NAVY, TEAL, p, styles, table
from reportlab.platypus import Image, PageBreak, Preformatted, SimpleDocTemplate, Spacer
from verify_local_drift import verify

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "outputs/cifar10-resnet18-pretrained-baseline/drift_no_realignment_blur_v1"
FIGURES = ROOT / "output/figures/local_drift"
OUTPUT = ROOT / "output/pdf/local_drift_report.pdf"
LABELS = {
    "no_update": "No local updates",
    "tx_only_clean": "Tx learns / clean data",
    "tx_only_blur": "Tx learns / gradual blur",
    "rx_only_clean": "Rx learns / clean data",
    "rx_only_blur": "Rx learns / gradual blur",
}
ORANGE, BLUE, GREY = "#C76A15", "#2369A1", "#617080"


def stats(rows, condition, key, round_index=20, split="test"):
    values = [
        r[key]
        for r in rows
        if r["condition"] == condition and r["round"] == round_index and r["split"] == split
    ]
    assert len(values) == 3
    return statistics.mean(values), statistics.stdev(values)


def value(rows, condition, key, scale=100, digits=2):
    mean, sd = stats(rows, condition, key)
    return f"{scale * mean:.{digits}f} +/- {scale * sd:.{digits}f}"


def line(ax, rows, condition, key, label, color, style="-", marker="o", scale=1, offset=0):
    # Marker positions are staggered, never the actual x/y data coordinates.
    pairs = np.array([stats(rows, condition, key, r) for r in range(21)]) * scale
    x = np.arange(21)
    ax.fill_between(
        x, pairs[:, 0] - pairs[:, 1], pairs[:, 0] + pairs[:, 1], color=color, alpha=0.12
    )
    ax.plot(
        x,
        pairs[:, 0],
        label=label,
        color=color,
        linestyle=style,
        linewidth=1.8,
        marker=marker,
        markevery=(offset, 4),
        markersize=5,
        markerfacecolor="white",
    )


def finish(fig, stem, title, subtitle, note):
    fig.suptitle(title, x=0.07, y=0.98, ha="left", fontsize=18, fontweight="bold", color="#102A43")
    fig.text(0.07, 0.9, subtitle, fontsize=10, color="#465768")
    fig.text(0.07, 0.025, note, fontsize=9, color="#465768", va="bottom")
    for ax in fig.axes:
        ax.grid(axis="y", color="#E6E9ED", linewidth=0.7)
        ax.set_xlabel("Local update round")
        ax.set_xticks([0, 4, 8, 12, 16, 20])
        ax.set_xlim(-0.5, 20.5)
    fig.subplots_adjust(left=0.08, right=0.98, top=0.8, bottom=0.21, wspace=0.28)
    for suffix in ("png", "svg"):
        fig.savefig(FIGURES / f"{stem}.{suffix}", dpi=220, facecolor="white")
    plt.close(fig)


def plots(evidence):
    rows = evidence["results"]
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
    fig, axes = plt.subplots(1, 2, figsize=(10, 4.8), sharey=True)
    for ax, side, title in zip(
        axes, ("tx", "rx"), ("A. Only transmitter learns", "B. Only receiver learns"), strict=True
    ):
        line(ax, rows, "no_update", "receiver_accuracy", "No updates", GREY, "--", "+", 100)
        line(
            ax,
            rows,
            f"{side}_only_clean",
            "receiver_accuracy",
            "Clean-data updates: receiver",
            BLUE,
            ":",
            "s",
            100,
            1,
        )
        line(
            ax,
            rows,
            f"{side}_only_blur",
            "transmitter_accuracy",
            "Blur updates: transmitter",
            "#102A43",
            "--",
            "x",
            100,
            2,
        )
        line(
            ax,
            rows,
            f"{side}_only_blur",
            "receiver_accuracy",
            "Blur updates: receiver",
            ORANGE,
            "-",
            "o",
            100,
            3,
        )
        ax.set_title(title, loc="left", fontsize=11)
        ax.set_ylim(50, 91)
    axes[0].set_ylabel("Full-test accuracy (%)")
    axes[0].legend(fontsize=7.8, loc="lower left", frameon=False)
    axes[1].text(
        1, 72, "All four curves coincide at 85.36%.\nOpen markers share the same path.", fontsize=9
    )
    finish(
        fig,
        "accuracy_vs_round",
        "Accuracy during independent local learning",
        "10,000 clean test images per point | seeds 42, 43, 44 | clean channel, no realignment",
        "Lines = mean; bands = +/- 1 sample SD across local-stream seeds "
        "(not confidence intervals).\n"
        "Accuracy axis: 50-91%. Blur radius by rounds: "
        "1-4: 0; 5-8: 0.5; 9-12: 1; 13-16: 1.5; 17-20: 2.",
    )
    fig, axes = plt.subplots(1, 2, figsize=(10, 4.8))
    for ax, key, title, ylim in zip(
        axes,
        ("prototype_cosine_distance", "prototype_euclidean_distance"),
        (
            "A. Mean matched-prototype cosine distance",
            "B. Mean matched-prototype Euclidean distance",
        ),
        ((0, 0.15), (0, 0.6)),
        strict=True,
    ):
        for side, color in (("tx", ORANGE), ("rx", BLUE)):
            for kind, style, marker, offset in (
                ("blur", "-" if side == "tx" else "--", "o", 0 if side == "tx" else 2),
                ("clean", ":" if side == "tx" else "-.", "s", 1 if side == "tx" else 3),
            ):
                line(
                    ax,
                    rows,
                    f"{side}_only_{kind}",
                    key,
                    LABELS[f"{side}_only_{kind}"],
                    color,
                    style,
                    marker,
                    offset=offset,
                )
        ax.axhline(0, color=GREY, linestyle="--", linewidth=1, label="No updates: zero")
        ax.set_title(title, loc="left", fontsize=10)
        ax.set_ylim(*ylim)
        ax.set_ylabel("Distance (unitless)")
    axes[0].legend(fontsize=8, loc="upper left", frameon=False)
    finish(
        fig,
        "prototype_drift_vs_round",
        "The codebooks move apart in both directions",
        "10 matched class prototypes, each 128-D and unit normalized | seeds 42, 43, 44",
        "Mean +/- 1 sample SD. Metrics are evaluated on codebooks, not on test-image distances.\n"
        "A larger distance alone does not establish communication errors: "
        "nearest-prototype decisions also matter.",
    )
    fig, axes = plt.subplots(1, 2, figsize=(10, 4.8))
    for side, color, style, marker, offset in (
        ("tx", ORANGE, "-", "o", 0),
        ("rx", BLUE, "--", "s", 2),
    ):
        line(
            axes[0],
            rows,
            f"{side}_only_blur",
            "tx_rx_agreement",
            LABELS[f"{side}_only_blur"],
            color,
            style,
            marker,
            100,
            offset,
        )
        line(
            axes[1],
            rows,
            f"{side}_only_blur",
            "probe_linear_cka_similarity",
            LABELS[f"{side}_only_blur"],
            color,
            style,
            marker,
            offset=offset,
        )
    axes[0].set(title="A. Message-decoding agreement", ylabel="Agreement (%)", ylim=(80, 101))
    axes[1].set(
        title="B. Representation similarity",
        ylabel="Linear CKA on 1,000 clean probe images",
        ylim=(0.90, 1.005),
    )
    axes[0].legend(loc="lower left", frameon=False, fontsize=8)
    finish(
        fig,
        "agreement_and_representation",
        "Representation change is not the same as message failure",
        "Gradual-blur conditions | agreement: all 10,000 test images | CKA: reserved probe only",
        "Mean +/- 1 sample SD; focused y-axes are explicit. "
        "No-update values: 100% agreement and CKA = 1.\n"
        "At round 20, all three Tx-only runs decode dog as cat; "
        "the Rx-only class map remains identity.",
    )


def footer(canvas, doc):
    canvas.setStrokeColor(TEAL)
    canvas.line(48, 46, 547, 46)
    canvas.setFont("Helvetica", 8)
    canvas.setFillColor(NAVY)
    canvas.drawString(48, 32, "KBs Mismatch | Independent local learning | October 2026")
    canvas.drawRightString(547, 32, str(doc.page))


def figure(stem):
    return Image(str(FIGURES / f"{stem}.png"), width=499, height=239.52)


def main():
    evidence = verify()
    rows = evidence["results"]
    cfg = evidence["protocol"]["config"]
    plots(evidence)
    last = [
        r
        for r in rows
        if r["split"] == "test" and r["round"] == 20 and r["condition"] == "tx_only_blur"
    ]
    baseline = stats(rows, "no_update", "receiver_accuracy")[0] * 100
    tx = stats(rows, "tx_only_blur", "transmitter_accuracy")[0] * 100
    rx = stats(rows, "tx_only_blur", "receiver_accuracy")[0] * 100
    result_rows = [
        ["Round-20 condition", "Receiver accuracy (%)", "Tx/Rx agreement (%)", "Cosine drift"]
    ]
    for condition in cfg["conditions"]:
        result_rows.append(
            [
                LABELS[condition],
                value(rows, condition, "receiver_accuracy"),
                value(rows, condition, "tx_rx_agreement"),
                value(rows, condition, "prototype_cosine_distance", 1, 4),
            ]
        )
    story = [
        p("CLEAN-CHANNEL DRIFT / NO REALIGNMENT", "Label"),
        p("Independent local learning", "Hero"),
        p("Nafas Mohebi | ResNet-18 / CIFAR-10 | 20 rounds | 3 local-stream seeds"),
        p(
            "<b>Main finding:</b> gradual blur in one endpoint's training data changes the "
            "representation and codebook even with a perfect channel. In this run, "
            "Tx-only learning eventually changes one prototype-to-class decision. "
            "Rx-only learning produces substantial geometric drift but no message-decoding errors."
        ),
        table(result_rows, [149, 129, 126, 95]),
        Spacer(1, 12),
        p(
            "Each accuracy uses <b>all 10,000 clean CIFAR-10 test images</b>, "
            "including 1,000 per class. Values are mean +/- sample SD over seeds 42, 43 "
            "and 44; SD reflects local data ownership "
            "and minibatch order, not independent baseline-model training.",
            "Small",
        ),
        p("Do not attribute the entire accuracy drop to misalignment", "Heading2"),
        p(
            f"For Tx-only blur, the transmitter itself falls from {baseline:.2f}% to {tx:.2f}%. "
            f"The receiver reaches {rx:.2f}%. The arithmetic decomposition is "
            f"<b>{baseline - tx:.2f} percentage points of upstream decision degradation</b> plus "
            f"<b>{tx - rx:.2f} points of net message-decoding loss</b>. "
            "The upstream term combines continued head learning and local prototype updates; "
            "it is not a separately measured pure-encoder effect."
        ),
        p("Implemented scope", "Heading2"),
        p(
            "Two copies of the selected baseline; train one endpoint while freezing the other; "
            "reverse the direction; include no-update and clean-data-update controls; "
            "save every round. Noise, erasure and realignment are OFF. "
            "Online detection and realignment remain future work."
        ),
        PageBreak(),
        p("PROTOCOL / DATA AND UPDATE RULE", "Label"),
        p("What changes in each round?", "Hero"),
        p(
            "The ImageNet-pretrained ResNet-18 backbone is fixed. Only the active endpoint's "
            "512-to-128 projection (ReLU), 10-class classifier "
            "and normalized class prototypes change. "
            "The other endpoint remains byte-for-byte equal to the initial saved state."
        ),
        table(
            [
                ["Data source", "Images", "Use in this phase"],
                [
                    "Original training split",
                    "45,000",
                    "Baseline training and original codebook construction.",
                ],
                [
                    "Balanced local pool",
                    "6,000",
                    "From original training only; each seed gives Tx and Rx "
                    "disjoint pools of 3,000 (300/class).",
                ],
                [
                    "Per active round",
                    "1,280",
                    "128/class, ten batches of 128, one epoch. Unique within round; "
                    "finite pools are revisited across rounds.",
                ],
                [
                    "Remaining validation",
                    "3,500",
                    "Descriptive trajectories; no fitting or prototype update.",
                ],
                [
                    "Reserved probe",
                    "1,000",
                    "100/class for cross-endpoint representation diagnostics only.",
                ],
                ["Reserved anchors", "500", "50/class, unused in this experiment."],
                [
                    "Test",
                    "10,000",
                    "Full clean-set scoring after all local training "
                    "and validation/probe trajectories finish.",
                ],
            ],
            [125, 65, 309],
        ),
        Spacer(1, 9),
        p("Training corruption and learning", "Heading2"),
        p(
            "PIL Gaussian blur is applied to original 32x32 training images before the baseline "
            "resize/crop/normalization. Blur radius is 0, 0.5, 1, 1.5, 2 for successive blocks of "
            "four rounds. This is a custom training-only corruption, <b>not CIFAR-10-C</b>. "
            "All evaluation inputs and channel messages stay uncorrupted.",
            "Small",
        ),
        p(
            "AdamW: constant learning rate 0.001, weight decay 0.0005, "
            "cross-entropy label smoothing 0.1. "
            "After the head update, compute class means from that round's local embeddings; "
            "normalize each mean and update c_new = normalize(0.8 c_old + 0.2 local_mean_unit). "
            "The identical original codebooks are used at round 0, without recalibration.",
            "Small",
        ),
        p(
            "Probe, anchors and remaining validation partition the old 5,000-image validation set "
            "that already selected the baseline checkpoint. "
            "Test data were also evaluated in earlier "
            "project phases. Neither is presented as a newly untouched holdout.",
            "Small",
        ),
        PageBreak(),
        p("RESULTS / COMPLETE TEST SET", "Label"),
        p("Accuracy and prototype drift", "Hero"),
        figure("accuracy_vs_round"),
        Spacer(1, 8),
        figure("prototype_drift_vs_round"),
        Spacer(1, 8),
        p(
            "The clean-data controls isolate ordinary continued-learning/prototype-update effects "
            "from the added training corruption. Rx-only blur preserves all ten class decisions "
            "despite codebook movement. Curves sharing the same values "
            "are not artificially offset.",
            "Small",
        ),
        PageBreak(),
        p("INTERPRETATION / MESSAGE DECISIONS", "Label"),
        p("Why distance and accuracy differ", "Hero"),
        figure("agreement_and_representation"),
        p(
            "A message is a selected prototype, not the continuous image embedding. "
            "The clean channel therefore has only ten possible messages at each round. "
            "Let k be the Tx-selected class; the Rx decision is argmax_j cos(c_Tx,k, c_Rx,j). "
            "Distances can grow without changing this "
            "argmax. Once a boundary is crossed, accuracy can change abruptly.",
            "Small",
        ),
        p(
            "For all three Tx-only blur seeds, the map is identity through round 19. At round 20, "
            "Tx dog (class 5) is decoded as cat (class 3); the other nine classes remain matched. "
            "The reversed experiment need not fail in the same way: row-wise and column-wise "
            "nearest-neighbor decisions are not equivalent.",
            "Small",
        ),
        table(
            [
                [
                    "Seed",
                    "Tx correct",
                    "Rx correct",
                    "Added errors",
                    "Rescued errors",
                    "Agreement (%)",
                ]
            ]
            + [
                [
                    r["seed"],
                    r["transmitter_correct"],
                    r["receiver_correct"],
                    r["mismatch_added_errors"],
                    r["mismatch_rescued_errors"],
                    f"{100 * r['tx_rx_agreement']:.2f}",
                ]
                for r in last
            ],
            [47, 83, 83, 89, 96, 101],
        ),
        Spacer(1, 9),
        p(
            "Added errors: Tx was correct but Rx was wrong. "
            "Rescued errors: Tx was wrong but Rx became "
            "correct. Their difference equals the Tx-minus-Rx correct-count gap. Agreement counts "
            "all matching decisions, including jointly wrong ones; it is not task accuracy.",
            "Small",
        ),
        p(
            "Cosine similarity = (a dot b) / (||a||_2 ||b||_2). Matched-prototype cosine drift is "
            "mean_k[1 - cos(c_Tx,k, c_Rx,k)]; Euclidean drift is mean_k ||c_Tx,k - c_Rx,k||_2. "
            "For unit vectors, squared Euclidean distance equals twice cosine distance per pair, "
            "so these two drift measures are not independent evidence.",
            "Small",
        ),
        p(
            "Probe linear CKA centers the two 1000x128 representation matrices "
            "X and Y across examples "
            "and computes ||X^T Y||_F^2 / (||X^T X||_F ||Y^T Y||_F). This is the biased linear "
            "CKA estimator. It measures representation structure, not channel decoding accuracy.",
            "Small",
        ),
        PageBreak(),
        p("REPRODUCIBILITY / LIMITS", "Label"),
        p("Run, inspect and rebuild", "Hero"),
        p("From the repository root, after dependency installation and Git LFS download:"),
        Preformatted(
            "uv run python -m semantic_drift.local_drift_cli \\\n"
            "  --config configs/drift/cifar10_blur.yaml \\\n"
            "  --stage all --feature-device auto\n\n"
            "uv run python scripts/verify_local_drift.py\n"
            "uv run python scripts/build_drift_report.py\n"
            "uv run pytest\nuv run ruff check .",
            styles["CodeBlock"],
        ),
        Spacer(1, 10),
        p(
            "The recorded run cached the frozen backbone on Apple MPS and trained heads on CPU. "
            "A clean reproduction on another device must use new output_dir and cache_dir values "
            "in a copied YAML. Numerical differences across devices/software can affect boundary "
            "decisions. Downloaded results can be inspected without retraining.",
            "Small",
        ),
        table(
            [
                ["Artifact", "Purpose"],
                [
                    "protocol.json / ownership_seed_*.json",
                    "Resolved configuration, partitions, source hashes, per-seed local ownership.",
                ],
                [
                    "validation_complete.json",
                    "Locks protocol and trajectories before test scoring.",
                ],
                [
                    "*/trajectory.pt",
                    "Every active-head/codebook snapshot and sampled training indices; "
                    "fixed endpoint from original checkpoint.",
                ],
                [
                    "summary.json / *_metrics.csv",
                    "945 metric rows: 15 trials x 21 rounds x 3 splits.",
                ],
                [
                    "audit.json",
                    "Coverage, hashes, disjoint data, frozen endpoint "
                    "and independent replay checks.",
                ],
            ],
            [190, 309],
        ),
        Spacer(1, 10),
        p(
            "The audit independently replays all 315 test-round decisions "
            "(3.15 million predictions), checks full-set coverage, "
            "zero channel corruption/realignment, unchanged source artifacts, "
            "unit prototypes and paired controls. Automated tests also cover update determinism, "
            "partition disjointness and the validation-before-test guard.",
            "Small",
        ),
        p("Limits of this result", "Heading2"),
        p(
            "This is one controlled custom-blur stream design, one initial checkpoint, "
            "three local-stream "
            "seeds and twenty rounds. Clean evaluation measures retention and communication, not "
            "performance on a corrupted test domain. Head updates and prototype EMA are combined; "
            "there is no head-only/prototype-only ablation. Probe metrics are offline diagnostics "
            "with access to both endpoints, not an implemented receiver-only online detector. "
            "No confidence intervals, drift-threshold calibration, realignment benefit, full-sync "
            "baseline or bandwidth-savings claim is made.",
            "Small",
        ),
        p(
            "Project source: Nafas_Mohebi_work-1.pdf, experiment plan for clean-channel drift "
            "and asymmetric local updates (pp. 5-7). Measured evidence: "
            "outputs/cifar10-resnet18-pretrained-baseline/"
            "drift_no_realignment_blur_v1/summary.json. "
            "All figures are generated from this saved evidence.",
            "Small",
        ),
    ]
    OUTPUT.parent.mkdir(parents=True, exist_ok=True)
    SimpleDocTemplate(
        str(OUTPUT),
        pagesize=(595.28, 841.89),
        rightMargin=48,
        leftMargin=48,
        topMargin=44,
        bottomMargin=62,
        title="Independent local learning - CIFAR-10",
        author="Nafas Mohebi",
    ).build(story, onFirstPage=footer, onLaterPages=footer)
    print(f"Wrote {OUTPUT}")
    (FIGURES / "source.json").write_text(
        json.dumps(
            {
                "source": str(DATA.relative_to(ROOT) / "summary.json"),
                "grain": "condition x local-stream seed x round x evaluation split",
                "aggregation": "mean and sample SD (ddof=1) over seeds 42,43,44",
                "rounds": list(range(21)),
                "test_samples_per_point_per_seed": 10000,
                "probe_samples_per_point_per_seed": 1000,
            },
            indent=2,
        )
        + "\n"
    )


if __name__ == "__main__":
    main()
