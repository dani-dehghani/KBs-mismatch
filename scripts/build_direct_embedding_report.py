"""Build a separate English PDF for the audited direct-embedding ablation."""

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
from verify_direct_embedding import verify

from semantic_drift.drift_data import file_hash, write_json

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "outputs/cifar10-resnet18-pretrained-baseline/direct_embedding_blur_v1"
FIGURES = ROOT / "output/figures/direct_embedding"
OUTPUT = ROOT / "output/pdf/direct_embedding_local_learning_report.pdf"
CONDITIONS = ("no_update", "tx_only_clean", "tx_only_blur", "rx_only_clean", "rx_only_blur")
LABELS = {
    "no_update": "No local updates",
    "tx_only_clean": "Tx learns / clean images",
    "tx_only_blur": "Tx learns / gradual blur",
    "rx_only_clean": "Rx learns / clean images",
    "rx_only_blur": "Rx learns / gradual blur",
}
ORANGE, BLUE, GREY, INK = "#C76A15", "#2369A1", "#617080", "#102A43"


def selected(rows, condition, round_index=20, split="test"):
    values = sorted(
        [
            r
            for r in rows
            if r["condition"] == condition and r["round"] == round_index and r["split"] == split
        ],
        key=lambda r: r["seed"],
    )
    if [r["seed"] for r in values] != [42, 43, 44]:
        raise ValueError("Every plotted group must contain the three paired seeds.")
    return values


def stat(rows, condition, key, round_index=20):
    values = []
    for row in selected(rows, condition, round_index):
        if key == "delta":
            v = row["direct_receiver_accuracy"] - row["prototype_receiver_accuracy"]
        else:
            v = row[key]
        values.append(v)
    return statistics.mean(values), statistics.stdev(values)


def formatted(rows, condition, key, signed=False):
    mean, sd = stat(rows, condition, key)
    if signed and abs(mean * 100) < 0.005:
        return f"0.00 +/- {sd * 100:.2f}"
    sign = "+" if signed else ""
    return f"{mean * 100:{sign}.2f} +/- {sd * 100:.2f}"


def curve(ax, rows, condition, key, label, color, style="-", marker="o", scale=100, offset=0):
    values = np.array([stat(rows, condition, key, r) for r in range(21)]) * scale
    x = np.arange(21)
    ax.fill_between(
        x, values[:, 0] - values[:, 1], values[:, 0] + values[:, 1], color=color, alpha=0.10
    )
    ax.plot(
        x,
        values[:, 0],
        color=color,
        linestyle=style,
        linewidth=1.9,
        label=label,
        marker=marker,
        markevery=(offset, 4),
        markersize=4.7,
        markerfacecolor="white",
    )


def save_figure(fig, stem, title, subtitle, note):
    fig.suptitle(title, x=0.07, y=0.98, ha="left", fontsize=17, fontweight="bold", color=INK)
    fig.text(0.07, 0.90, subtitle, fontsize=9.5, color="#465768")
    fig.text(0.07, 0.025, note, fontsize=8.8, color="#465768", va="bottom")
    for ax in fig.axes:
        ax.grid(axis="y", color="#E6E9ED", linewidth=0.7)
        ax.set_xlabel("Local update round")
        ax.set_xticks([0, 4, 8, 12, 16, 20])
        ax.set_xlim(-0.5, 20.5)
    fig.subplots_adjust(left=0.08, right=0.98, top=0.79, bottom=0.22, wspace=0.28)
    for suffix in ("png", "svg"):
        fig.savefig(FIGURES / f"{stem}.{suffix}", dpi=240, facecolor="white")
    plt.close(fig)


def plots(rows):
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
        curve(
            ax,
            rows,
            "no_update",
            "direct_receiver_accuracy",
            "No updates: both paths",
            GREY,
            "-.",
            "+",
            offset=0,
        )
        curve(
            ax,
            rows,
            f"{side}_only_clean",
            "prototype_receiver_accuracy",
            "Clean: old prototype message",
            BLUE,
            "--",
            "s",
            offset=1,
        )
        curve(
            ax,
            rows,
            f"{side}_only_clean",
            "direct_receiver_accuracy",
            "Clean: direct embedding",
            BLUE,
            "-",
            "o",
            offset=2,
        )
        curve(
            ax,
            rows,
            f"{side}_only_blur",
            "prototype_receiver_accuracy",
            "Blur: old prototype message",
            ORANGE,
            "--",
            "s",
            offset=1,
        )
        curve(
            ax,
            rows,
            f"{side}_only_blur",
            "direct_receiver_accuracy",
            "Blur: direct embedding",
            ORANGE,
            "-",
            "o",
            offset=3,
        )
        ax.set_title(title, loc="left", fontsize=10.5)
        ax.set_ylim(0, 100)
    axes[0].set_ylabel("Receiver test accuracy (%)")
    axes[0].legend(loc="lower left", fontsize=7.7, frameon=False)
    save_figure(
        fig,
        "accuracy_vs_round",
        "Original embeddings versus prototype messages",
        "Same saved states and all 10,000 clean test images per point | clean channel",
        "Solid: direct embeddings; dashed: old prototype messages. "
        "Coincident curves are not shifted.\n"
        "Lines = three-seed means; bands = +/- 1 sample SD, not confidence intervals.",
    )

    fig, axes = plt.subplots(1, 2, figsize=(10, 4.8), sharey=True)
    all_deltas = [stat(rows, c, "delta", r) for c in CONDITIONS for r in range(21)]
    lower = min(0, min((m - s) * 100 for m, s in all_deltas)) - 1.5
    upper = max(0, max((m + s) * 100 for m, s in all_deltas)) + 1.5
    for ax, side, title in zip(
        axes, ("tx", "rx"), ("A. Only transmitter learns", "B. Only receiver learns"), strict=True
    ):
        curve(
            ax,
            rows,
            f"{side}_only_clean",
            "delta",
            "Clean training images",
            BLUE,
            "--",
            "s",
            offset=1,
        )
        curve(
            ax,
            rows,
            f"{side}_only_blur",
            "delta",
            "Gradually blurred training images",
            ORANGE,
            "-",
            "o",
            offset=3,
        )
        ax.axhline(0, color=GREY, linewidth=1, linestyle=":")
        ax.set(title=title, ylim=(lower, upper))
    axes[0].set_ylabel("Direct minus prototype (percentage points)")
    axes[0].legend(loc="best", fontsize=8, frameon=False)
    save_figure(
        fig,
        "paired_accuracy_change",
        "The paired change depends on which endpoint learns",
        "Differences computed within the same seed and round before averaging",
        "Above zero: direct embedding is more accurate. "
        "Below zero: old prototype message is more accurate.\n"
        "Bands = +/- 1 sample SD of three paired differences, not significance intervals.",
    )

    fig, axes = plt.subplots(1, 2, figsize=(10, 4.8))
    for side, color, style, marker, offset in (
        ("tx", ORANGE, "-", "o", 0),
        ("rx", BLUE, "--", "s", 2),
    ):
        curve(
            axes[0],
            rows,
            f"{side}_only_blur",
            "prediction_agreement_with_prototype",
            LABELS[f"{side}_only_blur"],
            color,
            style,
            marker,
            offset=offset,
        )
        curve(
            axes[1],
            rows,
            f"{side}_only_blur",
            "probe_linear_cka_similarity",
            LABELS[f"{side}_only_blur"],
            color,
            style,
            marker,
            scale=1,
            offset=offset,
        )
    axes[0].set(
        title="A. Agreement between message designs",
        ylabel="Matching predictions (%)",
        ylim=(0, 101),
    )
    axes[1].set(
        title="B. Shared representation diagnostic",
        ylabel="Linear CKA on 1,000 probes",
        ylim=(0.90, 1.005),
    )
    axes[0].legend(loc="lower left", fontsize=8, frameon=False)
    save_figure(
        fig,
        "agreement_and_representation",
        "Prediction changes and representation drift",
        "Agreement: direct versus old receiver predictions | CKA: same clean reserved probes",
        "Agreement is not accuracy or new-path Tx/Rx agreement: Tx no longer chooses a class.\n"
        "CKA uses the same heads as before (focused 0.90-1.005 axis); it is not decoding accuracy.",
    )


def figure(stem):
    return Image(str(FIGURES / f"{stem}.png"), width=499, height=239.52)


def footer(canvas, doc):
    canvas.setStrokeColor(TEAL)
    canvas.line(48, 46, 547, 46)
    canvas.setFont("Helvetica", 8)
    canvas.setFillColor(NAVY)
    canvas.drawString(48, 32, "KBs Mismatch | Direct-embedding ablation | October 2026")
    canvas.drawRightString(547, 32, str(doc.page))


def main():
    evidence = verify()
    rows = evidence["results"]
    plots(rows)
    tx = stat(rows, "tx_only_blur", "direct_receiver_accuracy")[0] * 100
    rx = stat(rows, "rx_only_blur", "direct_receiver_accuracy")[0] * 100
    tx_gain = stat(rows, "tx_only_blur", "delta")[0] * 100
    rx_gain = stat(rows, "rx_only_blur", "delta")[0] * 100
    result_table = [
        [
            "Round-20 condition",
            "Old prototype\naccuracy (%)",
            "Direct embedding\naccuracy (%)",
            "Paired change\n(pp)",
        ]
    ]
    for condition in CONDITIONS:
        result_table.append(
            [
                LABELS[condition],
                formatted(rows, condition, "prototype_receiver_accuracy"),
                formatted(rows, condition, "direct_receiver_accuracy"),
                formatted(rows, condition, "delta", signed=True),
            ]
        )
    paired_table = [["Active side", "Seed", "Old correct", "Direct correct", "Gains", "Losses"]]
    for side in ("tx", "rx"):
        for row in selected(rows, f"{side}_only_blur"):
            paired_table.append(
                [
                    f"{side.upper()} / blur",
                    row["seed"],
                    row["prototype_receiver_correct"],
                    row["direct_receiver_correct"],
                    row["paired_gain_correct"],
                    row["paired_loss_correct"],
                ]
            )
    total_zeros = sum(r["zero_tx_embeddings"] for r in rows)
    story = [
        p("SUPERVISOR-REQUESTED ABLATION / NO TRANSMITTER CODEBOOK", "Label"),
        p("Direct embeddings,\nno transmitter codebook", "Hero"),
        p("Nafas Mohebi | CIFAR-10 / ResNet-18 | 20 rounds | seeds 42, 43, 44"),
        p(
            "<b>The image's own 128-dimensional projection is sent directly.</b> The transmitter "
            "does not select a class or replace the embedding with a prototype. The receiver "
            "compares the received embedding with its own codebook using cosine similarity."
        ),
        p(
            f"<b>Main result:</b> in Tx-only gradual blur, direct transmission reaches "
            f"<b>{tx:.2f}%</b>, a paired change of <b>{tx_gain:+.2f} percentage points</b> "
            f"versus the old prototype-message path. In Rx-only gradual blur it reaches "
            f"<b>{rx:.2f}%</b> ({rx_gain:+.2f} points). Removing the intermediate prototype "
            "decision therefore does not improve every condition."
        ),
        table(result_table, [151, 116, 116, 116]),
        Spacer(1, 9),
        p(
            "Every accuracy uses <b>all 10,000 clean test images</b>, including 1,000 per class. "
            "Values are mean +/- sample SD over three local-stream seeds. Paired differences "
            "are computed per seed, not by subtracting separate uncertainty bands. "
            "The Tx-clean paired change is -0.0033 percentage points before rounding.",
            "Small",
        ),
        p("What this change removes - and what it does not", "Heading2"),
        p(
            "It removes <b>transmitter-side prototype selection / quantization</b>. It does "
            "not remove possible degradation in the transmitter's learned embedding or mismatch "
            "with the receiver codebook. There is no transmitted class decision to call a "
            "new-path 'transmitter accuracy'. Evaluation labels are used only for scoring."
        ),
        p(
            "This is a <b>paired re-evaluation of the original saved learning trajectories</b>, "
            "not a newly trained model or an untouched test set. Both message designs use the "
            "same heads, receiver codebooks, images and rounds. The previous report and its "
            "source artifacts are preserved.",
            "Small",
        ),
        PageBreak(),
        p("METHOD / PAYLOAD, RECEIVER AND LOCAL LEARNING", "Label"),
        p("One change in the message path", "Hero"),
        p(
            "<b>Old:</b> image embedding -> Tx nearest prototype -> selected prototype -> "
            "clean channel -> Rx codebook -> predicted class.<br/>"
            "<b>New:</b> image embedding -> clean channel -> Rx codebook -> predicted class."
        ),
        Preformatted(
            "z_T = ReLU(W_T h(x) + b_T)             # 128 values\n"
            "message = z_T                         # no Tx lookup\n"
            "received = message                    # clean channel\n"
            "score[k] = dot(received, c_R[k]) /\n"
            "           (norm(received) * norm(c_R[k]))\n"
            "prediction = argmax_k score[k]",
            styles["CodeBlock"],
        ),
        Spacer(1, 8),
        p(
            "The payload is the <b>raw post-projection embedding</b>, not the 512-D backbone "
            "feature, class logits, or a codebook index. The receiver normalizes for cosine "
            "comparison. Raw and unit-normalized nonzero messages have the same clean-channel "
            "cosine decision; their behavior under added noise need not be the same.",
            "Small",
        ),
        table(
            [
                ["Data / state", "Count", "Role"],
                [
                    "Original train split",
                    "45,000",
                    "Previously trained the baseline and initial prototypes.",
                ],
                [
                    "Local training pool",
                    "6,000",
                    "Disjoint Tx/Rx ownership of 3,000 each; 300 per class.",
                ],
                [
                    "Per active round",
                    "1,280",
                    "128 per class, one epoch, ten batches of 128; repeats across rounds allowed.",
                ],
                [
                    "Validation / probe / anchors",
                    "3,500 / 1,000 / 500",
                    "From the old validation split; descriptive / diagnostics / unused. "
                    "No local fitting.",
                ],
                ["Test", "10,000", "Every image at every round, with no test-time updates."],
            ],
            [125, 93, 281],
        ),
        Spacer(1, 7),
        p(
            "<b>Training the transmitter still means learning how to produce the embedding.</b> "
            "In Tx-only conditions, supervised local training changes the projection; an "
            "auxiliary classifier supplies the training loss but is not used for transmission. "
            "Removing the Tx codebook does not freeze this projection.",
            "Small",
        ),
        p(
            "The frozen ResNet-18 is unchanged. Local projection/classifier training uses "
            "AdamW: learning rate 0.001 (constant), weight decay 0.0005, label smoothing 0.1. "
            "PIL blur radius is 0, 0.5, 1, 1.5, 2 for rounds 1-4, 5-8, 9-12, 13-16, 17-20. "
            "Blur is training-only and custom, not CIFAR-10-C. "
            "All evaluations and the channel stay clean.",
            "Small",
        ),
        p(
            "When Rx learns, its codebook follows the original update: "
            "normalize(0.8 old + 0.2 normalized local class mean). When Tx learns, Rx is fixed. "
            "The old Tx codebook is used <b>only to reconstruct the historical comparison</b>; "
            "it is not an input to the new decoder. Its update never affected head gradients, "
            "so removing it requires no retraining of these saved heads.",
            "Small",
        ),
        PageBreak(),
        p("RESULTS / PAIRED FULL-TEST COMPARISON", "Label"),
        p("Accuracy under the same local updates", "Hero"),
        figure("accuracy_vs_round"),
        Spacer(1, 6),
        figure("paired_accuracy_change"),
        p(
            "Every curve uses the same 10,000 test images at every round. Round zero and "
            "no-update predictions coincide between paths: both decode the original image "
            "embedding against the same aligned class representatives. The final comparison "
            "does not select a model or a hyperparameter from test results.",
            "Small",
        ),
        PageBreak(),
        p("INTERPRETATION / WHAT A DIFFERENT MESSAGE CHANGES", "Label"),
        p("No intermediate class decision", "Hero"),
        figure("agreement_and_representation"),
        p(
            "The new channel is no longer restricted to ten possible prototype vectors. "
            "Different images of the same class can send different embeddings. Consequently, "
            "the old ten-by-ten prototype lookup and the claim that one 'dog message becomes "
            "cat' do not describe the new path. "
            "Individual examples can change their decoded class.",
            "Small",
        ),
        table(paired_table, [94, 45, 90, 100, 85, 85]),
        Spacer(1, 8),
        p(
            "Round 20, all 10,000 test images per row. <b>Gains:</b> old path wrong, direct "
            "path correct. <b>Losses:</b> old path correct, direct path wrong. "
            "Direct correct - old correct = gains - losses. These are paired changes between "
            "two inference designs, not the previous report's Tx-to-Rx added/rescued errors.",
            "Small",
        ),
        p(
            "Probe CKA is an offline comparison of the two heads on 1,000 reserved images; "
            "it is not test accuracy or a receiver-only detector. Head states are shared "
            "between message designs, so this diagnostic is unchanged by bypassing the Tx "
            "codebook. We do not label historical Tx/Rx prototype distances as an active "
            "two-codebook metric for the new system.",
            "Small",
        ),
        PageBreak(),
        p("REPRODUCIBILITY / CHECKS AND LIMITS", "Label"),
        p("Replay, audit and rebuild", "Hero"),
        p(
            "From the repository root, with the original saved local-drift trajectories "
            "and their feature cache available:"
        ),
        Preformatted(
            "uv sync --extra dev --extra report\n"
            "uv run python -m semantic_drift.direct_embedding_cli\n"
            "uv run python scripts/verify_direct_embedding.py\n"
            "uv run python scripts/build_direct_embedding_report.py\n"
            "uv run pytest\nuv run ruff check .",
            styles["CodeBlock"],
        ),
        Spacer(1, 10),
        p(
            "If original trajectories/cache are absent, first reproduce the original "
            "local-drift workflow documented in README. A cache is a frozen-backbone shortcut, "
            "not extra training data. Preserve recorded outputs; use separate source/output "
            "directories for a fresh run on another device or software version.",
            "Small",
        ),
        table(
            [
                ["Artifact in direct_embedding_blur_v1/", "Purpose"],
                ["protocol.json", "Fixed payload/decoder policy and hashes of source artifacts."],
                [
                    "summary.json / metrics.csv",
                    "945 rows: 5 conditions x 3 seeds x 21 rounds x 3 splits.",
                ],
                [
                    "audit.json",
                    "Independent full-test replay, paired count identities "
                    "and source preservation.",
                ],
                [
                    "Figure source metadata",
                    "Same reviewed rows, formulas, denominators and figure hashes.",
                ],
            ],
            [232, 267],
        ),
        Spacer(1, 10),
        p(
            "The independent audit replays all 315 full-test points (3.15 million image "
            "evaluations), recomputes direct and prototype predictions, and checks coverage "
            "and preserved sources. "
            f"Zero transmitter embeddings across the 945 scored rows: <b>{total_zeros}</b>. "
            "The defined zero-vector policy is seeded uniform class selection, independent of "
            "true labels; nonzero exact-score ties use the first maximum.",
            "Small",
        ),
        p("Limits and interpretation", "Heading2"),
        p(
            "One initial checkpoint, one custom training corruption, twenty rounds and three "
            "local-stream seeds do not establish a universal ranking. The same test set was "
            "used in earlier reports; this is a retrospective paired ablation, not a fresh "
            "untouched holdout. No confidence interval or significance claim is made. "
            "Removing prototype selection does not eliminate embedding errors or mismatch, "
            "and a higher direct score in one condition does not guarantee improvement elsewhere.",
            "Small",
        ),
        p(
            "Both old and new implementations send 128 floating-point coordinates (512 raw "
            "bytes in float32, excluding framing), not prototype indices. This experiment "
            "makes no bandwidth-saving claim. Noise, erasure, detector-triggered correction, "
            "full synchronization and alignment-budget sweeps are outside scope.",
            "Small",
        ),
    ]
    OUTPUT.parent.mkdir(parents=True, exist_ok=True)
    SimpleDocTemplate(
        str(OUTPUT),
        pagesize=(595, 842),
        rightMargin=48,
        leftMargin=48,
        topMargin=44,
        bottomMargin=58,
        title="Direct embeddings, no transmitter codebook",
        author="Nafas Mohebi",
    ).build(story, onFirstPage=footer, onLaterPages=footer)
    write_json(
        FIGURES / "source.json",
        {
            "summary": str(DATA.relative_to(ROOT) / "summary.json"),
            "summary_sha256": file_hash(DATA / "summary.json"),
            "audit_sha256": file_hash(DATA / "audit.json"),
            "report_builder_sha256": file_hash(Path(__file__)),
            "report_sha256": file_hash(OUTPUT),
            "figure_scope": "Test rows: all 10,000 images per point, paired seeds 42/43/44, "
            "rounds 0-20. CKA uses 1,000 reserved probes.",
            "uncertainty": "Mean +/- one sample SD; paired deltas have paired SD; "
            "not confidence intervals.",
            "figures": {path.name: file_hash(path) for path in sorted(FIGURES.glob("*.png"))},
        },
    )
    print(json.dumps({"pdf": str(OUTPUT), "bytes": OUTPUT.stat().st_size}, indent=2))


if __name__ == "__main__":
    main()
