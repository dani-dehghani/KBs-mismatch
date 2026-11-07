"""Build the audited English report for simultaneous noise, erasure and realignment."""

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

from semantic_drift.drift_data import file_hash, write_json

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "outputs/cifar10-resnet18-pretrained-baseline/noisy_realignment_v1"
FIGURES = ROOT / "output/figures/noisy_realignment"
OUTPUT = ROOT / "output/pdf/noisy_channel_realignment_report.pdf"
CONDITIONS = ["no_update", "tx_only_clean", "tx_only_blur", "rx_only_clean", "rx_only_blur"]
LABELS = {
    "no_update": "No local learning",
    "tx_only_clean": "Tx learns / clean images",
    "tx_only_blur": "Tx learns / gradual blur",
    "rx_only_clean": "Rx learns / clean images",
    "rx_only_blur": "Rx learns / gradual blur",
}
METHODS = ["off", "periodic_clean", "periodic_impaired"]
METHOD_LABELS = ["Alignment OFF", "ON / intact updates", "ON / impaired updates"]
COLORS = ["#617080", "#2369A1", "#C76A15"]
LINES = ["-", "--", "-."]
MARKERS = ["o", "s", "^"]


def formatted(summary, condition, method, metric="accuracy", scale=100, signed=False):
    item = summary["final_test"][condition][method][metric]
    mean, sd = item["mean"] * scale, item["sample_sd"] * scale
    fmt = "+.2f" if signed and abs(mean) >= 0.005 else ".2f"
    if abs(mean) < 0.005:
        mean = 0.0
    return f"{mean:{fmt}} +/- {sd:.2f}"


def save(fig, name):
    for ext in ("png", "svg"):
        fig.savefig(FIGURES / f"{name}.{ext}", dpi=240, facecolor="white")
    plt.close(fig)


def draw(ax, rows, condition):
    for method, label, color, style, marker in zip(
        METHODS, METHOD_LABELS, COLORS, LINES, MARKERS, strict=True
    ):
        data = []
        for r in range(21):
            selected = sorted(
                [
                    row
                    for row in rows
                    if row["condition"] == condition
                    and row["method"] == method
                    and row["round"] == r
                ],
                key=lambda row: row["seed"],
            )
            assert [row["seed"] for row in selected] == [42, 43, 44]
            values = [row["accuracy"] * 100 for row in selected]
            data.append([statistics.mean(values), statistics.stdev(values)])
        data = np.array(data)
        x = np.arange(21)
        ax.fill_between(
            x, data[:, 0] - data[:, 1], data[:, 0] + data[:, 1], color=color, alpha=0.10
        )
        ax.plot(
            x,
            data[:, 0],
            color=color,
            linestyle=style,
            marker=marker,
            markevery=5,
            markerfacecolor="white",
            markersize=4.3,
            linewidth=1.9,
            label=label,
        )
    for r in (5, 10, 15, 20):
        ax.axvline(r, color="#D4D9DE", linestyle=":", linewidth=0.8, zorder=0)
    ax.set(
        xlim=(-0.4, 20.4),
        ylim=(0, 100),
        xticks=[0, 5, 10, 15, 20],
        xlabel="Local update round",
        ylabel="Full-test accuracy (%)",
    )
    ax.grid(axis="y", color="#E6E9ED", linewidth=0.7)
    ax.spines[["top", "right"]].set_visible(False)


def plots(rows):
    FIGURES.mkdir(parents=True, exist_ok=True)
    plt.rcParams.update(
        {
            "font.family": "DejaVu Sans",
            "font.size": 10,
            "axes.labelcolor": "#102A43",
            "text.color": "#102A43",
        }
    )
    fig, axes = plt.subplots(2, 2, figsize=(10, 8))
    for ax, condition, letter in zip(axes.flat, CONDITIONS[1:], "ABCD", strict=True):
        draw(ax, rows, condition)
        ax.set_title(f"{letter}. {LABELS[condition]}", loc="left", fontsize=12, pad=10)
    handles, labels = axes[0, 0].get_legend_handles_labels()
    fig.legend(
        handles,
        labels,
        loc="upper center",
        bbox_to_anchor=(0.52, 0.99),
        ncol=3,
        frameon=False,
        fontsize=10,
    )
    fig.subplots_adjust(top=0.89, bottom=0.15, left=0.08, right=0.98, hspace=0.39, wspace=0.25)
    fig.text(
        0.08,
        0.025,
        "Bands: +/-1 sample SD, three seeds. Dotted vertical lines: scheduled exchanges.\n"
        "Task channel in every curve: noise std 0.1 + erasure probability 0.70.",
        fontsize=9,
    )
    save(fig, "accuracy_vs_round")
    fig, ax = plt.subplots(figsize=(10, 3.7))
    draw(ax, rows, "no_update")
    ax.legend(loc="upper right", ncol=3, fontsize=9, frameon=False)
    fig.subplots_adjust(top=0.95, bottom=0.26, left=0.08, right=0.98)
    fig.text(
        0.08,
        0.035,
        "No-update control: intact exchange overlaps OFF. Impaired exchange corrupts an "
        "initially aligned codebook.\nTask noise and masks are redrawn each round; small OFF "
        "fluctuations are not local-learning drift.",
        fontsize=9,
    )
    save(fig, "no_learning_control")


def footer(canvas, doc):
    canvas.setStrokeColor(TEAL)
    canvas.line(48, 46, 547, 46)
    canvas.setFont("Helvetica", 8)
    canvas.setFillColor(NAVY)
    canvas.drawString(48, 32, "KBs Mismatch | Noisy-channel realignment | October 2026")
    canvas.drawRightString(547, 32, str(doc.page))


def main():
    summary = json.loads((DATA / "summary.json").read_text())
    audit = json.loads((DATA / "audit.json").read_text())
    assert audit["passed"] and file_hash(DATA / "summary.json") == audit["summary_sha256"]
    assert file_hash(ROOT / "scripts/verify_noisy_realignment.py") == audit["verifier_sha256"]
    assert file_hash(DATA / "metrics.json") == audit["metrics_sha256"]
    for path, expected in summary["protocol"]["implementation_sha256"].items():
        assert file_hash(path) == expected
    rows = [r for r in summary["results"] if r["split"] == "test"]
    assert len(rows) == 945 and all(r["samples"] == 10000 for r in rows)
    plots(rows)
    final_table = [["Round-20 condition", "OFF", "ON / intact\nupdates", "ON / impaired\nupdates"]]
    average_table = [["Condition", "OFF", "ON / intact", "ON / impaired"]]
    paired_table = [["Condition", "Intact - OFF (pp)", "Impaired - OFF (pp)"]]
    for condition in CONDITIONS:
        final_table.append(
            [LABELS[condition], *[formatted(summary, condition, m) for m in METHODS]]
        )
        average_table.append(
            [
                LABELS[condition],
                *[formatted(summary, condition, m, "mean_update_round_accuracy") for m in METHODS],
            ]
        )
        paired_table.append(
            [
                LABELS[condition],
                *[
                    formatted(summary, condition, m, "change_vs_off_pp", scale=1, signed=True)
                    for m in METHODS[1:]
                ],
            ]
        )
    tx = summary["final_test"]["tx_only_blur"]
    rx = summary["final_test"]["rx_only_blur"]
    story = [
        p("SIMULTANEOUS NOISE + ERASURE / TRANSMITTER CODEBOOK ACTIVE", "Label"),
        p("Noisy channels and\nprototype realignment", "Hero"),
        p("Nafas Mohebi | CIFAR-10 / ResNet-18 | 20 rounds | seeds 42, 43, 44"),
        p(
            "<b>Executive summary.</b> Periodic prototype replacement helps the blurred-learning "
            "conditions when alignment updates arrive intact, but harms accuracy when those "
            "updates "
            "are themselves noisy and erased. This is a result for an unprotected replacement "
            "baseline, not a claim that all realignment methods fail."
        ),
        p(
            f"With Tx-only blur, round-20 accuracy changes from "
            f"<b>{100 * tx['off']['accuracy']['mean']:.2f}%</b> without alignment to "
            f"<b>{100 * tx['periodic_impaired']['accuracy']['mean']:.2f}%</b> "
            "with impaired updates; "
            f"intact updates reach <b>{100 * tx['periodic_clean']['accuracy']['mean']:.2f}%</b>. "
            f"With Rx-only blur, the corresponding accuracies are "
            f"<b>{100 * rx['off']['accuracy']['mean']:.2f}%</b>, "
            f"<b>{100 * rx['periodic_impaired']['accuracy']['mean']:.2f}%</b> and "
            f"<b>{100 * rx['periodic_clean']['accuracy']['mean']:.2f}%</b>."
        ),
        table(final_table, [157, 114, 114, 114]),
        Spacer(1, 8),
        p(
            "All entries are <b>accuracy (%) mean +/- sample SD</b> across three paired seeds. "
            "Every point evaluates <b>all 10,000 clean test images</b> (1,000 per class). "
            "Noise and erasure affect the transmitted messages, not the test images. "
            "Round 20 is measured immediately after its scheduled exchange.",
            "Small",
        ),
        p("The transmitter keeps its codebook", "Heading2"),
        p(
            "For each image, Tx selects a class prototype with cosine similarity and sends that "
            "prototype. It does <b>not</b> send the image's original embedding. All three columns "
            "use exactly the same noisy/erased task messages; only the alignment policy differs."
        ),
        p(
            "Protocol fixed before scoring: Gaussian standard deviation 0.1 (variance 0.01), "
            "70% independent coordinate erasure, and all ten prototypes exchanged every "
            "five rounds. "
            "These numerical settings are declared experimental choices, not requirements "
            "prescribed by the project brief.",
            "Small",
        ),
        PageBreak(),
        p("METHOD / TWO DISTINCT MESSAGE CHANNELS", "Label"),
        p("What is switched on?", "Hero"),
        Preformatted(
            "k_T = argmax_k cosine(z_T, c_T[k])\n"
            "task message m = normalize(c_T[k_T])\n"
            "received y = mask * (m + 0.1 * epsilon)\n"
            "epsilon[j] ~ Normal(0, 1); mask[j] ~ Bernoulli(0.30)\n"
            "prediction = argmax_k cosine(y, c_R[k])\n"
            "cosine(a, b) = dot(a, b) / (norm(a) * norm(b))",
            styles["CodeBlock"],
        ),
        Spacer(1, 10),
        table(
            [
                ["Policy", "Task messages", "Alignment messages"],
                ["OFF", "Noise + 70% erasure", "None"],
                [
                    "ON / intact updates",
                    "Same noise + erasure",
                    "Ten intact prototypes every 5 rounds",
                ],
                [
                    "ON / impaired updates",
                    "Same noise + erasure",
                    "Ten prototypes, also noise + 70% erasure",
                ],
            ],
            [115, 157, 227],
        ),
        Spacer(1, 8),
        p(
            "Noise is added <b>before</b> erasure, so erased coordinates remain exactly zero. "
            "There is no energy rescaling, retransmission, error-correction code or mask-aware "
            "reconstruction. The receiver uses unit-length vectors for cosine comparison.",
            "Small",
        ),
        p("Receiver-only correction, with persistent state", "Heading2"),
        p(
            "At rounds 5, 10, 15 and 20, <b>after local learning and before evaluation</b>, "
            "Tx sends its complete 10 x 128 codebook in a known fixed class order. Rx replaces "
            "each nonzero received prototype and normalizes it. This corrected book persists: "
            "later Rx local updates start from it, not from the old unaligned snapshots."
        ),
        p(
            "In Rx-learning conditions the next update remains "
            "<b>normalize(0.8 current prototype + 0.2 normalized local class mean)</b>. "
            "Tx heads and books are never changed by alignment. Saved head trajectories can be "
            "reused exactly because the supervised training loss is independent of the codebook.",
            "Small",
        ),
        p("Two different zero-vector rules", "Heading2"),
        p(
            "An all-zero <b>task message</b> receives a uniform random class guess, without "
            "labels or Tx decisions. An all-zero <b>alignment prototype</b> is rejected and the "
            "previous Rx prototype is retained. Neither event occurred in the measured run; "
            "both policies are covered by tests.",
            "Small",
        ),
        p(
            "Task-noise, erasure-mask, fallback and alignment streams are separate. "
            "The same task-channel draws are shared across policies at each seed/round/split. "
            "Random draws change between rounds. Seed IDs also select the previously saved "
            "local-training streams; the initial trained model is identical.",
            "Small",
        ),
        PageBreak(),
        p("RESULTS / ACCURACY THROUGH LOCAL LEARNING", "Label"),
        p("The effect persists beyond one round", "Hero"),
        Image(str(FIGURES / "accuracy_vs_round.png"), width=499, height=399.2),
        p(
            "The first four rounds coincide across policies because no alignment has yet "
            "occurred. For blur conditions, training-image blur increases every four rounds; "
            "all evaluation images remain clean. Scheduled exchanges are at the dotted lines.",
            "Small",
        ),
        p(
            "The intact-update curve isolates the benefit of correcting the receiver book while "
            "leaving task noise/erasure unchanged. The impaired-update curve additionally exposes "
            "the correction itself to channel damage. Replacing a prototype with its corrupted "
            "version can move the decoder away from the transmitter's message geometry."
        ),
        p(
            "This correction cannot undo an incorrect class selected by the transmitter, nor "
            "reconstruct erased task coordinates. Improvement is therefore not guaranteed even "
            "with intact alignment payloads.",
            "Small",
        ),
        PageBreak(),
        p("CONTROLS / WHOLE-RUN RESULTS AND COMMUNICATION COST", "Label"),
        p("Damaged updates can create mismatch", "Hero"),
        Image(str(FIGURES / "no_learning_control.png"), width=499, height=184.63),
        p(
            "Without local learning, the codebooks begin aligned. Intact exchange leaves "
            "decisions unchanged, whereas impaired exchange lowers accuracy. This control "
            "demonstrates damage from the update channel itself, without local-learning drift.",
            "Small",
        ),
        p("Average test accuracy across update rounds 1-20", "Heading2"),
        table(average_table, [157, 114, 114, 114]),
        Spacer(1, 7),
        p(
            "Mean +/- sample SD across seeds, after averaging the 20 update-round accuracies "
            "within each seed. Round zero is excluded. This avoids relying only on a final "
            "point immediately after an exchange.",
            "Small",
        ),
        p(
            "Each exchange sends <b>10 x 128 x 32 = 40,960 raw payload bits</b> (5,120 bytes). "
            "Four exchanges cost <b>163,840 bits = 20,480 bytes</b> per trial. OFF sends zero "
            "alignment payload. The two ON policies have equal attempted payload budgets."
        ),
        p(
            "These are raw float32 payload costs, excluding framing, error protection, "
            "acknowledgments and retransmissions. All classes use a pre-agreed order. This is "
            "full <b>codebook</b> exchange, not full <b>model</b> synchronization, and no "
            "lowest-cost or optimal-budget claim is made.",
            "Small",
        ),
        PageBreak(),
        p("EVIDENCE / PAIRED CHANGES, DATA AND REPRODUCTION", "Label"),
        p("A reproducible, bounded comparison", "Hero"),
        table(paired_table, [183, 158, 158]),
        Spacer(1, 7),
        p(
            "Round-20 paired accuracy differences in percentage points, mean +/- sample SD. "
            "Differences are computed within seed before aggregation; SD is not a confidence "
            "interval and no significance test is claimed.",
            "Small",
        ),
        p("Data and local learning", "Heading2"),
        p(
            "The existing baseline used 45,000 training images and selected epoch 9 using the "
            "original validation split. Local learning uses a balanced 6,000-image training pool, "
            "split into disjoint 3,000-image Tx/Rx ownership per seed. Each active round uses "
            "1,280 training images (128/class), one epoch. ResNet-18 stays frozen; projection "
            "and auxiliary classifier learn with AdamW (lr 0.001, weight decay 0.0005, label "
            "smoothing 0.1). Custom PIL training blur radii are 0, 0.5, 1, 1.5 and 2.",
            "Small",
        ),
        p(
            "The old validation set contains 3,500 descriptive validation images, 1,000 reserved "
            "probes and 500 anchors; probes/anchors are not used for alignment here. Validation "
            "was replayed and the protocol locked before new test scoring. No settings were "
            "chosen from the new test results. The 10,000-image test set was used in earlier "
            "reports and is <b>not a fresh untouched holdout</b>.",
            "Small",
        ),
        p("Reproduce from the repository root", "Heading2"),
        Preformatted(
            "uv sync --extra dev --extra report\n"
            "uv run python -m semantic_drift.realignment_cli\n"
            "uv run python scripts/verify_noisy_realignment.py\n"
            "uv run python scripts/build_noisy_realignment_report.py",
            styles["CodeBlock"],
        ),
        Spacer(1, 7),
        p(
            "Requires the canonical local-drift trajectories and regenerated frozen-feature "
            "cache. The runner refuses to overwrite an existing output directory. For a rerun, "
            "copy configs/drift/noisy_realignment.yaml and change output_dir; audit/report "
            "scripts target the recorded canonical directory. Source checkpoints "
            "and previous reports are preserved. Raw results, receiver states, events, protocol "
            "and audit are stored under outputs/cifar10-resnet18-pretrained-baseline/"
            "noisy_realignment_v1/.",
            "Small",
        ),
        p(
            "An independent implementation replayed all <b>1,890 rows</b>: 945 full-test points "
            "and 945 validation points, totaling 12,757,500 repeated image evaluations. "
            "It checked persistent receiver states, payloads, predictions, confusion matrices, "
            "paired changes, aggregation and source hashes. These are not distinct images.",
            "Small",
        ),
        p(
            "Limits: one initial model; three coupled local/channel seeds; one noise/erasure "
            "level; fixed five-round schedule; no protection, partial exchange, learned adapter, "
            "online detector or full-model synchronization baseline. Identical final Rx-only "
            "and no-learning ON results follow from overwriting all prototypes with the same "
            "frozen-Tx payload and shared draws, not from identical intermediate trajectories.",
            "Small",
        ),
        p(
            "Project brief: Nafas_Mohebi_work-1.pdf, pp. 4-7 (receiver-only correction, prototype "
            "exchange, and task/alignment-channel sensitivity). This run implements a declared "
            "periodic baseline, not the complete thesis experiment suite.",
            "Small",
        ),
    ]
    OUTPUT.parent.mkdir(parents=True, exist_ok=True)
    doc = SimpleDocTemplate(
        str(OUTPUT),
        pagesize=(595.28, 841.89),
        rightMargin=48,
        leftMargin=48,
        topMargin=48,
        bottomMargin=62,
    )
    doc.build(story, onFirstPage=footer, onLaterPages=footer)
    write_json(
        FIGURES / "source.json",
        {
            "summary_sha256": file_hash(DATA / "summary.json"),
            "audit_sha256": file_hash(DATA / "audit.json"),
            "builder_sha256": file_hash(Path(__file__)),
            "pdf_sha256": file_hash(OUTPUT),
            "figure_sha256": {p.name: file_hash(p) for p in sorted(FIGURES.glob("*.png"))},
        },
    )
    print(json.dumps({"pdf": str(OUTPUT), "bytes": OUTPUT.stat().st_size}, indent=2))


if __name__ == "__main__":
    main()
