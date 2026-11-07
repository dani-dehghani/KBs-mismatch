"""Build the audited direct-message channel and realignment comparison."""

# Report prose is kept in readable sentence fragments.
# ruff: noqa: E501

from __future__ import annotations

import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from build_channel_report import NAVY, TEAL, p, styles, table
from build_noisy_realignment_report import CONDITIONS, LABELS, METHODS, draw
from reportlab.platypus import Image, PageBreak, Preformatted, SimpleDocTemplate, Spacer

from semantic_drift.drift_data import file_hash

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "outputs/cifar10-resnet18-pretrained-baseline/direct_noisy_realignment_v1"
FIGURES = ROOT / "output/figures/direct_noisy_realignment"
OUTPUT = ROOT / "output/pdf/direct_embedding_noisy_realignment_report.pdf"


def read(path):
    return json.loads(path.read_text())


def value(summary, payload, condition, method, metric="accuracy", scale=100):
    item = summary["final_test"][payload][condition][method][metric]
    return f"{scale * item['mean']:.2f} +/- {scale * item['sample_sd']:.2f}"


def results_table(summary, payload, metric="accuracy"):
    rows = [["Learning condition", "OFF", "ON / intact", "ON / impaired"]]
    for condition in CONDITIONS:
        rows.append(
            [LABELS[condition], *[value(summary, payload, condition, m, metric) for m in METHODS]]
        )
    return table(rows, [157, 114, 114, 114])


def plots(rows):
    FIGURES.mkdir(parents=True, exist_ok=True)
    plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 10, "text.color": "#102A43"})
    fig, axes = plt.subplots(2, 2, figsize=(10, 8))
    for i, payload in enumerate(("raw", "unit")):
        selected = [r for r in rows if r["payload"] == payload]
        for j, condition in enumerate(("tx_only_blur", "rx_only_blur")):
            draw(axes[i, j], selected, condition)
            axes[i, j].set_title(
                f"{'ABCD'[i * 2 + j]}. {payload.capitalize()} / {LABELS[condition]}",
                loc="left",
                fontsize=11,
                pad=10,
            )
    handles, labels = axes[0, 0].get_legend_handles_labels()
    fig.legend(
        handles, labels, loc="upper center", bbox_to_anchor=(0.52, 0.99), ncol=3, frameon=False
    )
    fig.subplots_adjust(top=0.89, bottom=0.15, left=0.08, right=0.98, hspace=0.39, wspace=0.25)
    fig.text(
        0.08,
        0.025,
        "Bands: +/-1 sample SD across seeds 42, 43, 44. Vertical dotted lines: exchanges.\n"
        "Every point: all 10,000 test images; task noise std 0.1 and 70% coordinate erasure.",
        fontsize=9,
    )
    for ext in ("png", "svg"):
        fig.savefig(FIGURES / f"direct_accuracy_vs_round.{ext}", dpi=240, facecolor="white")
    plt.close(fig)


def footer(canvas, doc):
    canvas.setStrokeColor(TEAL)
    canvas.line(48, 46, 547, 46)
    canvas.setFont("Helvetica", 8)
    canvas.setFillColor(NAVY)
    canvas.drawString(48, 32, "KBs Mismatch | Direct messages + realignment | October 2026")
    canvas.drawRightString(547, 32, str(doc.page))


def main():
    summary, audit = read(DATA / "summary.json"), read(DATA / "audit.json")
    assert audit["passed"]
    for name in ("summary", "metrics"):
        assert file_hash(DATA / f"{name}.json") == audit[f"{name}_sha256"]
    assert file_hash(ROOT / "scripts/verify_direct_noisy.py") == audit["verifier_sha256"]
    for path, expected in {
        **summary["protocol"]["source_files_sha256"],
        **summary["protocol"]["implementation_sha256"],
    }.items():
        assert file_hash(path) == expected
    old = read(ROOT / summary["protocol"]["config"]["source_dir"] / "summary.json")
    rows = [r for r in summary["results"] if r["split"] == "test"]
    assert len(rows) == 1890 and all(r["samples"] == 10000 for r in rows)
    plots(rows)
    comparison = [["Condition / alignment", "Prototype", "Direct / unit", "Direct / raw"]]
    short = {"off": "OFF", "periodic_clean": "intact", "periodic_impaired": "impaired"}
    for c, label in (
        ("no_update", "No learning"),
        ("tx_only_blur", "Tx blur"),
        ("rx_only_blur", "Rx blur"),
    ):
        for m in METHODS:
            v = old["final_test"][c][m]["accuracy"]
            comparison.append(
                [
                    f"{label} / {short[m]}",
                    f"{v['mean'] * 100:.2f} +/- {v['sample_sd'] * 100:.2f}",
                    value(summary, "unit", c, m),
                    value(summary, "raw", c, m),
                ]
            )
    near_ties = sum(r["count"] for r in audit["clean_raw_unit_near_tie_disagreements"])
    story = [
        p("OPTION 1 / NO TRANSMITTER LOOKUP IN THE TASK PATH", "Label"),
        p("Direct image messages,<br/>unchanged realignment", "Hero"),
        p("Nafas Mohebi | CIFAR-10 / ResNet-18 | seeds 42, 43, 44"),
        p(
            "<b>The requested change.</b> Send the image's original 128-dimensional embedding through the noisy channel. "
            "The transmitter (Tx) no longer chooses a prototype for each task message. Its codebook is retained "
            "<b>only for the same periodic alignment exchanges</b> used in the preceding experiment."
        ),
        p(
            "<b>Main finding.</b> With Tx-only blurred learning, intact alignment lowers round-20 raw-message "
            "accuracy from <b>58.17% to 52.89%</b>. With Rx-only blurred learning, it raises accuracy from "
            "<b>68.70% to 73.42%</b>. Impaired alignment updates harm both. Realignment therefore does not "
            "uniformly improve direct-image decoding."
        ),
        p("Primary result: original, unnormalized embedding", "Heading2"),
        results_table(summary, "raw"),
        Spacer(1, 8),
        p(
            "Round-20 accuracy (%) mean +/- sample SD across three paired seeds. Each entry uses all "
            "10,000 clean test images, 1,000 per class. Noise and erasure affect messages, not test images. "
            "Round 20 is immediately after its scheduled exchange.",
            "Small",
        ),
        p("Shared settings", "Heading2"),
        p(
            "Task channel: Gaussian standard deviation 0.1 (variance 0.01), followed by 70% independent "
            "coordinate erasure. Alignment: OFF, or every five rounds using intact or impaired prototype updates. "
            "The trained heads, receiver states and random channel draws match the preceding experiment."
        ),
        p(
            "Raw vectors have more energy than unit prototypes. Page 4 includes a unit-normalized direct-message "
            "control so that an advantage from signal magnitude is not mistaken for an advantage from removing lookup.",
            "Small",
        ),
        PageBreak(),
        p("METHOD / TASK MESSAGE AND ALIGNMENT ARE SEPARATE", "Label"),
        p("What changes, and what stays fixed", "Hero"),
        p("1. Form the image embedding", "Heading2"),
        p(
            "The frozen ResNet-18 backbone produces f(x), a 512-dimensional feature vector. The locally trained "
            "projection head produces z = ReLU(W f(x) + b), with 128 coordinates. The primary message is m = z; "
            "the control is m = z / ||z||<sub>2</sub>. Neither route consults the Tx codebook or the image label."
        ),
        p("2. Apply noise, then independent coordinate erasure", "Heading2"),
        Preformatted(
            "epsilon_j ~ Normal(0, 0.1^2)\nkeep_j ~ Bernoulli(0.30)\ny_j = keep_j * (m_j + epsilon_j)",
            styles["CodeBlock"],
        ),
        p(
            "Erased coordinates become zero. Surviving coordinates are not rescaled. Noise and masks are paired "
            "across payloads, alignment policies and learning conditions for each seed, round and split."
        ),
        p("3. Decode with the receiver's current codebook", "Heading2"),
        Preformatted(
            "cos(y, c_k) = (y . c_k) / (||y||_2 * ||c_k||_2)\npredicted_class = argmax_k cos(y, c_k)\naccuracy = 100 * correct_predictions / 10,000",
            styles["CodeBlock"],
        ),
        p(
            "Normalization divides a nonzero vector by its Euclidean length; it preserves direction and makes "
            "length one. A fully zero task vector selects a class uniformly at random using a seeded fallback. "
            "Nonzero similarity ties use the first maximum. No fully zero task vectors occurred in this run."
        ),
        p("4. Keep the previous periodic alignment rule", "Heading2"),
        p(
            "After local learning at rounds 5, 10, 15 and 20, Tx sends all ten unit prototypes in known class order. "
            "Rx replaces each valid row and normalizes it. A fully erased alignment row retains its previous value. "
            "Impaired alignment uses the same noise/erasure settings on a separate random stream; intact alignment "
            "is an ideal reference. Corrected receiver prototypes persist into later local updates."
        ),
        p(
            "The locked receiver states from the previous audited experiment are reused exactly: their update rule "
            "does not depend on task predictions, and head training does not depend on the codebook. This is a new "
            "evaluation of a changed message path, with no additional model training.",
            "Small",
        ),
        PageBreak(),
        p("TRAJECTORIES / ALL TEST IMAGES AT EVERY POINT", "Label"),
        p("Where alignment helps and hurts", "Hero"),
        Image(str(FIGURES / "direct_accuracy_vs_round.png"), width=499, height=399.2),
        p(
            "<b>Left:</b> only Tx learns from progressively blurred training images. Even intact prototype "
            "replacement can reduce direct-image accuracy; updated class means need not yield a better nearest-prototype "
            "decision boundary for the current image embeddings. This is an interpretation, not an isolated causal test."
        ),
        p(
            "<b>Right:</b> only Rx learns from blurred images. Intact exchange restores the frozen Tx reference "
            "codebook at each event. Between exchanges, Rx local learning moves it again. With impaired exchanges, "
            "unprotected replacement introduces large errors. Curves show means; bands are descriptive sample SD, not confidence intervals."
        ),
        p(
            "Round zero precedes local learning and alignment but already includes task-channel corruption. "
            "The channel is redrawn at each round, so small fluctuations need not indicate learning drift.",
            "Small",
        ),
        PageBreak(),
        p("FAIR COMPARISON / MATCH TRANSMITTED ENERGY", "Label"),
        p("Raw magnitude changes the noise burden", "Hero"),
        p(
            "At round 20, the no-learning raw message has mean norm <b>12.14</b> and mean squared norm "
            "<b>150.49</b>; Tx-blur messages have mean norm <b>15.27</b> and mean squared norm <b>240.56</b>. "
            "Unit direct messages and the earlier prototypes have squared norm one. Applying the same absolute "
            "noise therefore does not give the same signal-to-noise ratio. Normalizing at Rx after corruption does not remove this difference."
        ),
        p("Unit direct control: round-20 accuracy (%)", "Heading2"),
        results_table(summary, "unit"),
        Spacer(1, 7),
        p(
            "Mean +/- sample SD. The control sends the direction of the original image embedding, not a "
            "selected prototype. It preserves the requested absence of Tx task lookup.",
            "Small",
        ),
        p("Matched comparison with the preceding prototype path", "Heading2"),
        table(comparison, [157, 114, 114, 114]),
        Spacer(1, 7),
        p(
            "At matched energy, direct messages improve Tx-blur OFF accuracy (26.21% to 48.25%), but lower "
            "no-learning OFF accuracy (66.67% to 61.19%). There is no universal winner. Raw-message gains cannot "
            "be attributed solely to removal of Tx selection. All designs transmit 128 float32 values per task.",
            "Small",
        ),
        PageBreak(),
        p("WHOLE-RUN VIEW / AVOID A POST-EXCHANGE SNAPSHOT ONLY", "Label"),
        p("Average accuracy over rounds 1-20", "Hero"),
        p(
            "For each seed, average its 20 full-test accuracies, then report the mean and sample SD of those "
            "three seed averages. Round zero is excluded. These are repeated evaluations of the same test images, "
            "not new independent test sets."
        ),
        p("Original raw embedding", "Heading2"),
        results_table(summary, "raw", "mean_update_round_accuracy"),
        Spacer(1, 12),
        p("Unit-normalized direct embedding", "Heading2"),
        results_table(summary, "unit", "mean_update_round_accuracy"),
        Spacer(1, 12),
        p("Why some final values coincide", "Heading2"),
        p(
            "For no-learning and both Rx-only conditions, Tx is frozen. At round 20, intact exchange installs "
            "the same Tx codebook; impaired exchange installs the same corrupted payload because random draws are "
            "paired. Their final ON accuracies consequently coincide. Their intermediate receiver trajectories and "
            "whole-run averages can differ."
        ),
        p("Communication cost", "Heading2"),
        p(
            "Each task sends 128 x 32 = 4,096 payload bits (512 bytes), the same as the preceding full-prototype "
            "message design. Each exchange sends 10 x 128 x 32 = 40,960 bits. Four exchanges cost 163,840 bits "
            "(20 KiB) per run; OFF costs zero alignment bits. Framing, error protection, acknowledgments and "
            "retransmissions are not modeled."
        ),
        PageBreak(),
        p("DATA / AUDIT / REPRODUCIBILITY", "Label"),
        p("What the evidence supports", "Hero"),
        p(
            "<b>Training.</b> The initial head and prototypes use the original 45,000 training images. Local "
            "learning reuses the saved disjoint pools of 3,000 images per endpoint, with 1,280 balanced images per "
            "active round. Only the head is trained. Prototype updates use normalize(0.8 old + 0.2 local_mean_unit). "
            "Blur radii 0, 0.5, 1, 1.5, 2 apply to successive four-round blocks, on original 32x32 training images."
        ),
        p(
            "<b>Evaluation.</b> All 10,000 official test images are used at every test point. The current validation "
            "subset contains 3,500 images; 1,000 probes and 500 anchors remain reserved and unused here. The original "
            "checkpoint was selected using the earlier 5,000-image validation set. This test set has appeared in "
            "earlier reports and is not a new untouched holdout. No test-based parameter selection is performed here."
        ),
        p(
            "<b>Uncertainty.</b> Seeds 42, 43 and 44 share one initial checkpoint. They index the saved local-data "
            "sampling/training trajectories and derived channel streams. Sample SD across these three runs is "
            "descriptive; it does not measure uncertainty across independently trained baselines. No significance "
            "claim is made. This tests one unprotected prototype-replacement rule, not all realignment methods."
        ),
        p("Independent checks", "Heading2"),
        p(
            "The verifier independently reconstructed all <b>3,780</b> new metric rows: 1,890 full-test points and "
            "1,890 validation points, totaling <b>25,515,000 repeated image evaluations</b>. It reproduced predictions, "
            "confusion matrices, paired differences, tensor hashes and aggregates. Alignment states and budgets match "
            "the prior audited experiment; prior prototype predictions were also replayed."
        ),
        p(
            f"Finite-precision note: raw and unit clean decoding are mathematically equivalent. The replay found "
            f"{near_ties} repeated image-decision differences near ties (top-score margin at most 0.000001) when "
            "normalization is repeated in float32. Recorded outputs are preserved rather than silently forced to match. "
            "No zero source embeddings or fully zero task messages occurred.",
            "Small",
        ),
        p("Reproduce from the repository root", "Heading2"),
        Preformatted(
            "uv sync --extra dev --extra report\nuv run python -m semantic_drift.direct_noisy_cli\nuv run python scripts/verify_direct_noisy.py\nuv run python scripts/build_direct_noisy_report.py",
            styles["CodeBlock"],
        ),
        p(
            "The runner requires the saved, audited local-learning, clean-direct and noisy-realignment artifacts. "
            "It refuses an existing output directory; for an existing run, use the verifier and report builder. "
            "For a fresh experiment, copy the config and choose a new output_dir. See results/direct_noisy_realignment.md.",
            "Small",
        ),
        p(
            "Evidence: outputs/cifar10-resnet18-pretrained-baseline/direct_noisy_realignment_v1/ contains protocol.json, "
            "validation_complete.json, metrics.csv, summary.json and audit.json. The protocol records source and "
            "implementation hashes; the audit binds this report to verified results.",
            "Small",
        ),
    ]
    OUTPUT.parent.mkdir(parents=True, exist_ok=True)
    SimpleDocTemplate(
        str(OUTPUT),
        pagesize=(595.28, 841.89),
        leftMargin=48,
        rightMargin=48,
        topMargin=44,
        bottomMargin=60,
        title="Direct image messages with noisy channels and realignment",
        author="Nafas Mohebi",
    ).build(story, onFirstPage=footer, onLaterPages=footer)
    print(OUTPUT)


if __name__ == "__main__":
    main()
