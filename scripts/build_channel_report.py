"""Rebuild the revised English report from the full-test channel sweep."""

from __future__ import annotations

import json
import shutil
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from plot_channel_sweep import plot_sweep
from reportlab.lib import colors
from reportlab.lib.styles import ParagraphStyle, getSampleStyleSheet
from reportlab.platypus import (
    Image,
    PageBreak,
    Paragraph,
    Preformatted,
    SimpleDocTemplate,
    Spacer,
    Table,
    TableStyle,
)

ROOT = Path(__file__).resolve().parents[1]
SOURCE = ROOT / "outputs/cifar10-resnet18-pretrained-baseline/channel_sweep/summary.json"
OUTPUT = ROOT / "output/pdf/semantic_channel_simulation_report.pdf"
FIGURES = ROOT / "output/figures/channel_sweep"
NAVY = colors.HexColor("#102A43")
TEAL = colors.HexColor("#087F8C")
styles = getSampleStyleSheet()
styles.add(
    ParagraphStyle(
        "Hero", fontName="Helvetica-Bold", fontSize=25, leading=29, textColor=NAVY, spaceAfter=15
    )
)
styles.add(
    ParagraphStyle(
        "Text", fontName="Helvetica", fontSize=10.3, leading=15, textColor=NAVY, spaceAfter=10
    )
)
styles.add(
    ParagraphStyle(
        "Label", fontName="Helvetica-Bold", fontSize=9, leading=12, textColor=TEAL, spaceAfter=14
    )
)
styles.add(
    ParagraphStyle(
        "Small", fontName="Helvetica", fontSize=8.7, leading=12, textColor=NAVY, spaceAfter=7
    )
)
styles.add(ParagraphStyle("CodeBlock", fontName="Courier", fontSize=7.5, leading=11))


def p(text, style="Text"):
    return Paragraph(text, styles[style])


def table(rows, widths):
    result = Table(
        [[p(str(v), "Small") for v in row] for row in rows], colWidths=widths, hAlign="LEFT"
    )
    result.setStyle(
        TableStyle(
            [
                ("BACKGROUND", (0, 0), (-1, 0), colors.HexColor("#DDEFF1")),
                ("ROWBACKGROUNDS", (0, 1), (-1, -1), [colors.white, colors.HexColor("#F3F6F9")]),
                ("VALIGN", (0, 0), (-1, -1), "TOP"),
                ("TOPPADDING", (0, 0), (-1, -1), 8),
                ("BOTTOMPADDING", (0, 0), (-1, -1), 6),
                ("LEFTPADDING", (0, 0), (-1, -1), 8),
            ]
        )
    )
    return result


def footer(canvas, doc):
    canvas.setStrokeColor(TEAL)
    canvas.line(48, 46, 547, 46)
    canvas.setFont("Helvetica", 8)
    canvas.setFillColor(NAVY)
    canvas.drawString(48, 32, "KBs Mismatch | Channel report, revision 2 | September 2026")
    canvas.drawRightString(547, 32, f"{doc.page}")


def equation(name, text):
    directory = ROOT / "tmp/pdfs/channel_revision"
    directory.mkdir(parents=True, exist_ok=True)
    path = directory / f"{name}.png"
    fig = plt.figure(figsize=(8.3, 1.0))
    fig.text(0.02, 0.5, text, fontsize=16, color="#102A43", va="center")
    fig.savefig(path, dpi=220, facecolor="white")
    plt.close(fig)
    return Image(str(path), width=499, height=60)


def main():
    evidence = json.loads(SOURCE.read_text())
    assert evidence["full_test_set"] and evidence["seed"] == 42
    assert evidence["codebooks_exactly_equal"]
    assert evidence["dataset_sizes"] == {"train": 45000, "validation": 5000, "test": 10000}
    rows = evidence["results"]
    assert all(r["samples"] == 10000 for r in rows)
    clean = next(r for r in rows if r["mode"] == "clean")
    erasures = [r for r in rows if r["mode"] == "erasure"]
    noise_rows = [r for r in rows if r["mode"] == "gaussian"]
    erase = next(r for r in erasures if r["erasure_probability"] == 0.7)
    total = next(r for r in erasures if r["erasure_probability"] == 1)
    noise = min(noise_rows, key=lambda r: abs(r["noise_power_per_dimension"] - 0.01))

    def pct(value):
        return f"{100 * value:.2f}%"

    plot_sweep(SOURCE, FIGURES)
    story = [
        p("EXPERIMENT 03 / REVISED AFTER SUPERVISOR FEEDBACK", "Label"),
        p("Semantic channel simulation", "Hero"),
        p("Nafas Mohebi | Full-test evaluation | Master seed 42"),
        p(
            "<b>Every channel-accuracy result and plotted point uses all 10,000 "
            "CIFAR-10 test images.</b> "
            "There is no test subsampling or batch limit. The same images are evaluated "
            "at every erasure rate and noise power."
        ),
        table(
            [
                ["Reference condition", "Test accuracy", "Correct / 10,000"],
                ["Clean", pct(clean["receiver_accuracy"]), clean["receiver_correct"]],
                [
                    "Gaussian: std 0.1; power 0.01",
                    pct(noise["receiver_accuracy"]),
                    noise["receiver_correct"],
                ],
                [
                    "Per-dimension erasure: 70%",
                    pct(erase["receiver_accuracy"]),
                    erase["receiver_correct"],
                ],
            ],
            [260, 115, 124],
        ),
        Spacer(1, 14),
        p("What each dataset split is used for", "Heading2"),
        table(
            [
                ["Split", "Images", "Role"],
                [
                    "Training",
                    "45,000",
                    "Train the projection/classifier head; then construct "
                    "class prototypes from training embeddings with deterministic transforms.",
                ],
                [
                    "Validation",
                    "5,000",
                    "Select the best classifier checkpoint (epoch 9). "
                    "Earlier codebook validation accuracy was descriptive; "
                    "it did not fit prototypes.",
                ],
                [
                    "Test",
                    "10,000",
                    "Evaluate the saved model and all channel conditions. "
                    "No model or codebook updates; no checkpoint selection.",
                ],
            ],
            [85, 60, 354],
        ),
        Spacer(1, 12),
        p(
            "The backbone was ImageNet-pretrained and frozen during baseline head "
            "training. At channel evaluation, the entire model and both codebooks "
            "are fixed. Prototypes use no validation/test embeddings. Validation "
            "does influence checkpoint selection and thus the selected encoder."
        ),
        p(
            "Historical metrics have different denominators: classifier validation 88.04% "
            "(5,000), classifier test 87.07% (10,000), codebook validation 86.56% (5,000), "
            "codebook test 85.36% (10,000)."
        ),
        PageBreak(),
        p("METHOD / NORMALIZATION AND COSINE DECODING", "Label"),
        p("Normalize the received vector", "Hero"),
        p(
            "An image becomes a 128-dimensional embedding. The transmitter selects the "
            "nearest class prototype by cosine similarity and sends that unit-length prototype "
            "s through the channel. The message is the selected prototype, not the image itself."
        ),
        p(
            "For a nonzero received vector y, L2 normalization divides every component by "
            "the vector length. It preserves direction and gives unit length; it neither fills "
            "erased components nor removes noise."
        ),
        equation(
            "normalization",
            r"$\|y\|_2=\sqrt{\sum_{j=1}^{128} y_j^2},"
            r"\qquad \hat y=\frac{y}{\|y\|_2}$",
        ),
        p(
            "Example: y = [3, 4] has length 5, so its normalized version is [0.6, 0.8]. "
            "For a partially erased vector [3, 0], normalization yields [1, 0]."
        ),
        p("Cosine similarity and the class decision", "Heading2"),
        equation(
            "cosine",
            r"$\mathrm{cos}(y,c_k)=\frac{\sum_j y_jc_{k,j}}"
            r"{\sqrt{\sum_j y_j^2}\sqrt{\sum_j c_{k,j}^2}}=\hat y^T\hat c_k$",
        ),
        equation(
            "decision",
            r"$\hat k=\underset{k\in\{0,\ldots,9\}}{\mathrm{argmax}}"
            r"\ \mathrm{cos}(y,c_k)$",
        ),
        p(
            "Here c<sub>k</sub> is receiver prototype k. After normalization, cosine similarity "
            "is a dot product; the largest value identifies the most similar direction. "
            "Prototype k has the corresponding CIFAR-10 class label."
        ),
        p(
            "Implementation uses F.normalize(..., p=2, dim=1), with a 1e-12 denominator "
            "floor for numerical stability. An exactly zero received vector is handled by "
            "the random fallback on the next page; cosine similarity is undefined for it."
        ),
        p(
            "Accuracy (%) = 100 x number of correct receiver predictions / 10,000. "
            "Tx/Rx agreement instead compares the receiver prediction to the transmitter "
            "prediction. These are different metrics."
        ),
        PageBreak(),
        p("METHOD / CHANNELS AND COMPLETE ERASURE", "Label"),
        p("Three channel conditions", "Hero"),
        p("<b>Clean:</b> y = s. No channel impairment is applied."),
        p(
            "<b>Gaussian:</b> y = s + n, with independent zero-mean noise components. "
            "We plot noise power per dimension P<sub>n</sub> = E[n<sub>j</sub><super>2</super>] "
            "= sigma<super>2</super>. The simulator therefore uses std = sqrt(P<sub>n</sub>)."
        ),
        p(
            "With D = 128 and a unit-length transmitted prototype, total expected noise "
            "energy is 128P<sub>n</sub>; average signal power per dimension is 1/128. "
            "Thus SNR = 1/(128P<sub>n</sub>) for positive power. Power 0.01 corresponds to "
            "std 0.1, total noise energy 1.28, and SNR about -1.07 dB."
        ),
        p(
            "<b>Erasure:</b> y<sub>j</sub> = s<sub>j</sub>m<sub>j</sub>, where m<sub>j</sub> "
            "is independently 0 with probability p and 1 with probability 1-p. "
            "Surviving values are unchanged; there is no dropout rescaling."
        ),
        p("If the entire received vector is zero", "Heading2"),
        p(
            "The receiver now selects one of the 10 prototype indices uniformly at random "
            "for each all-zero message. Each prototype has probability 1/10. The selection "
            "does not use the true label or the transmitter prediction. The sample remains "
            "in the accuracy denominator."
        ),
        p(
            "The master seed is 42. A separate fallback generator uses derived seed 43; "
            "one candidate is drawn per test position, making fallback choices repeatable "
            "and stable across sweep settings."
        ),
        p(
            f"At 100% erasure all {total['all_zero_messages']:,} messages were zero. "
            f"Observed accuracy was <b>{pct(total['receiver_accuracy'])}</b>; "
            "10% is the expectation of uniform random guessing, not an exact requirement "
            "for one finite random run."
        ),
        p(
            "Revision note: the earlier implementation chose class index 0 on a zero-vector "
            "tie. This is corrected. The earlier 70%-erasure run had no all-zero messages, "
            "so this correction does not change its recorded 79.61% accuracy."
        ),
        p(
            "Scope clarification: no misalignment was induced or tested. The two codebook "
            "tensors were checked for equality and remained fixed. Differences between "
            "Tx/Rx decisions under impairment are channel decoding errors."
        ),
        PageBreak(),
        p("FIGURE 1 / ALL TEST IMAGES AT EVERY POINT", "Label"),
        p("Accuracy vs erasure rate", "Hero"),
        Image(str(FIGURES / "accuracy_vs_erasure_rate.png"), width=499, height=327),
        p(
            f"The sweep evaluates {len(erasures)} erasure probabilities from 0 to 1, "
            "with additional points at 0.97 and 0.99. Markers show evaluated settings; "
            "connecting lines are visual guides."
        ),
        p(
            f"At 70% erasure the receiver accuracy is {pct(erase['receiver_accuracy'])}; "
            f"the clean reference is {pct(clean['receiver_accuracy'])}. At full erasure, "
            f"the random fallback gives {pct(total['receiver_accuracy'])}."
        ),
        p(
            "The same seed-42 uniform draws are reused at each probability. This creates "
            "nested erasure masks, reducing comparison noise across rates. No smoothing "
            "or monotonicity constraint is imposed on the measured values."
        ),
        p(
            "Erasure rate is the probability of masking a component, including positions "
            "already zero in the prototype. If a prototype has r nonzero components, "
            "the probability of an all-zero received vector is p<super>r</super>. "
            "The raw results include the actual all-zero-message count for every rate."
        ),
        PageBreak(),
        p("FIGURE 2 / POWER IS VARIANCE, NOT STANDARD DEVIATION", "Label"),
        p("Accuracy vs noise power", "Hero"),
        Image(str(FIGURES / "accuracy_vs_noise_power.png"), width=499, height=327),
        p(
            f"The sweep evaluates {len(noise_rows)} noise powers from 0 to 100 in linear "
            "per-dimension units. The horizontal display scale is linear from 0 to 0.0001 "
            "and logarithmic above 0.0001, allowing the clean point and a wide power range "
            "to appear together."
        ),
        p(
            f"At power 0.01 (std 0.1), accuracy is {pct(noise['receiver_accuracy'])}. "
            "Zero power exactly recovers the clean result. Each power uses the same "
            "seed-42 standard-normal draws scaled by sqrt(power)."
        ),
        p(
            "These are full-test observations under one random realization per setting. "
            "No confidence band or variation across seeds has been estimated. The "
            "10% line shows the uniform-guess expectation for 10 classes."
        ),
        p(
            "The sweep characterizes a fixed trained system. The test curves are not used "
            "to choose model weights, checkpoints or a channel robustness method. "
            "Future method selection should use validation data."
        ),
        PageBreak(),
        p("REPRODUCIBILITY / REVIEW RESPONSE", "Label"),
        p("Reproduce the revised figures", "Hero"),
        p("From the repository root, after Git LFS download:"),
        Preformatted(
            "uv sync --extra dev --extra report\n"
            "uv run semantic-channel \\\n"
            "  --config configs/baseline/cifar10.yaml \\\n"
            "  --checkpoint outputs/cifar10-resnet18-pretrained-baseline/best.pt \\\n"
            "  --codebook-dir \\\n"
            "    outputs/cifar10-resnet18-pretrained-baseline/aligned_codebook \\\n"
            "  --sweep --seed 42 --device cpu\n"
            "uv run python scripts/plot_channel_sweep.py\n"
            "uv run python scripts/build_channel_report.py",
            styles["CodeBlock"],
        ),
        Spacer(1, 13),
        p(
            "The sweep refuses a configured evaluation batch limit and verifies "
            "full test coverage. Source hashes, sample counts, class counts, "
            "channel settings and software version are saved with the results."
        ),
        table(
            [
                ["Feedback", "Revision"],
                ["1. Normalization", "L2 definition, numeric example and zero-vector exception."],
                ["2. Cosine formula", "Expanded formula, normalized dot product and argmax rule."],
                [
                    "3. Accuracy population",
                    "Explicit full-test denominator and train/validation/test roles.",
                ],
                [
                    "4. Misalignment",
                    "Clarified that this experiment did not induce or evaluate misalignment.",
                ],
                ["5. Two figures", "Full-test erasure-rate and noise-power sweeps with seed 42."],
                [
                    "6. Full erasure",
                    "Uniform random prototype selection, retained in the test denominator.",
                ],
            ],
            [130, 369],
        ),
        Spacer(1, 12),
        p(
            "Evidence: outputs/cifar10-resnet18-pretrained-baseline/<br/>"
            "channel_sweep/summary.json and metrics.csv.<br/>"
            "Figures: output/figures/channel_sweep/ (PNG and SVG).<br/>"
            "Report copies: output/pdf/ and phase3/.",
            "Small",
        ),
        p(
            '<link href="https://github.com/dani-dehghani/KBs-mismatch" color="#087F8C">'
            "github.com/dani-dehghani/KBs-mismatch</link>"
        ),
    ]
    # Keep the submitted first version inspectable instead of silently losing its history.
    archive = ROOT / "phase3/archive/semantic_channel_simulation_report_v1.pdf"
    if OUTPUT.exists() and not archive.exists():
        archive.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(OUTPUT, archive)
    OUTPUT.parent.mkdir(parents=True, exist_ok=True)
    SimpleDocTemplate(
        str(OUTPUT),
        rightMargin=48,
        leftMargin=48,
        topMargin=42,
        bottomMargin=62,
        title="Semantic Channel Simulation - Revision 2",
        author="Nafas Mohebi",
    ).build(story, onFirstPage=footer, onLaterPages=footer)
    phase = ROOT / "phase3/semantic_channel_simulation.pdf"
    phase.parent.mkdir(parents=True, exist_ok=True)
    shutil.copyfile(OUTPUT, phase)
    print(OUTPUT)


if __name__ == "__main__":
    main()
