"""Export source-backed 3D figures and an English PDF for the two-noise sweep."""
# ruff: noqa: E501

from __future__ import annotations

import json
import zipfile
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.colors import Normalize
from reportlab.lib import colors
from reportlab.lib.pagesizes import A3, landscape
from reportlab.lib.styles import ParagraphStyle
from reportlab.pdfgen import canvas
from reportlab.platypus import Paragraph, Table, TableStyle

from semantic_drift.drift_data import file_hash, write_json

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "outputs/cifar10-resnet18-pretrained-baseline/channel_surface_v1"
FIGS = ROOT / "output/figures/channel_surface"
PDF = ROOT / "output/pdf/channel_erasure_3d_report.pdf"
METHODS = ("off", "periodic_clean", "periodic_impaired")
LABELS = ("OFF", "ON / intact updates", "ON / impaired updates")
BLUR = ("tx_only_blur", "rx_only_blur")
CONTROL = ("tx_only_clean", "rx_only_clean", "no_update")
NAMES = {
    "tx_only_blur": "Tx learns / blurred training",
    "rx_only_blur": "Rx learns / blurred training",
    "tx_only_clean": "Tx learns / clean training",
    "rx_only_clean": "Rx learns / clean training",
    "no_update": "No local learning",
}
PAYLOAD_NAMES = {
    "prototype": "Prototype task messages",
    "raw": "Direct image messages (raw)",
    "unit": "Direct image messages (unit norm control)",
}
NAVY = "#182D48"


def read(name):
    return json.loads((DATA / name).read_text())


def lookup(rows):
    return {
        (r["payload"], r["noise_std"], r["condition"], r["method"], r["round"], r["erasure"]): r
        for r in rows
    }


def figure(data, payload, sigma, conditions, stem):
    plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 10})
    fig = plt.figure(figsize=(15.3, 4.2 * len(conditions)))
    xs, ys = np.meshgrid(np.arange(21), np.arange(11) * 10)
    for i, condition in enumerate(conditions):
        for j, method in enumerate(METHODS):
            ax = fig.add_subplot(len(conditions), 3, i * 3 + j + 1, projection="3d")
            zs = np.array(
                [
                    [
                        data[payload, sigma, condition, method, r, p / 10]["mean_accuracy_percent"]
                        for r in range(21)
                    ]
                    for p in range(11)
                ]
            )
            assert zs.shape == (11, 21) and np.isfinite(zs).all()
            ax.plot_surface(
                xs,
                ys,
                zs,
                cmap="cividis",
                norm=Normalize(0, 100),
                rstride=1,
                cstride=1,
                linewidth=0.25,
                edgecolor="#3D4650",
                antialiased=True,
                alpha=0.94,
            )
            ax.set(
                xlim=(0, 20),
                ylim=(0, 100),
                zlim=(0, 100),
                xticks=[0, 5, 10, 15, 20],
                yticks=[0, 50, 100],
                zticks=[0, 50, 100],
            )
            ax.set_xlabel("Learning round", labelpad=6)
            ax.set_ylabel("Erasure rate (%)", labelpad=7)
            ax.set_zlabel("Test accuracy (%)", labelpad=7)
            ax.set_title(f"{NAMES[condition]}\n{LABELS[j]}", fontsize=12, pad=9)
            ax.view_init(elev=25, azim=-125)
            ax.set_box_aspect((1.25, 1, 0.8))
            ax.tick_params(labelsize=9, pad=0)
            for axis in (ax.xaxis, ax.yaxis, ax.zaxis):
                axis.pane.fill = False
    fig.subplots_adjust(left=0.02, right=0.94, top=0.84, bottom=0.10, hspace=0.28, wspace=0.08)
    fig.suptitle(
        f"{PAYLOAD_NAMES[payload]} | noise standard deviation = {sigma:g}",
        fontsize=18,
        color=NAVY,
        y=0.985,
    )
    fig.text(
        0.5,
        0.935,
        "Mean of seeds 42, 43, 44 | all 10,000 test images per seed and grid point",
        ha="center",
        fontsize=11,
    )
    cb_ax = fig.add_axes((0.964, 0.22, 0.012, 0.52))
    fig.colorbar(
        matplotlib.cm.ScalarMappable(norm=Normalize(0, 100), cmap="cividis"),
        cax=cb_ax,
        label="Mean test accuracy (%)",
        ticks=[0, 25, 50, 75, 100],
    )
    fig.text(
        0.04,
        0.025,
        "Grid: every round, erasure in 10% steps. Surface connects measured grid points; no fitted model.\n"
        "Alignment at rounds 5, 10, 15, 20, before scoring. Impaired updates use the task channel's noise and erasure settings.",
        fontsize=10,
    )
    target = FIGS / f"{stem}.png"
    fig.savefig(target, dpi=200, facecolor="white")
    plt.close(fig)
    return target


def main():
    FIGS.mkdir(parents=True, exist_ok=True)
    PDF.parent.mkdir(parents=True, exist_ok=True)
    audit, complete = read("audit.json"), read("run_complete.json")
    assert audit["passed"] and audit["metrics_sha256"] == file_hash(DATA / "metrics.csv")
    assert audit["summary_sha256"] == file_hash(DATA / "summary.json")
    data = lookup(read("summary.json"))
    figure_specs = []
    for payload in ("prototype", "raw"):
        for sigma in (0.1, 0.01):
            stem = f"{payload}_noise_{str(sigma).replace('.', '_')}"
            figure_specs.append(
                (
                    figure(data, payload, sigma, BLUR, stem),
                    f"Main figure {len(figure_specs) + 1}",
                    payload,
                    sigma,
                    False,
                )
            )
    for payload in ("prototype", "raw"):
        for sigma in (0.1, 0.01):
            stem = f"{payload}_controls_noise_{str(sigma).replace('.', '_')}"
            figure_specs.append(
                (
                    figure(data, payload, sigma, CONTROL, stem),
                    "Appendix / clean training and no-learning controls",
                    payload,
                    sigma,
                    True,
                )
            )
    for sigma in (0.1, 0.01):
        stem = f"unit_direct_noise_{str(sigma).replace('.', '_')}"
        figure_specs.append(
            (
                figure(data, "unit", sigma, BLUR, stem),
                "Appendix / equal-norm direct-message control",
                "unit",
                sigma,
                False,
            )
        )
    width, height = landscape(A3)
    c = canvas.Canvas(str(PDF), pagesize=(width, height))
    c.setTitle("Accuracy, learning rounds and erasure - two noise levels")
    c.setAuthor("Semantic Drift Project")
    page = 0
    style = ParagraphStyle(
        "body", fontName="Helvetica", fontSize=15, leading=22, textColor=colors.HexColor(NAVY)
    )

    def para(text, y, size=15, w=None):
        s = ParagraphStyle("local", parent=style, fontSize=size, leading=size * 1.45)
        obj = Paragraph(text, s)
        _, h = obj.wrap(w or width - 100, height)
        obj.drawOn(c, 50, y - h)
        return y - h - 15

    def header(title, subtitle):
        nonlocal page
        page += 1
        c.setFillColor(colors.HexColor(NAVY))
        c.setFont("Helvetica-Bold", 25)
        c.drawString(50, height - 48, title)
        c.setFont("Helvetica", 12)
        c.drawString(50, height - 72, subtitle)
        c.setStrokeColor(colors.HexColor("#CCD4DE"))
        c.line(50, 38, width - 50, 38)
        c.setFont("Helvetica", 10)
        c.drawString(
            50, 23, "Semantic drift | CIFAR-10 | fixed-grid extension of saved local-learning runs"
        )
        c.drawRightString(width - 50, 23, str(page))

    header(
        "Accuracy across learning rounds and erasure",
        "Two noise levels | prototype and direct-image task messages",
    )
    y = height - 112
    paragraphs = [
        "<b>Noise is defined here as standard deviation.</b> The two runs use sigma = 0.1 and sigma = 0.01. "
        "Their Gaussian noise powers per coordinate, before erasure, are sigma squared = 0.01 and 0.0001. "
        "This interpretation was made explicit before running; the supervisor's original numbers did not specify units.",
        "<b>Fixed grid.</b> Rounds 0-20; erasure probabilities 0, 0.1, ..., 1; seeds 42, 43, 44. "
        "Every displayed point averages three accuracies, each calculated as 100 x correct predictions / 10,000 "
        "on the complete CIFAR-10 test set (1,000 images per class). These are the same test images reused across settings.",
        "<b>Task channel.</b> received = mask x (message + sigma x standard-normal noise), coordinate by coordinate. "
        "Each mask entry is zero with probability p. Noise is applied first; no energy compensation follows erasure. "
        "Cosine decoding normalizes the received vector and compares it to the receiver's ten prototypes.",
        "<b>Alignment policies.</b> OFF: no exchange. ON / intact: a clean full codebook replaces the receiver's book "
        "at rounds 5, 10, 15 and 20. ON / impaired: the exchange passes through the same sigma/p setting as task messages "
        "with separate random draws. Corrections persist. Later receiver learning starts from the corrected book.",
        "<b>Message designs.</b> Prototype: Tx selects and sends a unit class prototype. Direct raw: Tx sends the image's "
        "128-dimensional embedding without a class decision; its codebook is retained only for alignment. "
        "Raw embeddings have larger energy. Equal absolute noise is not equal SNR; unit-direct controls are included.",
        "<b>Boundary and uncertainty.</b> At 100% erasure, all task coordinates are zero and the receiver chooses a "
        "seeded random class (expected accuracy 10%). An all-zero alignment prototype retains the previous receiver row. "
        "Surfaces show means, not confidence intervals; sample SD across three seeds is retained in summary.json. "
        "The previously used test set is descriptive evidence, not a new untouched holdout.",
    ]
    for text in paragraphs:
        y = para(text, y)
    c.showPage()
    for path, label, payload, sigma, _control in figure_specs:
        header(label, f"{PAYLOAD_NAMES[payload]} | sigma = {sigma:g} | power = {sigma * sigma:g}")
        from PIL import Image

        with Image.open(path) as im:
            iw, ih = im.size
        box_w, box_h = width - 75, height - 125
        scale = min(box_w / iw, box_h / ih)
        dw, dh = iw * scale, ih * scale
        c.drawImage(str(path), (width - dw) / 2, 48 + (box_h - dh) / 2, width=dw, height=dh)
        c.showPage()
    header(
        "Numerical reference: round 20, erasure 70%",
        "Mean test accuracy (%) and sample SD across seeds 42, 43, 44",
    )
    table_rows = [
        ["Task message", "Local learning", "Noise std", "OFF", "ON / intact", "ON / impaired"]
    ]
    for payload in ("prototype", "raw", "unit"):
        for condition in BLUR:
            for sigma in (0.1, 0.01):
                values = []
                for method in METHODS:
                    row = data[payload, sigma, condition, method, 20, 0.7]
                    values.append(
                        f"{row['mean_accuracy_percent']:.2f} +/- {row['sample_sd_pp']:.2f}"
                    )
                table_rows.append(
                    [
                        {"prototype": "Prototype", "raw": "Direct raw", "unit": "Direct unit"}[
                            payload
                        ],
                        "Tx / blur" if condition.startswith("tx") else "Rx / blur",
                        str(sigma),
                        *values,
                    ]
                )
    table = Table(table_rows, colWidths=[150, 150, 110, 205, 205, 205], rowHeights=[34] + [31] * 12)
    table.setStyle(
        TableStyle(
            [
                ("BACKGROUND", (0, 0), (-1, 0), colors.HexColor(NAVY)),
                ("TEXTCOLOR", (0, 0), (-1, 0), colors.white),
                ("FONTNAME", (0, 0), (-1, 0), "Helvetica-Bold"),
                ("FONTSIZE", (0, 0), (-1, -1), 13),
                ("VALIGN", (0, 0), (-1, -1), "MIDDLE"),
                ("ROWBACKGROUNDS", (0, 1), (-1, -1), [colors.HexColor("#F0F3F7"), colors.white]),
                ("LINEBELOW", (0, 0), (-1, 0), 1, colors.HexColor(NAVY)),
            ]
        )
    )
    _, th = table.wrap(width - 100, height)
    table.drawOn(c, 50, height - 110 - th)
    y = height - 130 - th
    y = para(
        "<b>Read the result carefully.</b> Lower noise markedly improves the prototype-message reference cases. "
        "For raw direct messages at 70% erasure, OFF and intact results change very little; damaged-update results "
        "improve. Erasure and the unit-norm alignment payload remain consequential. Small changes are not claims of significance.",
        y,
        13,
    )
    y = para(
        f"<b>Validation.</b> {complete['rows']:,} metric rows; {complete['image_evaluations']:,} repeated image evaluations, "
        "10,000 distinct test images. All 2,835 rows at sigma=0.1, p=0.7 exactly match prior prediction hashes. "
        f"Independent checks reconstructed {audit['all_book_states_reconstructed']:,} books and replayed "
        f"{audit['stratified_prediction_rows_replayed']:,} sampled prediction rows, plus all zero-message cases. "
        "No model or distance rule was selected using this grid.",
        y,
        12,
    )
    y = para(
        "<b>Reproduce from repository root</b><br/>"
        "uv run python -m semantic_drift.channel_surface<br/>"
        "uv run python scripts/verify_channel_surface.py<br/>"
        "uv run python scripts/build_channel_surface_report.py<br/>"
        "Evidence: outputs/cifar10-resnet18-pretrained-baseline/channel_surface_v1/ "
        "(protocol, per-seed metrics.csv, summary.json, receiver books and audit). "
        "Requires the original local-learning trajectories and feature cache. No additional training is run.",
        y,
        11,
    )
    assert y > 45, y
    c.showPage()
    header(
        "Clean versus blurred training: matched comparison",
        "Round 20 | erasure 70% | all 10,000 test images | mean accuracy (%) +/- sample SD, 3 seeds",
    )
    comparison = [
        ["Task message", "Local learning", "Noise std", "OFF", "ON / intact", "ON / impaired"]
    ]
    for payload in ("prototype", "raw", "unit"):
        for side in ("tx", "rx"):
            for sigma in (0.1, 0.01):
                for training in ("clean", "blur"):
                    vals = [
                        data[payload, sigma, f"{side}_only_{training}", m, 20, 0.7] for m in METHODS
                    ]
                    comparison.append(
                        [
                            {"prototype": "Prototype", "raw": "Direct raw", "unit": "Direct unit"}[
                                payload
                            ],
                            f"{side.upper()} / {training}",
                            f"{sigma:g}",
                            *[
                                f"{v['mean_accuracy_percent']:.2f} +/- {v['sample_sd_pp']:.2f}"
                                for v in vals
                            ],
                        ]
                    )
    ct = Table(comparison, colWidths=[150, 150, 110, 205, 205, 205], rowHeights=[30] + [23] * 24)
    ct.setStyle(
        TableStyle(
            [
                ("BACKGROUND", (0, 0), (-1, 0), colors.HexColor(NAVY)),
                ("TEXTCOLOR", (0, 0), (-1, 0), colors.white),
                ("FONTNAME", (0, 0), (-1, 0), "Helvetica-Bold"),
                ("FONTSIZE", (0, 0), (-1, -1), 12),
                ("VALIGN", (0, 0), (-1, -1), "MIDDLE"),
                ("ROWBACKGROUNDS", (0, 1), (-1, -1), [colors.HexColor("#F0F3F7"), colors.white]),
                *[
                    ("LINEBELOW", (0, i), (-1, i), 0.4, colors.HexColor("#BBC6D3"))
                    for i in range(2, 25, 2)
                ],
            ]
        )
    )
    _, ch = ct.wrap(width - 100, height)
    ct.drawOn(c, 50, height - 105 - ch)
    y = para(
        "<b>Read each adjacent pair:</b> same message type, learning endpoint, noise, erasure, "
        "round and alignment policy; only the local training-image condition differs. "
        "Clean training still includes local learning. Evaluation images are clean in both cases; "
        "the communication channel remains impaired. No-learning controls are a separate condition.",
        height - 123 - ch,
        12,
    )
    assert y > 45, y
    c.showPage()
    c.save()
    write_json(
        FIGS / "sources.json",
        {
            "summary_sha256": file_hash(DATA / "summary.json"),
            "audit_sha256": file_hash(DATA / "audit.json"),
            "builder_sha256": file_hash(Path(__file__)),
            "figures": [str(s[0].relative_to(ROOT)) for s in figure_specs],
            "pdf_pages": page,
        },
    )
    archive = ROOT / "output/channel_erasure_3d_figures.zip"
    with zipfile.ZipFile(archive, "w", zipfile.ZIP_DEFLATED) as z:
        for path, *_ in figure_specs:
            z.write(path, path.name)
        for name in ("metrics.csv", "summary.json", "protocol.json", "audit.json"):
            z.write(DATA / name, f"data/{name}")
    print(f"Created {page}-page report and {len(figure_specs)} figure files: {PDF}")


if __name__ == "__main__":
    main()
