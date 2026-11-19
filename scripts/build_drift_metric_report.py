"""Build the English Experiment 2 report and standalone scientific figures."""

# ruff: noqa: E501
from __future__ import annotations

import csv
import hashlib
import json
import statistics
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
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
DATA = ROOT / "outputs/cifar10-resnet18-pretrained-baseline/drift_metric_comparison_v1"
FIG = ROOT / "output/figures/drift_metric_comparison"
PDF = ROOT / "output/pdf/drift_metric_comparison_report.pdf"
NAVY, TEAL = "#102A43", "#087F8C"
LABELS = {
    "no_update": "No learning",
    "tx_only_clean": "Tx / clean",
    "tx_only_blur": "Tx / blur",
    "rx_only_clean": "Rx / clean",
    "rx_only_blur": "Rx / blur",
}
PALETTE = ["#7A8594", "#008E9B", "#D95945", "#7057A3", "#B28B19"]
styles = getSampleStyleSheet()
for name, size, lead, color in (
    ("Hero", 25, 29, NAVY),
    ("Body", 10, 14, NAVY),
    ("Note", 8.5, 11.5, NAVY),
    ("Kicker", 9, 12, TEAL),
):
    styles.add(
        ParagraphStyle(
            name,
            fontName="Helvetica-Bold" if name in ("Hero", "Kicker") else "Helvetica",
            fontSize=size,
            leading=lead,
            textColor=colors.HexColor(color),
            spaceAfter=9,
        )
    )
styles.add(ParagraphStyle("Mono", fontName="Courier", fontSize=8, leading=11))


def read(path):
    return json.loads(path.read_text())


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def p(text, style="Body"):
    return Paragraph(text, styles[style])


def table(rows, widths, font="Note"):
    result = Table(
        [[p(str(x), font) for x in row] for row in rows],
        colWidths=widths,
        hAlign="LEFT",
        repeatRows=1,
    )
    result.setStyle(
        TableStyle(
            [
                ("BACKGROUND", (0, 0), (-1, 0), colors.HexColor("#DDEFF1")),
                ("ROWBACKGROUNDS", (0, 1), (-1, -1), [colors.white, colors.HexColor("#F3F6F9")]),
                ("VALIGN", (0, 0), (-1, -1), "TOP"),
                ("LEFTPADDING", (0, 0), (-1, -1), 6),
                ("RIGHTPADDING", (0, 0), (-1, -1), 6),
                ("TOPPADDING", (0, 0), (-1, -1), 6),
                ("BOTTOMPADDING", (0, 0), (-1, -1), 5),
            ]
        )
    )
    return result


def save(fig, name):
    for ext in ("png", "svg"):
        fig.savefig(FIG / f"{name}.{ext}", dpi=220, facecolor="white", bbox_inches="tight")
    plt.close(fig)


def picture(name, width=499):
    from PIL import Image as PILImage

    path = FIG / f"{name}.png"
    with PILImage.open(path) as im:
        height = width * im.height / im.width
    return Image(str(path), width=width, height=height)


def fmt(x, digits=3):
    return "undefined" if x is None else f"{x:.{digits}f}"


def seed_stat(result, key, scale=1):
    values = [r[key] * scale for r in result["per_seed"].values() if r[key] is not None]
    return (
        f"{statistics.mean(values):.3f} +/- {statistics.stdev(values):.3f}"
        if len(values) > 1
        else "undefined"
    )


def plots(summary, rows, lock, curves):
    definitions = summary["metric_definitions"]
    metrics = list(definitions)
    plt.rcParams.update(
        {
            "font.family": "DejaVu Sans",
            "font.size": 9,
            "axes.spines.top": False,
            "axes.spines.right": False,
            "axes.labelcolor": NAVY,
            "text.color": NAVY,
        }
    )
    fig, axes = plt.subplots(1, 2, figsize=(10.5, 6), layout="constrained", sharey=True)
    for ax, payload in zip(axes, ("prototype", "direct"), strict=True):
        y = np.arange(len(metrics))
        for split, offset, color in (("validation", -0.18, "#A7B9C9"), ("test", 0.18, TEAL)):
            values = [summary["results"][payload][split][m]["spearman"] for m in metrics]
            ax.barh(y + offset, values, height=0.32, color=color, label=split.capitalize())
        ax.axhline(5.5, color="#777777", lw=0.7, ls="--")
        ax.set_yticks(y, [definitions[m][0] for m in metrics])
        ax.set_xlim(-0.05, 1.02)
        ax.set_xlabel("Spearman correlation with task error")
        ax.set_title(
            f"{'A. Prototype messages' if payload == 'prototype' else 'B. Direct image embeddings'}",
            loc="left",
            weight="bold",
        )
        ax.grid(axis="x", alpha=0.2)
    axes[0].invert_yaxis()
    axes[0].legend(loc="lower right", fontsize=8)
    save(fig, "correlation_comparison")

    fig, axes = plt.subplots(2, 2, figsize=(10.5, 8), layout="constrained")
    for i, payload in enumerate(("prototype", "direct")):
        for j, group in enumerate(("diagnostic", "observable")):
            ax = axes[i, j]
            for m in metrics:
                if definitions[m][1] != group:
                    continue
                selected = [
                    r
                    for r in curves
                    if r["payload"] == payload and r["split"] == "test" and r["metric"] == m
                ]
                (line,) = ax.plot(
                    [float(r["false_alarm_rate"]) for r in selected],
                    [float(r["missed_detection_rate"]) for r in selected],
                    lw=1.5,
                    label=definitions[m][0],
                    alpha=0.9,
                )
                point = summary["results"][payload]["test"][m]
                ax.scatter(
                    point["false_alarm_rate"],
                    point["missed_detection_rate"],
                    s=28,
                    color=line.get_color(),
                    zorder=4,
                )
            ax.plot([0, 1], [1, 0], ":", color="#999999", lw=1)
            ax.axvline(0.05, color="#777777", ls="--", lw=0.7)
            ax.set(
                xlim=(-0.025, 1.025),
                ylim=(-0.025, 1.025),
                xlabel="False-alarm rate",
                ylabel="Missed-detection rate",
            )
            ax.set_title(
                f"{'ABCD'[i * 2 + j]}. {payload.title()} / {group}", loc="left", weight="bold"
            )
            ax.legend(fontsize=7, loc="upper right")
            ax.grid(alpha=0.15)
    save(fig, "detection_roc")

    fig, axes = plt.subplots(2, 2, figsize=(10.5, 7.3), layout="constrained")
    for j, payload in enumerate(("prototype", "direct")):
        for condition, color in zip(LABELS, PALETTE, strict=True):
            chosen = [
                r
                for r in rows
                if r["split"] == "test" and r["payload"] == payload and r["condition"] == condition
            ]
            for i, metric in enumerate(("accuracy", "usage_kl")):
                values = np.array(
                    [
                        [
                            r[metric]
                            for r in sorted(chosen, key=lambda r: r["round"])
                            if r["seed"] == seed
                        ]
                        for seed in (42, 43, 44)
                    ]
                )
                if metric == "accuracy":
                    values *= 100
                mean, sd = values.mean(0), values.std(0, ddof=1)
                axes[i, j].plot(range(21), mean, color=color, label=LABELS[condition], lw=1.8)
                axes[i, j].fill_between(range(21), mean - sd, mean + sd, color=color, alpha=0.12)
        axes[0, j].axhline(80.36, color="#333333", ls="--", lw=0.9, label="5 pp drop boundary")
        threshold = lock["selection"][payload]["metrics"]["usage_kl"]["threshold"]
        axes[1, j].axhline(
            threshold, color="#333333", ls="--", lw=0.9, label="Frozen alarm threshold"
        )
        axes[0, j].set_title(f"{payload.title()} messages", weight="bold", loc="left")
        axes[0, j].set_ylabel("Test accuracy (%)")
        axes[1, j].set_ylabel("Rx usage KL (natural log)")
        axes[0, j].set_ylim(53, 89)
        for ax in axes[:, j]:
            ax.set_xlabel("Local learning round")
            ax.set_xticks([0, 5, 10, 15, 20])
            ax.grid(alpha=0.15)
        axes[0, j].legend(fontsize=7, loc="lower left", ncol=2)
        axes[1, j].legend(fontsize=7, loc="upper left")
    save(fig, "signal_vs_round")

    fig, axes = plt.subplots(2, 2, figsize=(10.5, 7.4), layout="constrained")
    for i, payload in enumerate(("prototype", "direct")):
        for j, metric in enumerate(("usage_kl", "prototype_l2")):
            ax = axes[i, j]
            selected = [
                c
                for c in curves
                if c["payload"] == payload
                and c["split"] == "test"
                and c["metric"] == metric
                and abs(float(c["threshold"])) < 1e20
            ]
            x = [float(c["threshold"]) for c in selected]
            y = [
                float(c["mean_detected_delay"]) if c["mean_detected_delay"] else np.nan
                for c in selected
            ]
            ax.plot(x, y, color=TEAL, lw=1.8, label="Mean detected delay")
            ax.set_ylim(-0.4, 12)
            ax.set_ylabel("Delay (rounds; detected episodes only)")
            ax.set_xlabel(f"{definitions[metric][0]} alarm threshold")
            ax.axvline(
                lock["selection"][payload]["metrics"][metric]["threshold"],
                color="#D95945",
                ls="--",
                label="Validation choice",
            )
            ax2 = ax.twinx()
            ax2.step(
                x,
                [int(c["detected_episodes"]) for c in selected],
                where="post",
                color="#999999",
                lw=1,
                ls=":",
            )
            ax2.set_ylim(-0.1, 3.15)
            ax2.set_yticks([0, 1, 2, 3])
            ax2.set_ylabel("Detected episodes / 3", color="#777777")
            ax.set_title(
                f"{'ABCD'[i * 2 + j]}. {payload.title()} / {definitions[metric][0]}",
                loc="left",
                weight="bold",
            )
            ax.legend(fontsize=7, loc="upper left")
            ax.grid(alpha=0.15)
    save(fig, "delay_vs_threshold")

    # Full ten-metric panels are supplied as standalone figures, keeping the main PDF readable.
    for payload in ("prototype", "direct"):
        fig, axes = plt.subplots(5, 2, figsize=(11, 16), layout="constrained")
        for ax, metric in zip(axes.flat, metrics, strict=True):
            chosen = [
                c
                for c in curves
                if c["payload"] == payload
                and c["split"] == "test"
                and c["metric"] == metric
                and abs(float(c["threshold"])) < 1e20
            ]
            x = [float(c["threshold"]) for c in chosen]
            ax.plot(
                x,
                [
                    float(c["mean_detected_delay"]) if c["mean_detected_delay"] else np.nan
                    for c in chosen
                ],
                color=TEAL,
            )
            ax.axvline(
                lock["selection"][payload]["metrics"][metric]["threshold"], color="#D95945", ls="--"
            )
            ax.set_title(definitions[metric][0], loc="left")
            ax.set(xlabel="Threshold", ylabel="Delay (rounds)", ylim=(-0.3, 12))
            twin = ax.twinx()
            twin.step(
                x,
                [int(c["detected_episodes"]) for c in chosen],
                where="post",
                color="#999999",
                ls=":",
            )
            twin.set(ylim=(-0.1, 3.15), yticks=[0, 1, 2, 3], ylabel="Detected / 3")
            ax.grid(alpha=0.15)
        fig.suptitle(
            f"{payload.title()} messages: delay versus validation-grid thresholds\nSolid: conditional mean delay. Dotted: detected episodes. Dashed: frozen threshold.",
            fontsize=12,
        )
        save(fig, f"all_delays_{payload}")


def footer(canvas, doc):
    canvas.setStrokeColor(colors.HexColor(TEAL))
    canvas.line(48, 45, 547, 45)
    canvas.setFont("Helvetica", 8)
    canvas.setFillColor(colors.HexColor(NAVY))
    canvas.drawString(48, 31, "KBs Mismatch | Experiment 2 | November 2026")
    canvas.drawRightString(547, 31, str(doc.page))


def main():
    FIG.mkdir(parents=True, exist_ok=True)
    summary, lock, audit = (
        read(DATA / f"{n}.json") for n in ("summary", "validation_selection", "audit")
    )
    assert audit["passed"] and sha(DATA / "summary.json") == audit["summary_sha256"]
    assert sha(DATA / "metrics.json") == audit["metrics_sha256"]
    assert sha(ROOT / "scripts/verify_drift_metrics.py") == audit["verifier_sha256"]
    rows = read(DATA / "metrics.json")
    curves = list(csv.DictReader((DATA / "threshold_curves.csv").open()))
    plots(summary, rows, lock, curves)
    definitions = summary["metric_definitions"]
    result = summary["results"]
    story = [
        p("EXPERIMENT 2 / DRIFT-METRIC COMPARISON", "Kicker"),
        p("Which signals detect<br/>degradation?", "Hero"),
        p(
            "A receiver-side class-usage signal detects the declared accuracy drop earlier than prototype distance in this recorded experiment. This is a result on three blur-driven trajectories, not evidence of a universal detector."
        ),
        table(
            [
                ["Frozen validation choice", "Prototype messages", "Direct embeddings"],
                ["Receiver signal", "Rx usage KL", "Rx usage KL"],
                [
                    "Alarm threshold",
                    fmt(lock["selection"]["prototype"]["metrics"]["usage_kl"]["threshold"], 6),
                    fmt(lock["selection"]["direct"]["metrics"]["usage_kl"]["threshold"], 6),
                ],
                ["Test false alarms", "0 / 264 negative rounds", "3 / 265 negative rounds"],
                ["Test misses", "0 / 36 positive rounds", "0 / 35 positive rounds"],
                ["Detected episodes / delay", "3 / 3; 0 rounds", "3 / 3; 0 rounds"],
            ],
            [181, 159, 159],
        ),
        Spacer(1, 14),
        p("What was held fixed", "Kicker"),
        p(
            "The same frozen ResNet-18 backbone, saved local head trajectories and evolving codebooks as the earlier independent-learning study. Five conditions: no learning, Tx learns on clean/blurred images, and Rx learns on clean/blurred images. Three local seeds: 42, 43, 44. Rounds 0-20. No noise, erasure or realignment."
        ),
        p(
            "Primary path: send the selected Tx prototype. Secondary path: send the image embedding directly. Both use cosine decoding at Rx. Raw and unit direct messages are equivalent here because the channel is clean and Rx normalizes them."
        ),
        p(
            "Each validation point uses all 3,500 remaining validation images; each test point uses all 10,000 CIFAR-10 test images. The separate 1,000 probes measure paired representations. All ten metrics and both payloads were retained, including weak results.",
            "Note",
        ),
        p(
            "Scope: a retrospective threshold-detector benchmark (brief, equation 12). It does not yet run event-triggered realignment or test robustness to channel noise.",
            "Note",
        ),
        PageBreak(),
    ]

    story += [
        p("DEFINITIONS / ACCESS MATTERS", "Kicker"),
        p("Ten metrics, two access levels", "Hero"),
        p(
            "Let c<sub>T,q</sub> and c<sub>R,q</sub> be unit class prototypes. Z<sub>T</sub>, Z<sub>R</sub> contain raw embeddings of the same 1,000 probes. All metrics are oriented so larger means more suspected trouble."
        ),
        table(
            [
                ["Cross-endpoint diagnostic", "Definition / interpretation"],
                [
                    "Prototype cosine",
                    "Mean over classes of 1 - c<sub>T,q</sub><super>T</super>c<sub>R,q</sub>.",
                ],
                [
                    "Prototype L2",
                    "Mean Euclidean norm ||c<sub>T,q</sub> - c<sub>R,q</sub>||. Per-class squared L2 = 2 x cosine distance; averaging before/after the square root differs.",
                ],
                [
                    "Procrustes RMS",
                    "min<sub>Q: Q<super>T</super>Q=I</sub> ||Z<sub>T</sub>Q - Z<sub>R</sub>||<sub>F</sub> / sqrt(1000). No centering or scaling; the fitted rotation is diagnostic only.",
                ],
                [
                    "1 - CKA",
                    "With column-centered X,Y: 1 - ||X<super>T</super>Y||<sub>F</sub><super>2</super> / (||X<super>T</super>X||<sub>F</sub> ||Y<super>T</super>Y||<sub>F</sub>).",
                ],
                [
                    "Probe class KL",
                    "sum<sub>q</sub> P<sub>T</sub>(q) ln[P<sub>T</sub>(q)/P<sub>R</sub>(q)], using the two local probe-prediction histograms.",
                ],
                [
                    "Probe disagreement",
                    "Fraction of probes with different local Tx and local Rx class predictions. Each endpoint uses its own head and book.",
                ],
            ],
            [134, 365],
        ),
        Spacer(1, 10),
        p(
            "Receiver-only signals use received messages, Rx prototypes and the frozen validation reference; they do not use true labels or the Tx model.",
            "Note",
        ),
        table(
            [
                ["Receiver-observable signal", "Definition (mean over task-message batch)"],
                [
                    "1 - confidence",
                    "1 - max softmax(s), where s is the vector of ten cosine scores; fixed temperature 1. These are not calibrated correctness probabilities.",
                ],
                ["1 - cosine margin", "1 - (largest cosine score - second largest cosine score)."],
                ["1 - best cosine", "1 - maximum cosine similarity to an Rx prototype."],
                [
                    "Rx usage KL",
                    "KL(current Rx predicted-class histogram || aligned validation Rx histogram). Both histograms add one count per class before normalization; natural logarithms.",
                ],
            ],
            [134, 365],
        ),
        PageBreak(),
    ]

    story += [
        p("ASSOCIATION / RANKINGS FROZEN ON VALIDATION", "Kicker"),
        p("Correlation is not a detector", "Hero"),
        picture("correlation_comparison"),
        p(
            "Correlation uses rounds 1-20: 300 observations per payload and split. Dashed separator: the first six metrics require cross-endpoint information; the last four are receiver-observable. Task error is 1 - accuracy; signed accuracy degradation gives the same correlation because the baseline is constant within a split.",
            "Note",
        ),
    ]
    chosen_table = [
        ["Validation correlation winner", "Prototype: val / test rho", "Direct: val / test rho"]
    ]
    for group in ("diagnostic", "observable"):
        cells = []
        for payload in ("prototype", "direct"):
            m = summary["rankings"][payload][group]["best_correlation"]
            cells.append(
                f"{definitions[m][0]}<br/>{fmt(result[payload]['validation'][m]['spearman'])} / {fmt(result[payload]['test'][m]['spearman'])}"
            )
        chosen_table.append([group.title(), *cells])
    story += [
        table(chosen_table, [165, 167, 167]),
        Spacer(1, 9),
        p(
            "Receiver-only correlation and detection can select different signals: direct-message best-cosine distance has strong global correlation, yet misses many rounds at a low false-alarm operating point. Prototype geometry also grows during Rx learning while prototype-message accuracy stays at 85.36%. Geometric change is not equivalent to task failure.",
            "Note",
        ),
        PageBreak(),
    ]

    story += [
        p("DETECTION / LOWER LEFT IS BETTER", "Kicker"),
        p("False alarms versus misses", "Hero"),
        picture("detection_roc"),
        p(
            "Test curves use thresholds enumerated on validation. Circles mark the frozen validation operating point for each metric; dashed vertical line marks 5% false alarms. Overlapping curves can hide one another. These are the requested P_FA versus P_MD curves, not the more usual TPR-versus-FPR display.",
            "Note",
        ),
        p(
            "Selection rule: among thresholds with validation P_FA at most 5%, maximize detection rate; then prefer fewer false alarms and the larger threshold. Scores alarm only when strictly above the threshold. Test false alarms need not remain below 5%.",
            "Note",
        ),
        p(
            "The primary prototype task has 36 positive and 264 negative test rounds; direct messages have 35 positive and 265 negative rounds. All positive episodes are Tx learning with blur. The reported rank AUROC for Rx usage KL is 1.000 for both paths; the fixed direct threshold still produces three false alarms.",
            "Note",
        ),
        PageBreak(),
    ]

    story += [
        p("FROZEN OPERATING POINTS / FULL TEST SET", "Kicker"),
        p("What each alarm gets wrong", "Hero"),
    ]
    all_rows = [
        [
            "Metric",
            "Prototype<br/>FA% / miss%",
            "Direct<br/>FA% / miss%",
            "Delay: prototype / direct<br/>(detected / eligible)",
        ]
    ]
    for m in definitions:
        a, b = result["prototype"]["test"][m], result["direct"]["test"][m]

        def d(r):
            return (
                f"{fmt(r['delay']['mean_detected_delay'], 1)} ({r['delay']['detected_episodes']}/3)"
            )

        all_rows.append(
            [
                definitions[m][0],
                f"{100 * a['false_alarm_rate']:.2f} / {100 * a['missed_detection_rate']:.2f}",
                f"{100 * b['false_alarm_rate']:.2f} / {100 * b['missed_detection_rate']:.2f}",
                f"{d(a)} / {d(b)}",
            ]
        )
    story += [
        table(all_rows, [124, 101, 101, 173]),
        Spacer(1, 12),
        p(
            "P_FA = FP / (FP + TN). P_MD = FN / (TP + FN). A positive round means accuracy is at least 5 percentage points below that split's round-0 baseline. Five points is the fixed operational definition chosen for this analysis, not a requirement in the brief.",
            "Note",
        ),
        p(
            "Delay starts at the first positive round. An episode is detected at its first positive round with an alarm. Never-detected episodes have undefined delay; their absence must not be interpreted as rapid detection. Confidence and margin detect none of the direct-message episodes at their frozen thresholds.",
            "Note",
        ),
        p("Rx usage KL: event timing", "Kicker"),
    ]
    episodes = [["Payload / seed", "Onset", "Detection", "Delay", "Pre-onset alarms"]]
    for payload in ("prototype", "direct"):
        for e in result[payload]["test"]["usage_kl"]["delay"]["episodes"]:
            episodes.append(
                [
                    f"{payload.title()} / {e['seed']}",
                    e["onset"],
                    e["detection"],
                    e["delay"],
                    e["pre_onset_alarm_rounds"],
                ]
            )
    story += [
        table(episodes, [151, 70, 85, 65, 128]),
        Spacer(1, 8),
        p(
            "Zero-round delay means detection at the same observed degradation round, not advance prediction. One direct-message alarm occurs before the 5 pp boundary in seed 42; two other false alarms occur in non-event conditions. Confusion counts and every threshold are provided in the machine-readable evidence.",
            "Note",
        ),
        PageBreak(),
    ]

    story += [
        p("TIME COURSES / MEAN AND SAMPLE SD ACROSS THREE SEEDS", "Kicker"),
        p("When does the signal fire?", "Hero"),
        picture("signal_vs_round"),
        p(
            "Top: accuracy on all 10,000 test images per seed and round; dashed boundary is 85.36% - 5 pp = 80.36%. Bottom: Rx usage KL, with its validation-selected threshold. Lines are three-seed means; bands are +/- one sample SD. Alarm decisions are evaluated per seed, never on these averaged curves.",
            "Note",
        ),
        p(
            "Rx usage KL measures a change in the proportions of predicted classes, not a change in the true class distribution. The true test set stays balanced at 1,000 images per class. Here, degraded Tx representations distort the predictions enough to shift those proportions. This signal can fail if errors preserve the class histogram, and it can falsely alarm under a harmless change in class prevalence.",
            "Note",
        ),
        p(
            "Prototype messages can hide upstream error: Rx may confidently decode the exact prototype for the wrong Tx-selected class. That explains why high confidence is not proof of correct end-to-end decisions.",
            "Note",
        ),
        PageBreak(),
    ]

    story += [
        p("THRESHOLD SWEEP / DELAY AND CENSORING", "Kicker"),
        p("Earlier alarms have a cost", "Hero"),
        picture("delay_vs_threshold"),
        p(
            "Solid teal: mean delay among detected episodes. Dotted gray/right axis: how many of the three eligible episodes are detected. Dashed red: the threshold selected on validation. Gaps mean no episode is detected; they do not mean zero delay. Only finite observed-value thresholds are plotted; always/never alarm endpoints remain in the CSV.",
            "Note",
        ),
        p(
            "The selected prototype-L2 detector waits seven rounds after the 5 pp onset in all three prototype-message trajectories. Rx usage KL detects at onset here. L2 and cosine give the same selected prototype confusion counts; the recorded validation tie-breaking picks L2 by a small correlation difference, not by a demonstrated meaningful superiority.",
            "Note",
        ),
        p(
            "Delay can look smaller after raising a threshold if difficult episodes stop being detected and leave the average. Always read the detection-count curve alongside conditional delay. Standalone supplementary panels include all ten metrics for each payload; the report highlights the selected observable and geometric detectors.",
            "Note",
        ),
        PageBreak(),
    ]

    seed_rows = [
        ["Test statistic: Rx usage KL", "Prototype, seed mean +/- SD", "Direct, seed mean +/- SD"]
    ]
    for name, key, scale in (
        ("Spearman with task error", "spearman", 1),
        ("False-alarm rate (%)", "false_alarm_rate", 100),
        ("Missed-detection rate (%)", "missed_detection_rate", 100),
    ):
        seed_rows.append(
            [
                name,
                seed_stat(result["prototype"]["test"]["usage_kl"], key, scale),
                seed_stat(result["direct"]["test"]["usage_kl"], key, scale),
            ]
        )
    story += [
        p("INTERPRETATION / REPRODUCIBILITY", "Kicker"),
        p("A useful signal, within limits", "Hero"),
        table(seed_rows, [175, 162, 162]),
        Spacer(1, 10),
        p(
            "This supports the brief's requirement for an observable proxy in this controlled setting. It does not establish a general detector or demonstrate that correcting the codebook would recover the detected loss. Tx representation/classification damage and Rx mismatch are distinct causes."
        ),
        p("Measurement access and cost", "Kicker"),
        p(
            "Receiver proxies need no additional message when task vectors are already received. Matched-prototype diagnostics would require the Tx book: 40,960 raw float32 bits. Paired CKA/Procrustes would require 1,000 Tx embeddings: 4,096,000 raw bits, assuming shared probe inputs. Probe decisions can be sent in 4,000 fixed-width bits; ten histogram counts in 100 bits. These illustrative payloads exclude headers and probe-input distribution. No alignment or network exchange was actually executed.",
            "Note",
        ),
        p("Bounded evidence", "Kicker"),
        p(
            "One shared trained initialization; three local-data seeds; custom PIL blur, not CIFAR-10-C; 20 rounds. Repeated images and successive rounds are dependent. No-learning seeds duplicate the same control but retain the declared equal weighting. Only three trajectories cross the chosen 5 pp threshold. The same test set was used in earlier reports, so this is not a fresh untouched holdout. The original checkpoint was selected using all 5,000 validation images, before the later 3,500/1,000/500 partition. Thresholds are frozen before new test metric scoring; independent drift-seed and drift-type generalization remain untested.",
            "Note",
        ),
        p("Replay and verification", "Kicker"),
        Preformatted(
            "uv sync --extra dev --extra report\nuv run python scripts/verify_drift_metrics.py\nuv run python scripts/build_drift_metric_report.py\n# Recompute into a NEW directory:\nuv run python -m semantic_drift.drift_metric_cli \\\n  --output tmp/experiment2_replay",
            styles["Mono"],
        ),
        Spacer(1, 8),
        p(
            "Independent audit: all 1,260 metric/accuracy rows, both earlier payload accuracy records, 8,076 threshold-curve rows, validation choices, correlation, ROC, delay, CSV/JSON and source hashes verified. Numerical runtime is recorded in summary.json; it excludes historical feature extraction and training.",
            "Note",
        ),
        p(
            "Evidence: outputs/cifar10-resnet18-pretrained-baseline/drift_metric_comparison_v1/. Definitions and fixed selection rules: docs/experiment2_protocol.md. Source: supervisor's Nafas_Mohebi_work-1.pdf, pp. 3-6. Next scientific check: validate this candidate on new drift trajectories and realistic message windows before using it to trigger realignment.",
            "Note",
        ),
    ]
    PDF.parent.mkdir(parents=True, exist_ok=True)
    SimpleDocTemplate(
        str(PDF), pagesize=(595, 842), leftMargin=48, rightMargin=48, topMargin=43, bottomMargin=61
    ).build(story, onFirstPage=footer, onLaterPages=footer)
    provenance = {
        "report_sha256": sha(PDF),
        "summary_sha256": sha(DATA / "summary.json"),
        "audit_sha256": sha(DATA / "audit.json"),
        "builder_sha256": sha(Path(__file__)),
        "figures": {f.name: sha(f) for f in sorted(FIG.iterdir()) if f.suffix in (".png", ".svg")},
    }
    (FIG / "report_provenance.json").write_text(json.dumps(provenance, indent=2) + "\n")
    print(PDF)


if __name__ == "__main__":
    main()
