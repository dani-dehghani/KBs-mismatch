"""Mathematical and operating-point checks independent of the recorded data."""

import numpy as np
import pytest
import torch

from semantic_drift.drift_metrics import (
    auroc,
    confusion,
    correlation,
    delay,
    diagnostics,
    histogram,
    observable_metrics,
    select_threshold,
)


def test_rotation_invariant_diagnostics_but_not_coordinate_distance():
    gen = torch.Generator().manual_seed(16)
    x = torch.randn(50, 10, generator=gen)
    rotation, _ = torch.linalg.qr(torch.randn(10, 10, generator=gen))
    book = torch.eye(10)
    result = diagnostics(x, x @ rotation, book, book @ rotation)
    assert result["procrustes"] < 1e-6
    assert result["cka_distance"] < 1e-12
    assert result["prototype_cosine"] > 0.2
    assert result["probe_disagreement"] == 0
    assert result["probe_kl"] == 0


def test_prototype_geometry_does_not_imply_task_error():
    book = torch.eye(10)
    changed = torch.nn.functional.normalize(book + 0.1, dim=1)
    scores = book @ changed.T
    assert torch.equal(scores.argmax(1), torch.arange(10))
    result = diagnostics(book, book, book, changed)
    assert result["prototype_cosine"] > 0
    assert result["probe_disagreement"] == 0


def test_confident_wrong_prototype_is_invisible_to_confidence():
    scores = torch.eye(10)
    reference = histogram(torch.arange(10))
    a = observable_metrics(scores, reference)
    b = observable_metrics(scores.roll(1, dims=0), reference)
    assert a == b
    assert int((scores.argmax(1) == torch.arange(10)).sum()) == 10
    assert int((scores.roll(1, dims=0).argmax(1) == torch.arange(10)).sum()) == 0


def test_ties_and_constant_correlations():
    assert auroc([0, 0], [False, True]) == 0.5
    assert auroc([0, 1, 2, 3], [False, False, True, True]) == 1
    assert auroc([3, 2, 1, 0], [False, False, True, True]) == 0
    assert correlation([1, 1], [0, 1]) is None
    assert correlation([1, 2, 2, 4], [4, 2, 2, 1], ranked=True) == -1


def test_selection_is_conservative_with_ties():
    rows = [
        {"condition": "a", "seed": 42, "round": i + 1, "x": s, "degraded": y}
        for i, (s, y) in enumerate([(0, False), (1, False), (1, True), (2, True)])
    ]
    selected = select_threshold(rows, "x", 0.05)
    assert selected["threshold"] == 1
    assert selected["true_positive_rate"] == 0.5
    assert selected["false_alarm_rate"] == 0
    # Equality does not alarm; a missed episode is not a zero-delay detection.
    assert confusion([1], [True], 1)["fn"] == 1
    missed = delay(rows, "x", 2)
    assert missed["mean_detected_delay"] is None
    assert missed["detected_episodes"] == 0
    assert selected["delay"]["mean_detected_delay"] == 1


def test_one_class_calibration_is_rejected():
    with pytest.raises(ValueError):
        select_threshold([{"x": 0, "degraded": False}], "x", 0.05)


def test_auc_matches_pairwise_definition():
    rng = np.random.default_rng(5)
    scores = rng.integers(0, 5, 100)
    labels = rng.random(100) > 0.6
    pair = scores[labels, None] - scores[~labels][None, :]
    expected = (pair > 0).mean() + 0.5 * (pair == 0).mean()
    assert auroc(scores, labels) == pytest.approx(expected)


@pytest.mark.parametrize(
    "field", ["channel_noise_std", "channel_erasure_probability", "realignment"]
)
def test_clean_phase_rejects_unsupported_channel_changes(field):
    import json
    from pathlib import Path

    from semantic_drift.drift_metric_cli import validate_config

    cfg = json.loads(
        (Path(__file__).resolve().parents[1] / "configs/detection/experiment2_v1.json").read_text()
    )
    validate_config(cfg)
    cfg[field] = 0.1
    with pytest.raises(ValueError, match="requires noise"):
        validate_config(cfg)
