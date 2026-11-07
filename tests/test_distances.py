import pytest
import torch
import torch.nn.functional as F

from semantic_drift.channel import decode_messages
from semantic_drift.distances import METRICS, nearest_prototype, prototype_distances


def test_formula_values_for_unit_vectors():
    x = torch.tensor([[1.0, 0.0, 0.0]], dtype=torch.float64)
    c = torch.tensor([[0.0, 1.0, 0.0]], dtype=torch.float64)
    expected = {
        "cosine": 1.0,
        "euclidean": 2.0**0.5,
        "manhattan": 2.0,
        "chebyshev": 1.0,
        "correlation": 1.5,
    }
    for metric, value in expected.items():
        assert prototype_distances(x, c, metric).item() == pytest.approx(value)


def test_cosine_and_euclidean_equivalence_on_unit_sphere():
    g = torch.Generator().manual_seed(8)
    x = torch.randn(1000, 128, generator=g, dtype=torch.float64)
    c = torch.randn(10, 128, generator=g, dtype=torch.float64)
    cos = prototype_distances(x, c, "cosine")
    l2 = prototype_distances(x, c, "euclidean")
    torch.testing.assert_close(l2.square(), 2 * cos)
    assert torch.equal(cos.argmin(1), l2.argmin(1))


@pytest.mark.parametrize("metric", METRICS)
def test_positive_rescaling_does_not_change_any_rule(metric):
    g = torch.Generator().manual_seed(12)
    x = torch.randn(12, 6, generator=g)
    c = torch.randn(4, 6, generator=g)
    assert torch.equal(nearest_prototype(x, c, metric), nearest_prototype(3 * x, 8 * c, metric))


def test_zero_message_fallback_is_shared_across_metrics_and_matches_legacy():
    g = torch.Generator().manual_seed(9)
    x = torch.cat([torch.zeros(100, 8), torch.randn(100, 8, generator=g)])
    c = torch.randn(10, 8, generator=g)
    baseline = decode_messages(x, c, seed=42)
    assert torch.equal(nearest_prototype(x, c, "cosine"), baseline)
    for metric in METRICS:
        assert torch.equal(nearest_prototype(x, c, metric)[:100], baseline[:100])


def test_correlation_constant_queries_use_fallback_and_constant_prototypes_fail():
    c = torch.eye(3)
    constant = nearest_prototype(torch.ones(100, 3), c, "correlation")
    zero = nearest_prototype(torch.zeros(100, 3), c, "cosine")
    assert torch.equal(constant, zero)
    with pytest.raises(ValueError, match="nonconstant"):
        nearest_prototype(torch.eye(3), torch.ones(2, 3), "correlation")


def test_l1_and_linf_follow_direct_normalized_component_differences():
    x, c = torch.tensor([[3.0, 4.0, 1.0]]), torch.tensor([[1.0, 2.0, 3.0], [5.0, 1.0, 2.0]])
    delta = (F.normalize(x, dim=1)[:, None] - F.normalize(c, dim=1)[None]).abs()
    torch.testing.assert_close(prototype_distances(x, c, "manhattan"), delta.sum(-1))
    torch.testing.assert_close(prototype_distances(x, c, "chebyshev"), delta.amax(-1))


def test_selection_uses_only_validation_and_declared_reference_conditions():
    from semantic_drift.distance_benchmark import select_on_validation

    rows = [
        {
            "split": "validation",
            "experiment": "receiver_only",
            "condition": condition,
            "metric": metric,
            "samples": 100,
            "receiver_correct": 80 + (metric == "manhattan"),
        }
        for condition in ["clean", "gaussian:0.01", "erasure:0.7"]
        for metric in METRICS
    ]
    result = select_on_validation(rows)
    assert result["receiver_only"]["selected_metric"] == "manhattan"
    with pytest.raises(ValueError, match="validation"):
        select_on_validation([{**r, "split": "test"} for r in rows])


@pytest.mark.parametrize("metric", METRICS)
def test_channel_evaluator_honors_selected_receiver_metric(metric):
    from semantic_drift.channel import ChannelSpec, evaluate_channel

    g = torch.Generator().manual_seed(15)
    messages = torch.randn(100, 8, generator=g)
    codebook = torch.randn(10, 8, generator=g)
    expected = nearest_prototype(messages, codebook, metric)
    cosine = nearest_prototype(messages, codebook, "cosine")
    if metric not in ("cosine", "euclidean"):
        assert not torch.equal(expected, cosine)
    result = evaluate_channel(
        messages, expected, expected, codebook, ChannelSpec("clean"), metric=metric
    )
    assert result.receiver_correct == 100
    assert result.receiver_accuracy == 1.0
