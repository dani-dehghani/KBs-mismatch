import pytest
import torch

from semantic_drift.channel import ChannelSpec, apply_channel, evaluate_channel


def test_clean_channel_preserves_messages_and_predictions() -> None:
    messages = torch.eye(3)
    indices = torch.arange(3)
    received, erased_fraction, all_zero_fraction = apply_channel(
        messages, ChannelSpec(mode="clean")
    )
    evaluation = evaluate_channel(
        messages,
        indices,
        indices,
        torch.eye(3),
        ChannelSpec(mode="clean"),
    )

    assert torch.equal(received, messages)
    assert erased_fraction == 0.0
    assert all_zero_fraction == 0.0
    assert evaluation.receiver_accuracy == 1.0
    assert evaluation.transmitter_receiver_agreement == 1.0


def test_erasure_is_per_dimension_and_deterministic() -> None:
    messages = torch.ones((1000, 128))
    spec = ChannelSpec(mode="erasure", erasure_probability=0.7, seed=7)
    first, erased_fraction, _ = apply_channel(messages, spec)
    second, second_fraction, _ = apply_channel(messages, spec)

    assert torch.equal(first, second)
    assert erased_fraction == second_fraction
    assert erased_fraction == pytest.approx(0.7, abs=0.005)
    assert set(first.unique().tolist()) <= {0.0, 1.0}


def test_gaussian_noise_can_be_turned_off_with_clean_mode() -> None:
    messages = torch.ones((8, 4))
    noisy, _, _ = apply_channel(messages, ChannelSpec(mode="gaussian", noise_std=0.2))
    clean, _, _ = apply_channel(messages, ChannelSpec(mode="clean", noise_std=0.2))

    assert not torch.equal(noisy, messages)
    assert torch.equal(clean, messages)


@pytest.mark.parametrize(
    ("kwargs", "message"),
    [
        ({"mode": "unknown"}, "Unsupported"),
        ({"mode": "gaussian", "noise_std": -0.1}, "non-negative"),
        ({"mode": "erasure", "erasure_probability": 1.1}, r"\[0, 1\]"),
    ],
)
def test_invalid_channel_configuration_is_rejected(kwargs: dict, message: str) -> None:
    with pytest.raises(ValueError, match=message):
        ChannelSpec(**kwargs)
