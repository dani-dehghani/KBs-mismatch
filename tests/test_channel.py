import pytest
import torch

from semantic_drift.channel import ChannelSpec, apply_channel, decode_messages, evaluate_channel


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


def test_fully_erased_messages_choose_uniform_reproducible_classes() -> None:
    messages = torch.zeros(20000, 10)
    first = decode_messages(messages, torch.eye(10), seed=42)
    assert torch.equal(first, decode_messages(messages, torch.eye(10), seed=42))
    assert not torch.equal(first, decode_messages(messages, torch.eye(10), seed=44))
    counts = torch.bincount(first, minlength=10)
    assert ((counts > 1800) & (counts < 2200)).all()


def test_mixed_zero_and_nonzero_messages_keep_cosine_decisions() -> None:
    messages = torch.tensor([[0.0, 0.0], [0.0, 7.0], [9.0, 0.0]])
    predictions = decode_messages(messages, torch.eye(2), seed=42)
    assert predictions[1:].tolist() == [1, 0]


def test_total_erasure_is_scored_as_random_guess_not_dropped() -> None:
    targets = torch.arange(10000) % 10
    result = evaluate_channel(
        torch.eye(10)[targets],
        targets,
        targets,
        torch.eye(10),
        ChannelSpec("erasure", erasure_probability=1.0, seed=42),
    )
    assert result.samples == 10000
    assert result.all_zero_messages == 10000
    assert result.all_zero_message_fraction == 1.0
    assert 0.08 < result.receiver_accuracy < 0.12
    assert result.receiver_accuracy == result.receiver_correct / result.samples


def test_zero_impairments_recover_clean_predictions() -> None:
    targets = torch.arange(10)
    for spec in [
        ChannelSpec("erasure", erasure_probability=0),
        ChannelSpec("gaussian", noise_std=0),
    ]:
        result = evaluate_channel(torch.eye(10), targets, targets, torch.eye(10), spec)
        assert result.receiver_accuracy == 1.0
        assert result.all_zero_messages == 0


def test_sweep_converts_noise_power_to_standard_deviation() -> None:
    from semantic_drift.channel_cli import build_parser, channel_specs

    args = build_parser().parse_args(
        [
            "--config",
            "unused.yaml",
            "--checkpoint",
            "unused.pt",
            "--codebook-dir",
            ".",
            "--sweep",
            "--noise-powers",
            "0.01",
            "--erasure-rates",
            "0",
            "1",
        ]
    )
    specs = channel_specs(args, 42)
    assert specs[-1].noise_std == pytest.approx(0.1)
    with pytest.raises(ValueError, match="Noise powers"):
        args.noise_powers = [-1.0]
        channel_specs(args, 42)
