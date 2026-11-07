import pytest
import torch

from semantic_drift.local_drift import update_prototypes
from semantic_drift.realignment import (
    combined_channel,
    cosine_decode,
    replace_prototypes,
    stream_seed,
)


def transmit(x, sigma=0.1, p=0.7):
    return combined_channel(x, noise_std=sigma, erasure_probability=p, noise_seed=42, mask_seed=43)


def test_combined_order_and_exact_mask():
    x = torch.ones(500, 128)
    y, keep = transmit(x)
    noise = torch.randn(x.shape, generator=torch.Generator().manual_seed(42))
    assert torch.equal(y, (x + 0.1 * noise) * keep)
    assert (y[~keep] == 0).all()
    assert 0.68 < float((~keep).float().mean()) < 0.72
    assert torch.equal(x, torch.ones_like(x))


def test_clean_channel_and_full_erasure():
    x = torch.arange(12, dtype=torch.float32).reshape(3, 4)
    assert torch.equal(transmit(x, 0, 0)[0], x)
    assert torch.count_nonzero(transmit(x, 10, 1)[0]) == 0


def test_channel_streams_are_reproducible_and_do_not_use_global_rng():
    before = torch.random.get_rng_state().clone()
    x = torch.ones(20, 8)
    assert torch.equal(transmit(x)[0], transmit(x)[0])
    cosine_decode(torch.zeros(20, 8), torch.eye(8), 123)
    assert torch.equal(torch.random.get_rng_state(), before)


@pytest.mark.parametrize("sigma,p", [(-1, 0.7), (float("nan"), 0.7), (0.1, -1), (0.1, 1.1)])
def test_invalid_channel(sigma, p):
    with pytest.raises(ValueError):
        transmit(torch.ones(4, 8), sigma, p)


def test_replacement_changes_only_receiver_and_skips_zero_rows():
    rx = torch.eye(3)
    payload = torch.tensor([[0.0, 2.0, 0.0], [0.0, 0.0, 0.0], [1.0, 0.0, 0.0]])
    original = payload.clone()
    result, rejected = replace_prototypes(rx, payload)
    assert rejected == 1
    assert torch.equal(result[1], rx[1])
    assert torch.equal(payload, original)
    assert torch.equal(rx, torch.eye(3))
    assert torch.equal(result.norm(dim=1), torch.ones(3))


def test_receiver_ema_continues_from_corrected_book():
    old = torch.eye(2)
    payload = torch.tensor([[0.0, 1.0], [1.0, 0.0]])
    aligned, _ = replace_prototypes(old, payload)
    after = update_prototypes(aligned, old, torch.arange(2), 0.2)
    wrong_reset = update_prototypes(old, old, torch.arange(2), 0.2)
    assert not torch.allclose(after, wrong_reset)
    assert torch.allclose(after[0], torch.tensor([0.2, 0.8]) / torch.tensor([0.2, 0.8]).norm())


def test_zero_task_message_random_fallback_not_class_zero():
    received = torch.zeros(1000, 10)
    pred = cosine_decode(received, torch.eye(10), 43)
    assert torch.equal(
        pred, torch.randint(10, (1000,), generator=torch.Generator().manual_seed(43))
    )
    assert pred.unique().numel() == 10


def test_clean_exchange_recovers_transmitter_index():
    book = torch.eye(5)
    aligned, _ = replace_prototypes(book.roll(1, dims=0), book)
    indices = torch.tensor([4, 1, 0, 3, 2, 2])
    assert torch.equal(cosine_decode(book[indices], aligned, 42), indices)


def test_rng_stream_ids_are_distinct():
    seeds = [
        stream_seed(s, r, split, stream)
        for s in (42, 43, 44)
        for r in range(21)
        for split in ("validation", "test", "alignment")
        for stream in ("noise", "mask", "fallback")
    ]
    assert len(set(seeds)) == len(seeds)


def test_invalid_receiver_and_payload():
    with pytest.raises(ValueError):
        cosine_decode(torch.ones(2, 3), torch.zeros(2, 3), 42)
    with pytest.raises(ValueError):
        replace_prototypes(torch.eye(3), torch.eye(2))
