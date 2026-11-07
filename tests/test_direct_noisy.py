import inspect

import pytest
import torch
import torch.nn.functional as F

from semantic_drift.direct_noisy import direct_task, image_embedding
from semantic_drift.realignment import combined_channel, stream_seed

CFG = {"noise_enabled": True, "noise_std": 0.1, "erasure_enabled": True, "erasure_probability": 0.7}


def task(z, mode="raw", cfg=None):
    return direct_task(
        z,
        torch.eye(z.shape[1]),
        payload=mode,
        channel_config=cfg or CFG,
        seed=42,
        round_index=5,
        split="test",
    )


def test_payload_has_no_transmitter_book_classifier_or_labels():
    assert set(inspect.signature(direct_task).parameters) == {
        "embedding",
        "receiver_book",
        "payload",
        "channel_config",
        "seed",
        "round_index",
        "split",
    }
    assert set(inspect.signature(image_embedding).parameters) == {"features", "weight", "bias"}


def test_actual_projection_not_logits():
    x = torch.tensor([[1.0, 2.0], [-1.0, 3.0]])
    w = torch.tensor([[1.0, 0.0], [0.0, -1.0], [2.0, 2.0]])
    b = torch.zeros(3)
    assert torch.equal(image_embedding(x, w, b), torch.tensor([[1.0, 0.0, 6.0], [0.0, 0.0, 4.0]]))


def test_raw_message_is_image_embedding_not_a_class_representative():
    z = torch.tensor([[3.0, 4.0, 0.0], [1.0, 2.0, 3.0]])
    _, sent, _, _ = task(z)
    assert torch.equal(sent, z)
    assert not torch.equal(sent, torch.eye(3)[z.argmax(1)])


def test_unit_control_and_common_mask_and_noise():
    z = torch.arange(1, 41, dtype=torch.float32).reshape(10, 4)
    _, raw, raw_y, raw_mask = task(z, "raw")
    _, unit, unit_y, unit_mask = task(z, "unit")
    assert torch.allclose(unit.norm(dim=1), torch.ones(10))
    assert torch.equal(raw_mask, unit_mask)
    assert torch.allclose(raw_y - unit_y, (raw - unit) * raw_mask, atol=3e-6)
    expected, mask = combined_channel(
        z,
        noise_std=0.1,
        erasure_probability=0.7,
        noise_seed=stream_seed(42, 5, "test", "noise"),
        mask_seed=stream_seed(42, 5, "test", "mask"),
    )
    assert torch.equal(raw_y, expected) and torch.equal(raw_mask, mask)


def test_clean_raw_and_unit_decode_equally():
    z = torch.tensor([[3.0, 4.0, 0.0], [1.0, 2.0, 8.0]])
    cfg = {**CFG, "noise_enabled": False, "erasure_enabled": False}
    assert torch.equal(task(z, "raw", cfg)[0], task(z, "unit", cfg)[0])


def test_zero_fallback_and_no_input_mutation():
    z = torch.ones(1000, 10)
    before = torch.random.get_rng_state().clone()
    cfg = {**CFG, "erasure_probability": 1.0}
    pred, _, received, _ = task(z, "raw", cfg)
    assert (received == 0).all() and pred.unique().numel() == 10
    assert torch.equal(z, torch.ones_like(z))
    assert torch.equal(before, torch.random.get_rng_state())


@pytest.mark.parametrize("mode", ["prototype", "logits"])
def test_invalid_payload(mode):
    with pytest.raises(ValueError):
        task(torch.ones(4, 3), mode)


def test_projection_shape_guard():
    with pytest.raises(ValueError):
        image_embedding(torch.ones(4, 3), torch.ones(5, 2), torch.ones(5))


def test_channel_power_is_not_equal_for_raw_and_unit():
    z = torch.tensor([[3.0, 4.0]])
    _, raw, _, _ = task(z, "raw")
    _, unit, _, _ = task(z, "unit")
    assert raw.square().sum() == 25
    assert torch.allclose(unit, F.normalize(z, dim=1))
