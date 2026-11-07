import inspect

import pytest
import torch
import torch.nn.functional as F

from semantic_drift.direct_embedding import decode_direct_embeddings, paired_prediction_metrics
from semantic_drift.direct_embedding_cli import final_statistics, require
from semantic_drift.local_drift import CachedHead, state_hash, update_local


def test_direct_decoder_has_no_labels_transmitter_book_or_classifier_arguments():
    parameters = set(inspect.signature(decode_direct_embeddings).parameters)
    assert parameters == {"embeddings", "receiver_codebook", "fallback_seed"}


def test_direct_decoder_is_cosine_at_receiver_and_preserves_raw_messages():
    raw = torch.tensor([[3.0, 1.0], [0.1, 5.0], [2.0, 2.0]])
    book = torch.tensor([[8.0, 0.0], [0.0, 0.2]])
    before_raw, before_book = raw.clone(), book.clone()
    predictions = decode_direct_embeddings(raw, book)
    assert predictions.tolist() == [0, 1, 0]
    expected = (F.normalize(raw, dim=1) @ F.normalize(book, dim=1).T).argmax(1)
    assert torch.equal(predictions, expected)
    assert torch.equal(raw, before_raw) and torch.equal(book, before_book)
    assert torch.equal(predictions, decode_direct_embeddings(raw * 7, book))


def test_direct_path_ignores_tx_book_and_can_differ_from_prototype_quantization():
    raw = torch.tensor([[1.0, 0.8]])
    rx_book = F.normalize(torch.tensor([[1.0, 0.0], [1.0, 1.0]]), dim=1)
    tx_books = [torch.eye(2), rx_book]
    direct = decode_direct_embeddings(raw, rx_book)
    historical = []
    for tx_book in tx_books:
        selected = (F.normalize(raw, dim=1) @ tx_book.T).argmax(1)
        historical.append((tx_book[selected] @ rx_book.T).argmax(1).item())
        assert torch.equal(direct, decode_direct_embeddings(raw, rx_book))
    assert direct.item() == 1
    assert historical == [0, 1]


def test_zero_embeddings_use_reproducible_uniform_fallback_without_global_rng_changes():
    raw, book = torch.zeros(1000, 10), torch.eye(10)
    state = torch.random.get_rng_state().clone()
    prediction = decode_direct_embeddings(raw, book, fallback_seed=43)
    assert torch.equal(prediction, decode_direct_embeddings(raw, book, fallback_seed=43))
    assert len(prediction.unique()) == 10
    assert not torch.equal(prediction, decode_direct_embeddings(raw, book, fallback_seed=44))
    assert torch.equal(state, torch.random.get_rng_state())


@pytest.mark.parametrize(
    "raw,book",
    [
        (torch.ones(2, 3), torch.ones(2, 4)),
        (torch.tensor([[float("nan"), 1.0]]), torch.eye(2)),
        (torch.ones(2, 2), torch.zeros(2, 2)),
        (torch.ones(2, 2, dtype=torch.long), torch.eye(2)),
        (torch.ones(2), torch.eye(2)),
    ],
)
def test_invalid_message_or_receiver_book_is_rejected(raw, book):
    with pytest.raises(ValueError):
        decode_direct_embeddings(raw, book)


def test_paired_metrics_use_same_images_and_count_gains_losses_not_just_net_difference():
    labels = torch.tensor([0, 1, 0, 1])
    direct = torch.tensor([0, 1, 1, 1])
    old = torch.tensor([1, 1, 0, 0])
    result = paired_prediction_metrics(direct, old, labels, 2)
    assert result["direct_receiver_correct"] == 3
    assert result["prototype_receiver_correct"] == 2
    assert result["paired_gain_correct"] == 2
    assert result["paired_loss_correct"] == 1
    assert result["paired_net_gain_accuracy"] == 0.25
    assert result["prediction_agreement_with_prototype"] == 0.25
    assert result["direct_correct_by_class"] == [1, 2]
    assert result["direct_confusion_matrix"] == [[1, 1], [0, 2]]
    assert result["class_counts"] == [2, 2]
    # Changing scoring labels affects accuracy, not the predictions already made.
    before = direct.clone()
    changed = paired_prediction_metrics(direct, old, 1 - labels, 2)
    assert changed["direct_receiver_correct"] == 1
    assert torch.equal(direct, before)


def test_invalid_score_inputs_are_rejected():
    with pytest.raises(ValueError, match="nonempty"):
        paired_prediction_metrics(torch.empty(0), torch.empty(0), torch.empty(0), 2)
    with pytest.raises(ValueError, match="same ordered"):
        paired_prediction_metrics(torch.tensor([0]), torch.tensor([0]), torch.tensor([0, 1]), 2)
    with pytest.raises(ValueError, match="valid integer"):
        paired_prediction_metrics(torch.tensor([2]), torch.tensor([0]), torch.tensor([0]), 2)


def test_source_head_learning_is_independent_of_prototype_book_values():
    # This is why matched saved head states can be replayed without retraining.
    torch.manual_seed(91)
    head = CachedHead(6, 4, 3)
    initial = {k: v.clone() for k, v in head.state_dict().items()}
    features, labels = torch.rand(18, 6), torch.arange(3).repeat(6)
    books = [F.normalize(torch.rand(3, 4), dim=1) for _ in range(2)]
    cfg = {
        "local_epochs": 1,
        "batch_size": 6,
        "label_smoothing": 0.1,
        "prototype_update_weight": 0.2,
    }
    hashes, updated_books = [], []
    for book in books:
        head.load_state_dict(initial)
        optimizer = torch.optim.AdamW(head.parameters(), lr=0.001)
        updated, _ = update_local(head, book, optimizer, features, labels, cfg, 42, 1)
        hashes.append(state_hash(head))
        updated_books.append(updated)
    assert hashes[0] == hashes[1]
    assert not torch.equal(updated_books[0], updated_books[1])


def test_final_statistics_are_mean_and_sample_sd_across_seeds():
    names = [
        "direct_receiver_accuracy",
        "prototype_receiver_accuracy",
        "paired_net_gain_accuracy",
        "paired_gain_correct",
        "paired_loss_correct",
        "prediction_agreement_with_prototype",
        "historical_source_transmitter_accuracy",
        "receiver_self_accuracy",
        "probe_linear_cka_similarity",
        "raw_message_norm_mean",
    ]
    rows = [
        {
            "split": split,
            "condition": "no_update",
            "round": 20,
            "seed": seed,
            **dict.fromkeys(names, value),
        }
        for split in ("validation", "probe", "test")
        for seed, value in [(42, 0.5), (43, 0.6), (44, 0.7)]
    ]
    summary = final_statistics(rows, {"rounds": 20, "conditions": ["no_update"]})
    values = summary["test"]["no_update"]["direct_receiver_accuracy"]
    assert values["mean"] == pytest.approx(0.6)
    assert values["sample_sd"] == pytest.approx(0.1)
    assert values["by_seed"] == {"42": 0.5, "43": 0.6, "44": 0.7}


def test_provenance_checks_raise_even_when_python_assertions_are_disabled():
    with pytest.raises(ValueError, match="checksum"):
        require(False, "checksum mismatch")
