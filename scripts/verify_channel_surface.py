"""Independent book reconstruction and stratified prediction replay for surface sweep."""

import csv
import itertools
import json
import statistics
from pathlib import Path

import torch
from verify_noisy_realignment import decode, embed, impaired, rng, unit

from semantic_drift.codebook import _tensor_sha256
from semantic_drift.direct_embedding_cli import evaluation_sets, verify_sources
from semantic_drift.drift_data import file_hash, write_json

BASE = Path("outputs/cifar10-resnet18-pretrained-baseline")
OUT = BASE / "channel_surface_v1"


def read(name):
    return json.loads((OUT / name).read_text())


@torch.inference_mode()
def main():
    torch.set_num_threads(2)
    protocol, complete = read("protocol.json"), read("run_complete.json")
    for name, key in (
        ("protocol.json", "protocol_sha256"),
        ("metrics.csv", "metrics_sha256"),
        ("summary.json", "summary_sha256"),
        ("receiver_books.pt", "books_sha256"),
    ):
        assert file_hash(OUT / name) == complete[key]
    assert complete["protocol_sha256"] == read("pre_scoring_lock.json")["protocol_sha256"]
    for path, expected in (protocol["source_sha256"] | protocol["implementation_sha256"]).items():
        assert file_hash(path) == expected, path
    with (OUT / "metrics.csv").open() as f:
        rows = list(csv.DictReader(f))

    def key(row):
        return (
            int(row["seed"]),
            row["condition"],
            int(row["round"]),
            row["method"],
            float(row["noise_std"]),
            float(row["erasure"]),
        )

    keyed = {(*key(row), row["payload"]): row for row in rows}
    assert len(rows) == len(keyed) == 62370
    states = torch.load(OUT / "receiver_books.pt", weights_only=True)
    books_saved = {key(row): row["rx_book"] for row in states}
    assert len(states) == len(books_saved) == 20790
    event_map = {key(row): row for row in read("events.json")}
    assert len(event_map) == 2640
    source = verify_sources(
        BASE / "drift_no_realignment_blur_v1", "configs/drift/cifar10_blur.yaml"
    )
    x, y = evaluation_sets(source)["test"]
    assert len(y) == 10000 and torch.bincount(y).tolist() == [1000] * 10
    grid = list(itertools.product((0.1, 0.01), [i / 10 for i in range(11)]))
    methods = ("off", "periodic_clean", "periodic_impaired")
    tested, checked_books, p1_rows = 0, 0, 0
    for trial in source["trials"]:
        seed, condition, saved = trial["seed"], trial["condition"], trial["saved"]
        side = saved["active_side"]
        books = {(s, p, m): source["initial_book"].clone() for s, p in grid for m in methods}
        for snap in saved["snapshots"]:
            r = snap["round"]
            head = snap["head"] if side == "tx" else source["initial_head"].state_dict()
            tx_book = snap["codebook"] if side == "tx" else source["initial_book"]
            if r and side == "rx":
                idx = snap["local_window_positions"]
                level = source["config"]["blur_sigmas"].index(snap["metadata"]["blur_sigma"])
                cache = source["caches"][f"local_blur_{level}"]
                z = embed(snap["head"], cache["features"][idx])
                labels = cache["labels"][idx]
                sums = torch.zeros((10, 128), dtype=torch.float64)
                sums.index_add_(0, labels, z.double())
                local_mean = unit((sums / torch.bincount(labels)[:, None]).float())
                books = {k: unit(0.8 * b + 0.2 * local_mean) for k, b in books.items()}
            # All-erasure prediction is independently known without the image encoder.
            guesses = torch.randint(10, (10000,), generator=rng(seed, r, 1, 2))
            guessed_correct = int((guesses == y).sum())
            for sigma, p in grid:
                cfg = dict(
                    noise_std=sigma, erasure_probability=p, noise_enabled=True, erasure_enabled=True
                )
                for method in methods:
                    k = sigma, p, method
                    if method != "off" and r > 0 and r % 5 == 0:
                        payload, _ = impaired(
                            unit(tx_book), cfg, seed, r, 2, clean=method == "periodic_clean"
                        )
                        valid = payload.ne(0).any(1)
                        books[k][valid] = unit(payload[valid])
                        event = event_map[seed, condition, r, method, sigma, p]
                        assert int((~valid).sum()) == event["rejected_zero_prototypes"]
                    saved_key = seed, condition, r, method, sigma, p
                    assert torch.equal(books[k], books_saved[saved_key]), saved_key
                    checked_books += 1
                    for message in ("prototype", "raw", "unit"):
                        row = keyed[*saved_key, message]
                        assert row["rx_book_sha256"] == _tensor_sha256(books[k])
                        assert int(row["samples"]) == 10000
                        assert abs(float(row["accuracy"]) - int(row["correct"]) / 10000) < 1e-12
                        if p == 1:
                            assert int(row["zero_task_messages"]) == 10000
                            assert int(row["correct"]) == guessed_correct
                            assert row["predictions_sha256"] == _tensor_sha256(guesses)
                            p1_rows += 1
                # Stratified sample includes both noises, no/partial/full erasure,
                # alignment event, following round and final round for every trial.
                if r not in (0, 5, 6, 20) or p not in (0, 0.7, 1):
                    continue
                z = embed(head, x)
                tx_pred = decode(z, tx_book, seed, r, 1)
                messages = {"prototype": unit(tx_book)[tx_pred], "raw": z, "unit": unit(z)}
                for name, sent in messages.items():
                    received, _ = impaired(sent, cfg, seed, r, 1)
                    for method in methods:
                        pred = decode(received, books[sigma, p, method], seed, r, 1)
                        row = keyed[seed, condition, r, method, sigma, p, name]
                        assert int(row["correct"]) == int((pred == y).sum())
                        assert row["predictions_sha256"] == _tensor_sha256(pred)
                        tested += 1
        print(
            f"Verified {condition} seed={seed}: {checked_books} books, {tested} prediction rows",
            flush=True,
        )
    grouped = {}
    for row in rows:
        k = (
            row["condition"],
            int(row["round"]),
            row["method"],
            row["payload"],
            float(row["noise_std"]),
            float(row["erasure"]),
        )
        grouped.setdefault(k, []).append(100 * int(row["correct"]) / 10000)
    for row in read("summary.json"):
        k = tuple(
            row[f] for f in ("condition", "round", "method", "payload", "noise_std", "erasure")
        )
        values = grouped[k]
        assert len(values) == 3
        assert abs(row["mean_accuracy_percent"] - statistics.mean(values)) < 1e-11
        assert abs(row["sample_sd_pp"] - statistics.stdev(values)) < 1e-11
    write_json(
        OUT / "audit.json",
        dict(
            passed=True,
            all_book_states_reconstructed=checked_books,
            stratified_prediction_rows_replayed=tested,
            all_erasure_rows_checked=p1_rows,
            total_metric_rows=len(rows),
            summary_cells_checked=len(grouped),
            previous_anchor_rows_exact=complete["previous_anchor_rows_exact"],
            scope="All book states and means; stratified prediction replay, not all rows.",
            verifier_sha256=file_hash(Path(__file__)),
            independent_math_sha256=file_hash(
                Path(__file__).with_name("verify_noisy_realignment.py")
            ),
            metrics_sha256=complete["metrics_sha256"],
            summary_sha256=complete["summary_sha256"],
        ),
    )
    print("AUDIT PASSED", flush=True)


if __name__ == "__main__":
    main()
