import os

import pytest

from dinoteacher.engine.prediction_merge import (
    drain_in_chunks,
    gather_predictions_in_chunks,
    gather_predictions_via_filesystem,
    merge_prediction_shards,
    validate_rank_prediction_counts,
    validate_and_sort_predictions,
    write_prediction_shard,
)


def _prediction(image_id, file_name):
    return {
        "image_id": image_id,
        "file_name": file_name,
        "instances_dino": object(),
    }


class _FakeComm:
    def __init__(self, rank, all_gather_results, gather_results=None):
        self._rank = rank
        self._all_gather_results = iter(all_gather_results)
        self._gather_results = iter(gather_results or [])
        self.gather_calls = 0

    def get_rank(self):
        return self._rank

    def all_gather(self, _value):
        return next(self._all_gather_results)

    def gather(self, _value, dst=0):
        assert dst == 0
        self.gather_calls += 1
        return next(self._gather_results, None)

    def is_main_process(self):
        return self._rank == 0


def test_validate_and_sort_predictions_is_deterministic_for_mixed_id_types():
    predictions = [
        _prediction("2", "string-two.jpg"),
        _prediction(10, "ten.jpg"),
        _prediction(2, "two.jpg"),
    ]

    validated = validate_and_sort_predictions(predictions, expected_count=3)

    assert validated is predictions
    assert [item["file_name"] for item in validated] == [
        "ten.jpg",
        "two.jpg",
        "string-two.jpg",
    ]


def test_validate_and_sort_predictions_rejects_duplicate_image_ids():
    predictions = [
        _prediction(7, "first.jpg"),
        _prediction(7, "duplicate.jpg"),
    ]

    with pytest.raises(ValueError, match="duplicate image_id"):
        validate_and_sort_predictions(predictions, expected_count=2)


def test_validate_and_sort_predictions_rejects_missing_predictions():
    predictions = [_prediction(1, "one.jpg")]

    with pytest.raises(ValueError, match="expected 2 predictions, got 1"):
        validate_and_sort_predictions(predictions, expected_count=2)


def test_validate_and_sort_predictions_rejects_missing_image_id():
    predictions = [{"file_name": "missing-id.jpg", "instances_dino": object()}]

    with pytest.raises(ValueError, match="missing image_id"):
        validate_and_sort_predictions(predictions, expected_count=1)


def test_drain_in_chunks_releases_source_and_preserves_order():
    predictions = list(range(7))

    chunks = list(drain_in_chunks(predictions, chunk_size=3))

    assert predictions == []
    assert chunks == [[0, 1, 2], [3, 4, 5], [6]]


def test_drain_in_chunks_rejects_non_positive_chunk_size():
    with pytest.raises(ValueError, match="chunk_size must be positive"):
        list(drain_in_chunks([1], chunk_size=0))


def test_rank_count_mismatch_is_reported_identically_before_chunk_collectives():
    summaries = [(0, 3, 3), (1, 2, 1)]
    rank_zero = _FakeComm(0, [summaries])
    rank_one = _FakeComm(1, [summaries])

    for rank, actual, expected in [(rank_zero, 3, 3), (rank_one, 1, 2)]:
        with pytest.raises(
            ValueError, match="rank 1 expected 2, got 1"
        ):
            validate_rank_prediction_counts(actual, expected, rank)


def test_chunked_gather_uses_same_collective_count_for_uneven_ranks():
    root_predictions = [
        _prediction(1, "one.jpg"),
        _prediction(2, "two.jpg"),
        _prediction(3, "three.jpg"),
    ]
    other_prediction = _prediction(4, "four.jpg")
    root = _FakeComm(
        0,
        [[3, 1]],
        [
            [root_predictions[:2], [other_prediction]],
            [root_predictions[2:], []],
        ],
    )
    non_root = _FakeComm(1, [[3, 1]], [None, None])
    non_root_predictions = [other_prediction]

    merged = gather_predictions_in_chunks(root_predictions, root, chunk_size=2)
    non_root_result = gather_predictions_in_chunks(
        non_root_predictions, non_root, chunk_size=2
    )

    assert root_predictions == []
    assert non_root_predictions == []
    assert root.gather_calls == non_root.gather_calls == 2
    assert non_root_result == []
    assert [item["image_id"] for item in merged] == [1, 2, 4, 3]


class _FsComm:
    def __init__(self, rank, world_size=2):
        self._rank = rank
        self._world_size = world_size

    def get_rank(self):
        return self._rank

    def get_world_size(self):
        return self._world_size

    def is_main_process(self):
        return self._rank == 0


def test_filesystem_gather_merges_rank_shards(tmp_path):
    rank0 = [
        _prediction(1, "one.jpg"),
        _prediction(3, "three.jpg"),
    ]
    rank1 = [_prediction(2, "two.jpg")]
    output_dir = str(tmp_path)

    # Non-main ranks only write shards; main rank waits for all shards then merges.
    write_prediction_shard(list(rank1), os.path.join(output_dir, "predictions", "_shards"), 1)
    merged = gather_predictions_via_filesystem(
        list(rank0),
        expected_local_count=2,
        expected_total_count=3,
        output_dir=output_dir,
        comm=_FsComm(0),
        timeout_sec=5,
    )

    assert [item["image_id"] for item in merged] == [1, 2, 3]
    assert os.path.exists(
        os.path.join(output_dir, "predictions", "_shards", "merge.done")
    )


def test_merge_prediction_shards_rejects_count_mismatch(tmp_path):
    shard_dir = str(tmp_path)
    write_prediction_shard([_prediction(1, "one.jpg")], shard_dir, 0)
    write_prediction_shard([_prediction(2, "two.jpg")], shard_dir, 1)

    with pytest.raises(ValueError, match="expected 3 predictions, got 2"):
        merge_prediction_shards(
            shard_dir, world_size=2, expected_count=3, timeout_sec=5
        )
