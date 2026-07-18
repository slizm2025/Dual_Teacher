import os
import pickle
import time
from collections import deque


def _prediction_sort_key(prediction):
    image_id = prediction["image_id"]
    return (type(image_id).__name__, str(image_id), str(prediction.get("file_name", "")))


def validate_and_sort_predictions(predictions, expected_count):
    """Validate a complete pseudo-label corpus and sort it deterministically in place."""
    if len(predictions) != expected_count:
        raise ValueError(
            "expected {} predictions, got {}".format(expected_count, len(predictions))
        )

    seen_image_ids = set()
    duplicate_image_ids = []
    for index, prediction in enumerate(predictions):
        if "image_id" not in prediction:
            raise ValueError("prediction at index {} is missing image_id".format(index))
        image_id = prediction["image_id"]
        try:
            is_duplicate = image_id in seen_image_ids
        except TypeError as exc:
            raise ValueError(
                "prediction image_id must be hashable: {!r}".format(image_id)
            ) from exc
        if is_duplicate:
            duplicate_image_ids.append(image_id)
        else:
            seen_image_ids.add(image_id)

    if duplicate_image_ids:
        examples = duplicate_image_ids[:5]
        raise ValueError(
            "duplicate image_id values found ({} duplicates, examples: {!r})".format(
                len(duplicate_image_ids), examples
            )
        )

    predictions.sort(key=_prediction_sort_key)
    return predictions


def validate_rank_prediction_counts(actual_count, expected_count, comm):
    """Make every rank observe and report local prediction-count failures together."""
    rank_summary = (comm.get_rank(), expected_count, actual_count)
    rank_summaries = comm.all_gather(rank_summary)
    mismatches = [
        summary
        for summary in rank_summaries
        if summary[1] != summary[2]
    ]
    if mismatches:
        details = ", ".join(
            "rank {} expected {}, got {}".format(rank, expected, actual)
            for rank, expected, actual in mismatches
        )
        raise ValueError("prediction count mismatch across ranks: " + details)
    return rank_summaries


def drain_in_chunks(items, chunk_size):
    """Yield bounded chunks while releasing references held by the source list."""
    if chunk_size <= 0:
        raise ValueError("chunk_size must be positive")

    pending = deque(items)
    items.clear()
    while pending:
        chunk = []
        for _ in range(min(chunk_size, len(pending))):
            chunk.append(pending.popleft())
        yield chunk


def gather_predictions_in_chunks(local_predictions, comm, chunk_size):
    """Gather prediction objects with bounded per-collective serialization buffers."""
    local_count = len(local_predictions)
    counts_per_rank = comm.all_gather(local_count)
    max_count = max(counts_per_rank, default=0)
    num_chunks = (max_count + chunk_size - 1) // chunk_size
    local_chunks = iter(drain_in_chunks(local_predictions, chunk_size))
    merged_predictions = [] if comm.is_main_process() else None

    for _ in range(num_chunks):
        local_chunk = next(local_chunks, [])
        gathered_chunks = comm.gather(local_chunk, dst=0)
        if comm.is_main_process():
            for rank_chunk in gathered_chunks:
                merged_predictions.extend(rank_chunk)

    return merged_predictions if comm.is_main_process() else []


def wait_for_path(path, timeout_sec, poll_sec=5.0):
    """Poll until ``path`` exists or raise TimeoutError."""
    if timeout_sec <= 0:
        raise ValueError("timeout_sec must be positive")
    deadline = time.time() + timeout_sec
    while time.time() < deadline:
        if os.path.exists(path):
            return path
        time.sleep(poll_sec)
    raise TimeoutError(
        "timed out after {}s waiting for {}".format(int(timeout_sec), path)
    )


def shard_paths(shard_dir, rank):
    """Return (prediction pickle path, done-marker path) for a rank."""
    return (
        os.path.join(shard_dir, "rank{:02d}.pkl".format(rank)),
        os.path.join(shard_dir, "rank{:02d}.done".format(rank)),
    )


def write_prediction_shard(local_predictions, shard_dir, rank):
    """Persist one rank's predictions and an atomic-ish completion marker."""
    os.makedirs(shard_dir, exist_ok=True)
    shard_path, done_path = shard_paths(shard_dir, rank)
    tmp_shard = shard_path + ".tmp"
    tmp_done = done_path + ".tmp"

    with open(tmp_shard, "wb") as handle:
        pickle.dump(local_predictions, handle, protocol=pickle.HIGHEST_PROTOCOL)
    os.replace(tmp_shard, shard_path)

    with open(tmp_done, "w", encoding="ascii") as handle:
        handle.write(str(len(local_predictions)))
    os.replace(tmp_done, done_path)
    return shard_path, done_path


def merge_prediction_shards(shard_dir, world_size, expected_count, timeout_sec):
    """Wait for every rank shard, then load/merge/validate on the caller."""
    merged = []
    for rank in range(world_size):
        shard_path, done_path = shard_paths(shard_dir, rank)
        wait_for_path(done_path, timeout_sec=timeout_sec)
        with open(shard_path, "rb") as handle:
            rank_predictions = pickle.load(handle)
        with open(done_path, "r", encoding="ascii") as handle:
            marked_count = int(handle.read().strip())
        if marked_count != len(rank_predictions):
            raise ValueError(
                "rank {} done-marker count {} != loaded predictions {}".format(
                    rank, marked_count, len(rank_predictions)
                )
            )
        merged.extend(rank_predictions)

    validate_and_sort_predictions(merged, expected_count)
    merge_done = os.path.join(shard_dir, "merge.done")
    tmp_done = merge_done + ".tmp"
    with open(tmp_done, "w", encoding="ascii") as handle:
        handle.write(str(len(merged)))
    os.replace(tmp_done, merge_done)
    return merged


def gather_predictions_via_filesystem(
    local_predictions,
    expected_local_count,
    expected_total_count,
    output_dir,
    comm,
    timeout_sec,
    logger=None,
):
    """
    Merge multi-GPU pseudo-labels through the filesystem instead of Gloo/NCCL.

    Fast ranks finish ViT-H shards tens of minutes earlier than slow ranks. The
    default 30-minute object-collective timeout kills those waiters. Writing one
    shard per rank and polling on rank 0 sidesteps process-group skew entirely.
    """
    if len(local_predictions) != expected_local_count:
        raise ValueError(
            "rank {} expected {} local predictions, got {}".format(
                comm.get_rank(), expected_local_count, len(local_predictions)
            )
        )

    shard_dir = os.path.join(output_dir, "predictions", "_shards")
    rank = comm.get_rank()
    world_size = comm.get_world_size()
    shard_path, _ = write_prediction_shard(local_predictions, shard_dir, rank)
    local_predictions.clear()

    if logger is not None:
        logger.info(
            "Rank {} wrote {} predictions to {} (filesystem gather, timeout={}s)".format(
                rank, expected_local_count, shard_path, int(timeout_sec)
            )
        )

    merge_done = os.path.join(shard_dir, "merge.done")
    if not comm.is_main_process():
        wait_for_path(merge_done, timeout_sec=timeout_sec)
        return []

    merged = merge_prediction_shards(
        shard_dir,
        world_size=world_size,
        expected_count=expected_total_count,
        timeout_sec=timeout_sec,
    )
    if logger is not None:
        logger.info(
            "Merged and validated {} unique predictions from {} rank shards".format(
                len(merged), world_size
            )
        )
    return merged
