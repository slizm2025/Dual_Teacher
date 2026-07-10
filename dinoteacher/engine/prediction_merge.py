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
