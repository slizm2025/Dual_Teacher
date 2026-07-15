import json
from pathlib import Path

from dinoteacher.engine.city2bdd_provenance import (
    sha256_file,
    sidecar_path,
    validate_sidecar,
    write_sidecar,
)


def write_release_sidecar(
    artifact_path,
    checkpoint_path,
    artifact_role,
    checkpoint_iteration,
    confidence_threshold=0.8,
):
    payload = write_sidecar(
        artifact_path,
        checkpoint_path,
        artifact_role,
        checkpoint_iteration,
    )
    payload["confidence_threshold"] = float(confidence_threshold)
    with open(sidecar_path(artifact_path), "w", encoding="utf-8") as stream:
        json.dump(payload, stream, indent=2, sort_keys=True)
    return payload


def validate_release_sidecar(
    artifact_path,
    artifact_role,
    checkpoint_iteration,
    confidence_threshold=0.8,
):
    payload = validate_sidecar(artifact_path, artifact_role, checkpoint_iteration)
    if payload.get("confidence_threshold") != float(confidence_threshold):
        raise ValueError(
            "artifact confidence_threshold={!r}, expected {!r}".format(
                payload.get("confidence_threshold"), float(confidence_threshold)
            )
        )
    checkpoint_path = Path(payload.get("checkpoint_path", ""))
    if not checkpoint_path.is_file():
        raise FileNotFoundError(
            "checkpoint recorded by artifact sidecar is missing: {}".format(checkpoint_path)
        )
    if payload.get("checkpoint_sha256") != sha256_file(checkpoint_path):
        raise ValueError("checkpoint_sha256 does not match the recorded checkpoint")
    return payload
