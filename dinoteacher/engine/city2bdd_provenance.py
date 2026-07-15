import hashlib
import json
from pathlib import Path

from dinoteacher.data.city2bdd_schema import CITY2BDD_SCHEMA_VERSION


def sha256_file(path, chunk_size=16 * 1024 * 1024):
    digest = hashlib.sha256()
    with open(path, "rb") as stream:
        while True:
            chunk = stream.read(chunk_size)
            if not chunk:
                break
            digest.update(chunk)
    return digest.hexdigest()


def sidecar_path(artifact_path):
    return Path(str(artifact_path) + ".schema.json")


def write_sidecar(
    artifact_path,
    checkpoint_path,
    artifact_role,
    checkpoint_iteration,
    num_classes,
    class_names=None,
    confidence_threshold=0.8,
    model_role="ema_teacher",
):
    """Record the artifact's actual provenance. checkpoint_iteration,
    confidence_threshold, model_role and class_names are recorded as the user
    specified them (not compared to fixed paper defaults)."""
    artifact_path = Path(artifact_path)
    checkpoint_path = Path(checkpoint_path)
    payload = {
        "schema_version": CITY2BDD_SCHEMA_VERSION,
        "num_classes": int(num_classes),
        "class_names": list(class_names) if class_names is not None else [],
        "artifact_role": artifact_role,
        "artifact_sha256": sha256_file(artifact_path),
        "checkpoint_iteration": int(checkpoint_iteration),
        "checkpoint_path": str(checkpoint_path.resolve()),
        "checkpoint_sha256": sha256_file(checkpoint_path),
        "confidence_threshold": float(confidence_threshold),
        # Recorded, not enforced: the paper does not say whether the artifact is
        # taken from the student or the EMA branch.
        "model_role": model_role,
        # Recorded gap: the paper gives no training objective for the expert's
        # prototype projection MLP; no auxiliary loss is invented.
        "prototype_projection_training": "paper_unspecified",
    }
    with open(sidecar_path(artifact_path), "w", encoding="utf-8") as stream:
        json.dump(payload, stream, indent=2, sort_keys=True)
    return payload


def validate_sidecar(artifact_path, num_classes=None, required=True):
    """Structural-only validation of an artifact sidecar; returns
    ``(payload_or_None, errors)``.

    - Missing sidecar: an error only when ``required`` (STRICT_PROVENANCE=True);
      otherwise returns ``(None, [])`` so the caller can proceed with a warning.
    - When present, ALWAYS verifies integrity/consistency (structural): artifact
      and checkpoint SHA-256, schema version, and class count vs ``num_classes``.
    - checkpoint_iteration, confidence_threshold and model_role are recorded in
      the returned payload but NOT compared to any fixed value.
    """
    path = sidecar_path(artifact_path)
    if not path.is_file():
        if required:
            return None, ["artifact schema sidecar is missing: {}".format(path)]
        return None, []
    with open(path, "r", encoding="utf-8") as stream:
        payload = json.load(stream)

    errors = []
    if payload.get("schema_version") != CITY2BDD_SCHEMA_VERSION:
        errors.append(
            "schema_version={!r} (incompatible with {!r})".format(
                payload.get("schema_version"), CITY2BDD_SCHEMA_VERSION
            )
        )
    if payload.get("artifact_sha256") != sha256_file(artifact_path):
        errors.append("artifact_sha256 does not match the current file")
    checkpoint_path = Path(payload.get("checkpoint_path", ""))
    if not checkpoint_path.is_file():
        errors.append("checkpoint recorded by the sidecar is missing: {}".format(checkpoint_path))
    elif payload.get("checkpoint_sha256") != sha256_file(checkpoint_path):
        errors.append("checkpoint_sha256 does not match the recorded checkpoint")
    if num_classes is not None and payload.get("num_classes") not in (None, int(num_classes)):
        errors.append(
            "num_classes={!r} (model expects {!r})".format(
                payload.get("num_classes"), int(num_classes)
            )
        )
    return payload, errors
