from dinoteacher.engine.city2bdd_provenance import validate_sidecar, write_sidecar


def _make_artifact(tmp_path):
    artifact = tmp_path / "labels.pkl"
    artifact.write_bytes(b"artifact-bytes")
    ckpt = tmp_path / "model_final.pth"
    ckpt.write_bytes(b"ckpt-bytes")
    return artifact, ckpt


def test_sidecar_records_iteration_threshold_role_without_enforcing(tmp_path):
    artifact, ckpt = _make_artifact(tmp_path)
    write_sidecar(
        artifact,
        ckpt,
        "expert_pseudo_labels",
        checkpoint_iteration=45000,
        num_classes=8,
        class_names=["c"] * 8,
        confidence_threshold=0.7,
        model_role="student",
    )
    payload, errors = validate_sidecar(artifact, num_classes=8, required=True)

    assert errors == []
    # Non-default iteration/threshold/role are recorded, never rejected.
    assert payload["checkpoint_iteration"] == 45000
    assert payload["confidence_threshold"] == 0.7
    assert payload["model_role"] == "student"
    assert payload["num_classes"] == 8


def test_sidecar_sha_mismatch_is_structural_error(tmp_path):
    artifact, ckpt = _make_artifact(tmp_path)
    write_sidecar(artifact, ckpt, "expert_prototypes", 20000, num_classes=7)
    artifact.write_bytes(b"tampered")  # change the artifact after signing

    _, errors = validate_sidecar(artifact, required=False)
    assert any("artifact_sha256" in e for e in errors)


def test_missing_sidecar_required_vs_optional(tmp_path):
    artifact, _ = _make_artifact(tmp_path)  # no sidecar written

    payload, errors = validate_sidecar(artifact, required=True)
    assert payload is None and errors  # strict: an error

    payload, errors = validate_sidecar(artifact, required=False)
    assert payload is None and errors == []  # relaxed: allowed, no error


def test_sidecar_num_classes_consistency(tmp_path):
    artifact, ckpt = _make_artifact(tmp_path)
    write_sidecar(artifact, ckpt, "expert_pseudo_labels", 40000, num_classes=8)

    _, errors = validate_sidecar(artifact, num_classes=7, required=True)
    assert any("num_classes" in e for e in errors)
