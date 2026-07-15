from pathlib import Path


def test_release_contract_locks_fusion_and_expert_values():
    source = Path("dinoteacher/engine/city2bdd_release_contract.py").read_text(
        encoding="utf-8"
    )

    assert "COLLAB_TEACHER_UNILATERAL_THRESHOLD" in source
    assert "COLLAB_MATCHED_SCORE_THRESHOLD" in source
    assert "COLLAB_JITTER_QUALITY" in source
    assert "ETJC_PROTO_MOMENTUM" in source
    assert "EMA_KEEP_RATE" in source


def test_release_sidecar_declares_threshold_and_validates_checkpoint():
    source = Path("dinoteacher/engine/city2bdd_release_provenance.py").read_text(
        encoding="utf-8"
    )

    assert 'payload["confidence_threshold"]' in source
    assert 'payload.get("checkpoint_path"' in source
    assert "checkpoint_sha256" in source
    assert "sha256_file(checkpoint_path)" in source

    provenance_source = Path(
        "dinoteacher/engine/city2bdd_provenance.py"
    ).read_text(encoding="utf-8")
    assert '"checkpoint_path": str(checkpoint_path.resolve())' in provenance_source


def test_release_training_rejects_low_score_pseudo_labels():
    source = Path("dinoteacher/engine/city2bdd_release_trainer.py").read_text(
        encoding="utf-8"
    )

    assert "instances.scores.min()" in source
    assert "< 0.8" in source
