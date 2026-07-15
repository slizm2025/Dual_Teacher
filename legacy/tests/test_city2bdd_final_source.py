from pathlib import Path


def test_final_configs_fix_train_and_test_resolutions():
    online = Path("configs/ets_city2bdd_final.yaml").read_text(encoding="utf-8")
    expert = Path("configs/vit_labeller_city2bdd_final.yaml").read_text(encoding="utf-8")

    assert "MIN_SIZE_TEST: 600" in online
    assert "MIN_SIZE_TEST: 592" in expert


def test_final_generation_filters_and_signs_pseudo_labels():
    script = Path("scripts/gen_city2bdd_labels_final.sh").read_text(encoding="utf-8")

    assert "filter_city2bdd_pseudo_labels.py" in script
    assert "--threshold 0.8" in script
    assert "write_city2bdd_sidecar.py" in script


def test_final_training_requires_both_sidecars():
    script = Path("scripts/train_city2bdd_final.sh").read_text(encoding="utf-8")

    assert script.count(".schema.json") == 2
    assert "run_ets_city2bdd_final.py" in script
