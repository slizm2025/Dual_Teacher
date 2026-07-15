"""Behavior tests for the ETSCityToBDDTrainer lifecycle.

These drive the real run_step_full_semisup across the 19999/20000/24999/25000
boundaries with stubbed collaborators and assert:
  - the student -> teacher hard copy happens exactly once, at 20k;
  - teacher EMA runs exactly once per step, only after the optimizer step,
    and never during burn-in (double-EMA regression guard);
  - ETJC losses appear at 25k while the ETCT pseudo losses keep flowing;
  - Eq.(14) weights: pseudo regression terms are NOT zeroed, lambda_ES=0.1.
"""

from types import SimpleNamespace

import torch

from dinoteacher.engine.city2bdd_trainer import ETSCityToBDDTrainer
from dinoteacher.engine.trainer import DINOTeacherTrainer


def _cfg():
    semisup = SimpleNamespace(
        BURN_UP_STEP=20000,
        ETJC_START_ITER=25000,
        TEACHER_UPDATE_ITER=1,
        EMA_KEEP_RATE=0.9996,
        UNSUP_LOSS_WEIGHT=1.0,
        DIS_LOSS_WEIGHT=0.0,
        ETJC_LOSS_WEIGHT_ES=0.1,
        ETJC_LOSS_WEIGHT_TS=1.0,
        ETJC_LOSS_WEIGHT_CD=1.0,
    )
    return SimpleNamespace(SEMISUPNET=semisup)


class _FakeModel:
    training = True

    def __call__(self, data, branch):
        losses = {
            "loss_cls": torch.tensor(1.0, requires_grad=True),
            "loss_box_reg": torch.tensor(1.0, requires_grad=True),
            "loss_rpn_cls": torch.tensor(1.0, requires_grad=True),
            "loss_rpn_loc": torch.tensor(1.0, requires_grad=True),
        }
        return losses, None, None, None


def _endless_batches():
    while True:
        yield ([{"instances": None}], [{"instances": None}], [{}], [{}])


def _build_trainer(events, etjc_calls, metrics_log):
    trainer = object.__new__(ETSCityToBDDTrainer)
    trainer.cfg = _cfg()
    trainer.use_etjc = True
    trainer._teacher_initialized = False
    trainer._allow_teacher_ema = False
    trainer._last_logged_stage = None
    trainer.iter = 0
    trainer._trainer = SimpleNamespace(iter=0, _data_loader_iter=_endless_batches())
    trainer.model = _FakeModel()
    trainer.remove_label = lambda data: data
    trainer.add_label = lambda data, labels: data
    trainer._teacher_and_expert_labels = lambda strong, weak: ([], [], [])
    trainer._prototype_zero_loss = lambda: torch.tensor(0.0, requires_grad=True)
    trainer._write_metrics = lambda metrics: metrics_log.append(
        (trainer.iter, set(metrics))
    )
    trainer._copy_main_model = lambda: events.append(("copy", trainer.iter))
    trainer.optimizer = SimpleNamespace(
        zero_grad=lambda: None,
        step=lambda: events.append(("opt_step", trainer.iter)),
    )

    def _etjc_losses(source, target, teacher_dets, expert_labels):
        etjc_calls.append(trainer.iter)
        return {
            "loss_proto_es": torch.tensor(1.0, requires_grad=True),
            "loss_proto_ts": torch.tensor(1.0, requires_grad=True),
            "loss_proto_cd": torch.tensor(1.0, requires_grad=True),
        }

    trainer._etjc_losses = _etjc_losses
    return trainer


def _run(trainer, iterations):
    for iteration in iterations:
        trainer.iter = iteration
        trainer.run_step_full_semisup()


def test_teacher_copy_once_and_ema_once_per_step_after_optimizer(monkeypatch):
    events, etjc_calls, metrics_log = [], [], []
    trainer = _build_trainer(events, etjc_calls, metrics_log)
    monkeypatch.setattr(
        DINOTeacherTrainer,
        "_update_teacher_model",
        lambda self, keep_rate=0.9996: events.append(("ema", self.iter, keep_rate)),
    )

    _run(trainer, [19998, 19999, 20000, 20001, 20002])

    copies = [event for event in events if event[0] == "copy"]
    assert copies == [("copy", 20000)], "student->teacher copy must happen exactly once, at 20k"

    emas = [event for event in events if event[0] == "ema"]
    assert [event[1] for event in emas] == [20000, 20001, 20002], (
        "EMA must run exactly once per step from 20k on and never in burn-in"
    )
    assert all(event[2] == 0.9996 for event in emas)

    # EMA must come after the optimizer step of the same iteration.
    for iteration in (20000, 20001, 20002):
        step_index = events.index(("opt_step", iteration))
        ema_index = events.index(("ema", iteration, 0.9996))
        assert step_index < ema_index

    # The base class calls _update_teacher_model at the start of every step;
    # outside the gate it must be a silent no-op (double-EMA guard).
    before = len(events)
    trainer._update_teacher_model(0.5)
    assert len(events) == before


def test_etjc_starts_at_25k_and_etct_keeps_flowing(monkeypatch):
    events, etjc_calls, metrics_log = [], [], []
    trainer = _build_trainer(events, etjc_calls, metrics_log)
    trainer._teacher_initialized = True
    monkeypatch.setattr(
        DINOTeacherTrainer,
        "_update_teacher_model",
        lambda self, keep_rate=0.9996: None,
    )

    _run(trainer, [24999, 25000])

    assert etjc_calls == [25000], "ETJC must start exactly at ETJC_START_ITER"

    by_iter = dict(metrics_log)
    # 24999: ETCT active, proto losses only zero-anchored.
    assert "loss_cls_pseudo" in by_iter[24999]
    assert "loss_box_reg_pseudo" in by_iter[24999]
    assert "loss_proto_es" in by_iter[24999]  # zero anchor keeps DDP in sync
    # 25000: ETJC is ADDED, ETCT does not disappear.
    assert "loss_cls_pseudo" in by_iter[25000]
    assert "loss_box_reg_pseudo" in by_iter[25000]
    assert "loss_rpn_loc_pseudo" in by_iter[25000]
    assert {"loss_proto_es", "loss_proto_ts", "loss_proto_cd"} <= by_iter[25000]
    # Source supervision persists in every stage.
    assert "loss_cls" in by_iter[24999] and "loss_cls" in by_iter[25000]


def test_burn_in_has_no_target_losses_and_no_teacher_updates(monkeypatch):
    events, etjc_calls, metrics_log = [], [], []
    trainer = _build_trainer(events, etjc_calls, metrics_log)
    monkeypatch.setattr(
        DINOTeacherTrainer,
        "_update_teacher_model",
        lambda self, keep_rate=0.9996: events.append(("ema", self.iter)),
    )

    _run(trainer, [0, 1, 19999])

    assert not [event for event in events if event[0] in ("copy", "ema")]
    for _, keys in metrics_log:
        assert not any(key.endswith("_pseudo") for key in keys)
        assert "loss_cls" in keys


def test_eq14_weights_pseudo_regression_kept_and_lambda_es():
    events, etjc_calls, metrics_log = [], [], []
    trainer = _build_trainer(events, etjc_calls, metrics_log)
    record = {
        "loss_cls": torch.tensor(1.0),
        "loss_cls_pseudo": torch.tensor(1.0),
        "loss_box_reg_pseudo": torch.tensor(1.0),
        "loss_rpn_loc_pseudo": torch.tensor(1.0),
        "loss_D_img_s": torch.tensor(1.0),
        "loss_proto_es": torch.tensor(1.0),
        "loss_proto_ts": torch.tensor(1.0),
        "loss_proto_cd": torch.tensor(1.0),
        "data_time": 0.1,  # non-loss keys must be ignored
    }
    weighted = trainer._weight_losses(record)

    assert float(weighted["loss_cls"]) == 1.0
    assert float(weighted["loss_cls_pseudo"]) == 1.0
    assert float(weighted["loss_box_reg_pseudo"]) == 1.0, "pseudo box regression must not be zeroed"
    assert float(weighted["loss_rpn_loc_pseudo"]) == 1.0, "pseudo RPN regression must not be zeroed"
    assert float(weighted["loss_D_img_s"]) == 0.0, "GRL domain loss must be zeroed by DIS_LOSS_WEIGHT"
    assert float(weighted["loss_proto_es"]) == 0.1
    assert float(weighted["loss_proto_ts"]) == 1.0
    assert float(weighted["loss_proto_cd"]) == 1.0
    assert "data_time" not in weighted
