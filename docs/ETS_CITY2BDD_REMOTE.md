# Cityscapes -> BDD100k ETS reproduction

Single authoritative pipeline. Everything outside the three-stage pseudo-label
fusion matches the paper's disclosed settings (main text Sec. 3.3/4.2/4.3/5.2,
supplementary Table S7 and Algorithm 1); the fusion is the sole intentional
method deviation.

## Canonical files

- Contract: `dinoteacher/engine/city2bdd_contract.py` — every locked value,
  the three experiment modes, the CLI whitelist, and the startup snapshot.
- Trainer: `dinoteacher/engine/city2bdd_trainer.py` (`ETSCityToBDDTrainer`).
- Datasets: `dinoteacher/data/city2bdd_schema.py` + `city2bdd_datasets.py`
  register the seven shared classes (`person, rider, car, truck, bus,
  motorcycle, bicycle`); Cityscapes' `train` class is filtered and sparse BDD
  ids `0,1,2,3,4,6,7` are compacted to `0..6`.
- Configs: `configs/ets_city2bdd_baseline.yaml` (pure paper baseline),
  `configs/ets_city2bdd_collab3stage.yaml` (fusion innovation),
  `configs/vit_labeller_city2bdd.yaml` (expert).
- Provenance: `dinoteacher/engine/city2bdd_provenance.py` — sha256 sidecars
  binding each artifact to its checkpoint, role, iteration, threshold, and
  class schema. The trainer refuses unsigned or stale artifacts.
- Superseded generations live in `legacy/` and must not be used.

## Workflow (server, 4x GPU)

1. `scripts/city2bdd_1_train_expert.sh` — frozen DINOv3 ViT-H+ expert, 592px,
   seven classes, 40k iterations.
2. `scripts/city2bdd_2_export_prototypes.sh` — frozen prototype bank from the
   20k checkpoint (`model_0019999.pth`), 0.8 filter, 0.999 EMA, sidecar signed.
3. `scripts/city2bdd_3_gen_labels.sh` — BDD pseudo labels from the 40k
   checkpoint (`model_0039999.pth`), filtered at 0.8 offline, sidecar signed.
   Refuses a GEN_OUTPUT_DIR holding a `last_checkpoint` (it would silently
   override MODEL.WEIGHTS).
4. `scripts/city2bdd_4_train.sh` — 100k online training. `CONFIG` selects the
   mode; default is the collab3stage innovation, set
   `CONFIG=configs/ets_city2bdd_baseline.yaml` for the paper baseline.

## Training schedule (enforced and logged)

- `< 20k` source-only burn-in, teacher untouched.
- `20k` one hard student->teacher copy, then ETCT starts; teacher sees only the
  weak target view, the student target loss uses only the strong view; pseudo
  classification AND regression losses are kept (Eq. 2).
- `>= 25k` ETJC prototype losses are ADDED (lambda_ES=0.1, lambda_TS=1.0,
  lambda_CD=1.0); ETCT keeps flowing. Total loss follows Eq.(14). The
  duplicated L_colsup on Algorithm 1 line 26 is a typesetting error.
- Every step: teacher EMA (0.9996) exactly once, after the optimizer step.
- Stage boundaries are logged at iterations 19999/20000/24999/25000; a full
  contract snapshot is printed before the first iteration.

## Contract: diagnostic, not enforcing

Every paper parameter is adjustable via YAML or CLI. The contract only
**diagnoses** how a run deviates from the reference templates; it never blocks a
value deviation.

- `build_contract_report(cfg)` labels the run: a standard mode name
  (`paper_baseline` / `collab3stage` / `fusion_only_ablation`) when it matches a
  template exactly, otherwise `custom_experiment` with the nearest template
  named (ties favour `collab3stage`, then `paper_baseline`, then the ablation).
- The startup snapshot prints, per key, actual / reference / `*DIFF`, and is
  logged at WARNING when any diff exists (it is the only safety net now).
- CLI overrides have no whitelist; the only check is KEY VALUE pairing syntax.
- Class count: `NUM_CLASSES` 7/8 map to the `seven`/`eight` profiles; any other
  value is a `custom` profile (not rejected). Runnability of a custom count is
  decided by the structural checks below.
- Provenance: sidecars RECORD the actual checkpoint iteration, threshold, model
  role and class count; they are not compared to fixed paper values. Official
  scripts default to 20k prototypes / 40k labels but expose
  `NUM_GPUS`/`NUM_CLASSES`/`CHECKPOINT_ITERATION`.
- `STRICT_PROVENANCE=True` requires a sidecar; `False` allows a missing sidecar
  but still verifies SHA/schema/class-count when one is present.

### Structural errors (the only hard failures)

- file missing or unreadable; sidecar SHA / schema mismatch when present;
- dataset not registered, or its `thing_classes` count != `NUM_CLASSES`;
- pseudo-label class id `>= NUM_CLASSES`, or `class_probs` width `> NUM_CLASSES`;
- prototype artifact shape/dim != model, or missing `prototype_head`;
- `IMG_PER_BATCH_*` not divisible by the world size;
- CLI overrides not in KEY VALUE pairs.

GPU count is set via `--num-gpus` (`NUM_GPUS`); global batch is preserved on any
count dividing `IMG_PER_BATCH_*` (a non-4 world size only warns).

## Class profile: seven-class (paper) vs eight-class (reuse)

The paper (Sec. 5.2, verbatim): *"Cityscapes with seven shared classes is
adopted as the source domain"* for C->B. So the **seven-class profile is
baseline-faithful** and is the default of every canonical config above.

An **eight-class profile** is also supported for reusing an existing DT-style
8-class labeller and its BDD pseudo labels without regeneration. It trains the
full 8-class Cityscapes source and evaluates the 7 shared BDD classes (COCO
averages over present categories, so "train" drops out; K=7 emerges either way).
It is reported as a deviation in the startup snapshot. Configs:
`ets_city2bdd_fusion_only_reuse8.yaml` and `ets_city2bdd_collab3stage_reuse8.yaml`
set `NUM_CLASSES: 8`, the raw `BDD_day_train` / `BDD_day_val` datasets, and
`STRICT_PROVENANCE: False`.


Fusion-only reuse needs neither prototypes nor regeneration — just the existing
8-class pkl:

```bash
CONFIG=configs/ets_city2bdd_fusion_only_reuse8.yaml \
EXPERT_PSEUDOGT=/path/to/existing/BDD_day_train_dino_anno_vith16plus.pkl \
bash scripts/city2bdd_4_train.sh
```

A fair comparison of baseline fusion vs the three-stage fusion holds the pkl
constant, so it is valid under either profile; only the absolute mAP shifts
relative to the paper's 7-class numbers.

## Audit status (2026-07-14)

Fixed after review:
- **Domain discriminator was leaking.** The `DAobj...shortcut` meta-arch always
  emits a GRL `loss_D_img_s` from the supervised branch; the consolidated
  trainer's loss weighting now multiplies it by `DIS_LOSS_WEIGHT` (=0), matching
  the base trainer, so no adversarial gradient reaches the backbone. Affects
  every mode including fusion-only.
- **Cross-domain prototype loss (Eq. 13)** reverted to the base bank-based form
  (align current student prototypes against the confidence-weighted EMA banks of
  Eq. 10), removing an override that used one-shot mini-batch prototypes.
- **`train()` return value** now surfaces `_last_eval_results_teacher` (the paper
  reports the EMA teacher) instead of returning `None`.

Full ETJC method is BLOCKED for faithful reproduction (fusion-only is unaffected
and ready):
- **Expert prototype head is untrained.** The expert config has
  `BURN_UP_STEP=100000 > MAX_ITER=40000`, so the expert only ever runs source
  detection loss and the prototype MLP gets no semantic gradient. Exported
  prototypes reflect an untrained head. The paper says the prototype network is
  "pre-trained on labeled source data" but gives no objective, so none is
  invented; the export prints a loud warning. **The full method cannot be called
  paper-faithful until this objective is defined.**

Open `[NEEDS VERIFICATION]` (do not silently "fix"):
- Expert artifacts come from the EMA teacher branch (paper unclear on student vs
  EMA); recorded per sidecar as `model_role`.
- Student prototypes (Eq. 9) currently use the collaborative pseudo-label boxes
  on target and source GT boxes; the paper's notation may intend each model's own
  predictions.
- Prototype banks update per-rank with no all-reduce; on 4 GPUs each rank builds
  a different EMA target. Consider synchronising if it hurts convergence.
- The teacher runs in `train()` mode, so VGG16-BN buffers drift on the weak/jitter
  forwards (EMA'd back only weakly at keep=0.9996). This is inherited DT
  behaviour; switching the teacher to `eval()` is a research decision, not a
  clear fix.
- Fusion soft labels: the model inference now attaches the full foreground
  class posterior as `class_probs`, and the fusion reads the hard class/score
  from the `scores`/`pred_classes` fields (stages 1 and 3 unchanged) while using
  the posterior only for the stage-2 soft blend. Existing 8-class pkls (stored
  as `one-hot * score`) still work with a degenerate two-class soft target;
  re-run `gen_labels` with the 40k expert to get full-posterior soft labels.

## Validation

```bash
pytest -q tests/test_city2bdd_contract.py tests/test_city2bdd_trainer_lifecycle.py \
  tests/test_collaborative_fusion.py tests/test_collaborative_labels.py \
  tests/test_soft_label_loss.py tests/test_prototype_align.py tests/test_expert_artifact.py
python -m py_compile run_ets_city2bdd.py run_city2bdd_expert.py \
  export_city2bdd_prototypes.py write_city2bdd_sidecar.py filter_city2bdd_pseudo_labels.py
```

Then smoke-test one batch at iterations 0, 20000, and 25000 before starting the
full four-GPU job, and confirm the log shows the contract snapshot plus the
four stage-boundary lines.
