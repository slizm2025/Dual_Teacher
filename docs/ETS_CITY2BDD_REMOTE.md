# Cityscapes to BDD100k ETS alignment

This workflow matches all disclosed non-fusion settings in Table S7 and
Algorithm 1. The consistent, inconsistent, and unilateral pseudo-label fusion
remains the sole intentional method deviation.

## Workflow

1. Run `scripts/train_ets_expert_city2bdd.sh` to train the frozen DINOv3 ViT-H+
   expert for 40k iterations at 592-pixel input height. The existing 256-to-128
   prototype MLP is attached and saved in checkpoints. The paper does not
   disclose another expert-prototype objective, so none is invented.
2. Run `scripts/export_ets_prototypes_city2bdd.sh` against the 20k checkpoint.
   It rejects another iteration or a checkpoint without prototype weights,
   filters at 0.8, applies 0.999 EMA in sorted image-id order, and writes a
   frozen bank with typed reproducibility metadata.
3. Generate BDD pseudo-labels from the expert's 40k checkpoint through the
   existing `train_net.py --gen-labels` workflow.
4. Set `EXPERT_PSEUDOGT` and `EXPERT_PROTOTYPES`, then run
   `scripts/run_ets_city2bdd.sh`.

`configs/ets_city2bdd_strict.yaml` is the sole numeric source for strict
training. The validator reads it directly and checks every listed non-fusion
key; `COLLAB_*` keys are excluded.

Teacher parameters remain untouched during the first 20k source-only steps.
At iteration 20k the teacher is copied from the student before ETCT inference;
afterward teacher EMA runs only after the student optimizer step. ETJC losses
start at iteration 25k. Prototype banks are checkpointables restored on resume.

## Remote validation

Run in the server environment containing PyTorch, Detectron2, CUDA, datasets,
and weights:

```bash
pytest -q tests/test_collaborative_fusion.py tests/test_collaborative_labels.py \
  tests/test_soft_label_loss.py tests/test_prototype_align.py
python -m py_compile run_ets_city2bdd.py export_ets_expert_prototypes.py
```

Then smoke-test one batch at iterations 0, 20000, and 25000 before starting the
full four-GPU job.
