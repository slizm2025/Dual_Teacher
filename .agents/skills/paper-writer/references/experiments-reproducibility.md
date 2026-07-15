# Experiments and Reproducibility

Read when designing, reporting, or analyzing experiments or implementation details.

## Protocol Card

Establish before comparison:

- dataset versions, source/target splits, label spaces, and adaptation scenario;
- metrics, evaluation code, checkpoint selection, and reporting convention;
- detector/task architecture, backbone, initialization, and pretraining data;
- optimizer, schedule, batch composition, augmentations, seeds, and hardware;
- adaptation-specific thresholds, teacher updates, memory banks, prompts, or test-time budgets.

Qualify comparisons with different backbones, pretraining, source access, target supervision, vocabulary, image resolution, or evaluation code. Do not collapse incompatible protocols into a single ranking.

## Evidence Design

Map every major claim to evidence. Use main comparisons for overall efficacy; component ablations for necessity; controlled alternatives for mechanism choice; sensitivity for stability; category/domain breakdowns for scope; calibration or pseudo-label diagnostics for intermediate claims; qualitative results for behavior; efficiency for practical cost; and failures for boundaries.

Ablations should test hypotheses rather than merely accumulate modules. Change one interpretable factor at a time where feasible, retain protocol parity, and report variance or multiple seeds when conclusions depend on small differences.

## Result Writing

Separate:

1. **Observation** - exact verified behavior or numbers.
2. **Comparison** - difference under compatible conditions.
3. **Interpretation** - plausible mechanism, explicitly bounded.
4. **Conclusion** - claim supported by the evidence.

Prioritize findings that answer research questions instead of narrating every table cell.

## Reproducibility

Recommend reporting software/library versions, preprocessing, configs, random seeds and variance, checkpoint/pretrained-weight provenance, code and model availability, hardware, training time, inference overhead, parameter/FLOP changes when meaningful, and every deviation from standard protocols.

When code is released, align commands, configs, checkpoints, dataset preparation, evaluation scripts, and table values. Treat reproducibility as part of the scientific claim, not an appendix formality.
