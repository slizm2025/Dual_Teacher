# Research Foundations

Read this file for every invocation.

## Scientific Argument

Establish this chain before drafting:

`setting -> distribution shift -> prior limitation -> underlying cause -> insight -> mechanism -> expected behavior -> evidence -> bounded conclusion`

For each component, determine its problem, inputs and outputs, operation, supervision, optimization signal, interaction with the framework, computational implications, and validating experiment. A module earns its place only when it advances the central research question.

Separate six epistemic levels: established fact, assumption, motivation, observation, interpretation, and supported conclusion. Phrase each at its actual strength. Correlation supports an interpretation, not a causal proof.

## Integrity Guardrails

Ground results, citations, dataset protocols, implementation details, theoretical guarantees, novelty, and state-of-the-art claims in supplied or verified evidence. Represent absent information with specific placeholders such as `[DATASET]`, `[SETTING]`, `[BACKBONE]`, `[RESULT]`, `[REFERENCE NEEDED]`, or `[NEEDS VERIFICATION]`.

Reserve “the first,” “state of the art,” and “significantly outperforms” for cases with adequate literature coverage and compatible evidence. Otherwise prefer bounded formulations: “differs from prior approaches by,” “the results suggest,” or “under the evaluated settings.”

## Field Map

Determine the precise setting rather than using “domain adaptation” generically:

- UDA, SSDA, source-free DA, multi-source DA;
- partial, open-set, universal, continual, or online DA;
- domain generalization and test-time adaptation;
- synthetic-to-real, cross-condition, cross-modal, or multimodal adaptation.

Reason with the relevant shift: covariate, label, conditional, concept, style, sensor, weather, geographic, temporal, or modality shift. State source/target access, label spaces, supervision, and test-time update assumptions.

Select methods by relevance: adversarial or discrepancy alignment; moment matching; self-training; teacher-student learning; pseudo-label refinement; consistency; entropy or information objectives; uncertainty and calibration; contrastive or prototype learning; optimal transport; invariant learning; normalization; image translation; curriculum or reweighting; source-free or test-time updates.

## Task Conditioning

Adapt claims and metrics to the downstream task:

- Classification: category shift, calibration, accuracy and per-class behavior.
- Detection: foreground-background imbalance, classification-localization consistency, AP/mAP and detector protocol.
- Segmentation: pixel/output alignment, boundaries, rare classes, IoU/mIoU.
- Re-identification: identity discrimination, retrieval, mAP/CMC.
- Depth/pose: geometry and task-specific errors.
- Medical/remote sensing: institution, sensor, geography, temporal shift, and domain-valid evaluation.
- Vision-language: prompt sensitivity, semantic priors, vocabulary coverage, and multimodal alignment.

Do not transfer assumptions or metrics between tasks without justification.
