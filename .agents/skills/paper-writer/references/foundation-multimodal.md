# Foundation and Multimodal Adaptation

Read when a method uses foundation models, vision-language models, open-vocabulary systems, multimodal priors, prompts, or large-model teachers.

## Role First

Define the external model's role precisely: frozen feature extractor, teacher, pseudo-label generator, proposal source, semantic prior, prompt-conditioned classifier, mask generator, representation regularizer, or initialization. Models such as DINOv2, CLIP, Grounding DINO, and SAM are examples, not mandatory ingredients.

Specify what information enters the adaptation system, where it enters, whether gradients flow, and whether the model is used during training, inference, or both. Distinguish general visual knowledge from evidence of target-domain competence.

## Claims and Risks

Evaluate:

- pretraining-data overlap and hidden target exposure;
- closed-set versus open-vocabulary assumptions;
- prompt templates, class-name engineering, and vocabulary coverage;
- proposal, localization, mask, or semantic noise;
- confidence calibration and teacher bias;
- compute, memory, latency, and licensing constraints;
- dependence on model scale or proprietary components.

Do not attribute gains to “foundation knowledge” without a controlled baseline. Compare against matched initialization or frozen-feature alternatives when possible.

## Evidence

Useful tests include role ablations, teacher/model swaps, prompt sensitivity, frozen versus tuned variants, quality and coverage of generated supervision, seen/unseen category breakdowns, pretraining controls, cost analysis, and failure cases under severe shifts.

For multimodal methods, explain which modality supplies complementary information, how representations are aligned or fused, what happens when modalities conflict, and whether the gain persists without privileged information at inference.
