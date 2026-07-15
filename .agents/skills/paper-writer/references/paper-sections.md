# Paper Sections

Read when planning or drafting manuscript sections.

## Title and Abstract

Make the title concise and mechanism- or insight-centered. Avoid stacked acronyms and promotional adjectives.

Build the abstract from task and setting, specific unresolved problem, central insight, framework, verified findings, and bounded conclusion. Include no citations and no unsupported numbers.

## Introduction

Construct an argument, not a generic survey:

1. Establish the practical adaptation setting and consequential shift.
2. Describe the relevant solution family.
3. Isolate a concrete failure under stated conditions.
4. Explain its cause and consequence.
5. Present the insight and conceptual framework.
6. State two to four concrete, non-overlapping contributions.

Replace universal gaps such as “cannot fully eliminate the domain gap” with an observable failure and its conditions. Contributions should describe research substance, not ordinary implementation.

## Related Work

Organize by technical relationship to the paper, not chronology or a fixed taxonomy. For each direction, synthesize its principle, distinguish representative approaches, expose the relevant unresolved issue, and position the current work objectively. Use verified references; mark uncertain bibliographic details `[REFERENCE NEEDED]`.

## Method

Use the subset needed: problem formulation, assumptions, notation, baseline, overview, component mechanisms, objectives, training, and inference. Define symbols at first use; distinguish domains, labels, pseudo-labels, predictions, and representations. Every equation must clarify an operation or objective, and every loss must connect to a stated role.

For each component, write in this order when useful: motivation, inputs/outputs, mechanism, mathematical formulation, interaction, optimization, and expected effect. Keep terminology aligned across prose, equations, algorithms, figures, and captions.

## Experiments, Conclusion, and Visuals

In the experiments narrative, state questions before evidence and interpret only verified results. Load `experiments-reproducibility.md` for full requirements.

Conclude with the problem, central insight, verified finding, scope, and material limitations without repeating the abstract.

Suggest a figure or table only when it carries a necessary claim. Specify its purpose, visual elements, information flow, and a self-contained caption; do not impose fixed figure numbering before the paper structure exists.
