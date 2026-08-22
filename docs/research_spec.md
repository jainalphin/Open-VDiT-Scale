# Research specification

## Question

Which data-selection policy gives the best video-generation adaptation quality per GPU-hour under a fixed model and training budget?

## Independent variable

Selection policy:

- uniform random control;
- technical/quality score only;
- motion and semantic stratification;
- quality–diversity Pareto selection.

## Controlled variables

Model revision, adapter method and rank, accepted training examples, total tokens/steps, resolution, clip length, optimizer, learning-rate schedule, precision, checkpoint policy, seed set, prompt suite, evaluator versions, and hardware class.

## Baselines

- **E0:** official LTXV 2B LoRA reproduction; engineering gate only.
- **B0:** unadapted zero-shot checkpoint on the frozen evaluation suite.
- **B1:** uniform-sampled adaptation at the experiment budget; primary control.

## Primary outcomes

Report a vector, not a single magical score:

- text/video alignment;
- visual fidelity;
- temporal consistency and motion behavior;
- diversity and semantic coverage;
- training stability;
- GPU-hours and estimated cloud cost;
- inference latency and peak memory for the selected checkpoint.

All metrics must specify implementation, checkpoint, preprocessing, sample count, confidence/seed treatment, and known limitations. Human or VLM judgment supplements rather than silently replaces objective metrics.

## Confirmatory comparison

Select the strongest treatment using exploratory runs, then rerun **B1 versus that treatment with two seeds each**, equalized by training tokens/steps. Freeze the decision rule before running the confirmatory comparison.

## Required ablations

- remove deduplication;
- remove diversity objective from the Pareto policy;
- remove motion stratification;
- vary selected-set size while holding updates fixed;
- check whether gains persist by motion, semantic, quality, and duration slices.

## Stop and downscope rules

1. Protect E0, B0, B1, and the two-seed primary comparison.
2. Stop a run on non-finite loss, repeated data corruption, unrecoverable checkpoint failure, or projected hard-cap breach.
3. Remove optional model/system ablations before reducing the primary comparison.
4. If full-resolution adaptation is not feasible, reduce clip length/resolution consistently across B1 and treatments and record the decision before continuing.
5. If the selected dataset is too small for valid comparisons, publish a data-system benchmark and do not claim adaptation superiority.

## Falsification

The central claim fails if the selected policy does not outperform B1 across the preregistered decision rule, if improvements disappear under the second seed, or if quality gains are explained by reduced diversity/cost imbalance.

