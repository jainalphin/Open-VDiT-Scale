# Execution gates

The Excel workbook in `planning/` is the task-level source of truth. This file records only repository-level gates.

## Gate 1 — question and evidence contract

- [ ] Research question, hypotheses, metrics, slices, and stop rules are frozen.
- [ ] Dataset license/provenance and exclusion rules are documented.
- [ ] `ENGINEERING_LOG.md` and experiment registry are active.

## Gate 2 — data system

- [ ] Versioned raw/accepted/rejected manifests exist.
- [ ] Validation, deduplication, feature extraction, and sampling are tested.
- [ ] Uniform, quality-only, stratified, and Pareto selections are reproducible from config.

## Gate 3 — baselines

- [ ] E0 official adaptation reproduction passes resume and sample checks.
- [ ] B0 frozen zero-shot prompt suite is versioned.
- [ ] B1 uniform control completes at the frozen compute budget.

## Gate 4 — primary research result

- [ ] Treatments use the same model, tokens/steps, prompt suite, and evaluation code as B1.
- [ ] Primary comparison is confirmed with two seeds.
- [ ] Ablations and failure slices test the proposed causal explanation.
- [ ] Every table traces to raw configuration and metrics.

## Gate 5 — systems evidence

- [ ] Single- versus two-GPU correctness and scaling are measured.
- [ ] A profile leads to an implemented change and a re-profiled delta.
- [ ] Service load tests report P50/P95, throughput, failures, queue behavior, and cost.
- [ ] Fault injection, recovery, and rollback evidence exists.

## Gate 6 — release

- [ ] Reproduction command works from a clean environment.
- [ ] Technical report includes negative results, limitations, and compute accounting.
- [ ] Third-party code/model/data attribution is complete.
- [ ] Resume bullets link to public evidence rather than unsupported claims.
