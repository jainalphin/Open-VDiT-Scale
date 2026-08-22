# System architecture

```text
source metadata/media
        |
        v
license + integrity validation -> versioned manifests -> technical/motion/semantic features
                                                       |
                                                       v
                           uniform / quality / stratified / Pareto selectors
                                                       |
                                                       v
                                     deterministic shards + dataset cards
                                                       |
                                                       v
                               LTXV 2B adapter training + checkpoint/resume
                                                       |
                                                       v
                          frozen generation suite -> metrics -> failure slices
                                                       |
                                                       v
                        profiler -> inference service -> load/fault/cost reports
```

Every stage reads an immutable input manifest and writes a new versioned artifact. Experiment configs reference dataset, model, code commit, environment, seed, and evaluator revisions.
