# Reproducibility contract

Every reported run must preserve:

- code commit and dirty-state note;
- environment lock or container digest;
- dataset manifest hash and selection config;
- model/checkpoint revision and license record;
- training config, seed, hardware, wall time, GPU-hours, and cost;
- raw metric files and generated-sample manifest;
- stdout/stderr log and checkpoint/resume evidence;
- experiment card written before execution;
- interpretation written after execution.

Results without these fields may be exploratory but cannot support final claims.

