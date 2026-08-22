# Data layout

Do not commit full video datasets or secrets.

- `manifests/`: versioned source, accepted, rejected, split, feature, and selection manifests.
- `samples/`: tiny redistribution-safe fixtures for tests only.
- `splits/`: immutable prompt/evaluation split identifiers.

Each manifest must record provenance, license/terms, source ID, checksum, rejection reason, feature versions, and selection policy/version.

