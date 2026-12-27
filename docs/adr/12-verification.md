# Recompute evidence against frozen inputs

## Context

An ordinary checksum also verifies a deliberately edited file if the editor recomputes the manifest. Training counters can be internally consistent and still misleading.

## Decision

Rebuild synthetic splits and inputs, replay checkpoints and recompute edits. Check the separately stored timed annotation, correction, confirmation and PCM. Reject semantic changes even after ordinary hashes are recomputed.

## Consequences

Replay checks the saved model and results. It does not prove that a particular optimizer produced the weights. The workflow also records training traces and verifies the wheel in a separate environment.

[Implementation](../../cadence/verify.py) · [Editable diagram](../diagrams/12-verification.dot) · [Rendered diagram](../diagrams/12-verification.svg)
