# Keep isolated and continuous models separate

## Context

One isolated gloss is a different task from a continuous sequence with pauses, repetition and grammar. Combining test outcomes would hide the difference.

## Decision

Fit separate encoders on each task and visual path. Use the same seeds and fixed optimizer budget. Compare against a timed centroid using the same input representation.

## Consequences

The experiment diagnoses the training pipeline on artificial scenes. It cannot predict accuracy on actual fingerspelling. The private fitting path refuses mixed tasks and restricts active checkpoints to continuous runs.

[Implementation](../../cadence/evaluate.py) · [Editable diagram](../diagrams/05-training.dot) · [Rendered diagram](../diagrams/05-training.svg)
