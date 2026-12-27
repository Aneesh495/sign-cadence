# Separate activity from token identity

## Context

CTC predicts token spikes that often occupy much less time than the source movement. A fixed extension can silently cross a gap.

## Decision

Fit a ridge activity classifier on the timed tokens and nearby idle frames. Expand only a single witness contained in a visible run. Preserve separate runs across missing frames.

## Consequences

On the first timing comparison, matched error dropped from about 164 ms to 78 ms. The final synthetic corpus also changed its marker rendering. Neither comparison supplies real sign boundaries.

[Implementation](../../cadence/boundary.py) · [Editable diagram](../diagrams/07-boundaries.dot) · [Rendered diagram](../diagrams/07-boundaries.svg)
