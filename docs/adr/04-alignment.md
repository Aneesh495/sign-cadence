# Align sparse timing labels

## Context

A sentence translation rarely specifies one sign per word. A hard frame label for each target would give the model false timing supervision.

## Decision

Sum legal CTC paths in log space. Mask symbol emissions outside the intervals supplied by reviewers. Blanks remain legal and equal adjacent targets require a blank.

## Consequences

CTC may learn narrow spikes. It can also fail if a narrow target window makes all paths impossible. The exhaustive path test compares probabilities and gradients for short sequences.

[Implementation](../../cadence/align.py) · [Editable diagram](../diagrams/04-alignment.dot) · [Rendered diagram](../diagrams/04-alignment.svg)
