# Retain timed prefix witnesses

## Context

Greedy decoding discards alternatives and collapses repeated symbols when the distinction depends on a short blank.

## Decision

Keep separate blank and nonblank mass per prefix. Store the strongest timed witness alongside summed path mass, with bounded beam width and per-frame candidate count.

## Consequences

Pruning removes valid paths and inflates the retained mass. Scores describe search confidence. They cannot certify meaning. A repeated-symbol test checks that the blank separates two hits.

[Implementation](../../cadence/beam.py) · [Editable diagram](../diagrams/06-beam.dot) · [Rendered diagram](../diagrams/06-beam.svg)
