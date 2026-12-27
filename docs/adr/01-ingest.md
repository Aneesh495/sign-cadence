# Bounded presentation clock

## Context

Reading video by frame number drifts when the camera changes cadence. The last visible frame can also appear to cover a long interruption.

## Decision

Decode one immutable buffer on one video track. Use rational presentation time and normalize to milliseconds. Keep one pending RGB frame until the next timestamp determines the end.

## Consequences

A presentation gap over 400 ms ends the prior observation early. Smaller gaps remain part of the previous interval. Missing or repeated timestamps fail closed. The VFR probe has 40 frames and ends at 2,150 ms.

[Implementation](../../cadence/video.py) · [Editable diagram](../diagrams/01-ingest.dot) · [Rendered diagram](../diagrams/01-ingest.svg)
