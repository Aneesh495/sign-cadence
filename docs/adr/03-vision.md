# Crop faces from pose landmarks

## Context

The full-resolution face task missed every frame in the first three-clip study. A fixed central rectangle fails when the signer leans or the camera shifts.

## Decision

Size a per-frame crop around the pose nose from shoulder distance, then project face coordinates back to the source. Match hands to anatomical wrists by distance rather than a selfie convention.

## Consequences

The tighter crop recovered face observations. The detector still loses hands, and its geometry remains a proxy for linguistic evidence. Preserve the failed run when comparing new thresholds.

[Implementation](../../cadence/vision.py) · [Editable diagram](../diagrams/03-vision.dot) · [Rendered diagram](../diagrams/03-vision.svg)
