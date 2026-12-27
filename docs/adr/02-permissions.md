# Freeze permissions before fitting

## Context

An edited license field or duplicate subject can invalidate a training run even if all video hashes match.

## Decision

Check the source, task, allowed use and license as one policy. Reject shared signer, session, studio and content groups across partitions. Require a separately approved digest and recheck video and annotation bytes.

## Consequences

A manifest can only assert identity. Delivery depends on the operator reconciling aliases and preserving consent records. The independent controls rehash an incompatible task and an overlapping signer.

[Implementation](../../cadence/rights.py) · [Editable diagram](../diagrams/02-permissions.dot) · [Rendered diagram](../diagrams/02-permissions.svg)
