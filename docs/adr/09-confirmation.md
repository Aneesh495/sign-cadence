# Bind confirmation to one revision

## Context

A late synthesize request can race a correction. An uncertain hypothesis can also sound credible when read aloud.

## Decision

Bind the review digest to the source hash, revision and ordered cues. Require the same digest at confirmation. Every edit invalidates existing speech. An uncertain reading never supplies a ready-to-confirm draft.

## Consequences

One human action cannot establish the translation is correct. The browser requires an explicit correction and confirmation. Tests exercise stale confirmation and failed edits.

[Implementation](../../cadence/review.py) · [Editable diagram](../diagrams/09-confirmation.dot) · [Rendered diagram](../diagrams/09-confirmation.svg)
