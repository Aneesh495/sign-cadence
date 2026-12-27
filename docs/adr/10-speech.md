# Issue audio only after validation

## Context

A missing voice or partial file can leave an apparently successful audio receipt. A language switch can also silently select the wrong voice.

## Decision

Render each cue using an explicit locale and voice. Expand supported symbols before synthesis. Check the PCM and only then construct the combined WAV and receipt.

## Consequences

The receipt binds bytes to reviewed text and selected voices. It cannot prove pronunciation. The mixed-language test checks both segments and a 100 ms silent separator.

[Implementation](../../cadence/speech.py) · [Editable diagram](../diagrams/10-speech.dot) · [Rendered diagram](../diagrams/10-speech.svg)
