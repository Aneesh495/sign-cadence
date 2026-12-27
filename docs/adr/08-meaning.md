# Keep meaning separate from recognition

## Context

A token sequence cannot be treated as English word order. Two visually similar references can resolve to the same pronoun while pointing to different people.

## Decision

Use a small generated grammar with explicit referent and polarity. For locally annotated footage, learn whole-phrase mappings per target language and flag collisions, unknowns and composed phrases.

## Consequences

The grammar covers seven movement symbols. Private phrase assembly cannot infer grammatical structure from unfamiliar combinations. A reviewer can replace text while retaining the original hypothesis.

[Implementation](../../cadence/language.py) · [Editable diagram](../diagrams/08-meaning.dot) · [Rendered diagram](../diagrams/08-meaning.svg)
