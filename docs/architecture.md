# Architecture

The review studio and CLI share one decoder. Each decision links to the implementation and its editable Graphviz source.

- [Bounded presentation clock](adr/01-ingest.md) · [Source](diagrams/01-ingest.dot) · [Diagram](diagrams/01-ingest.svg)
- [Freeze permissions before fitting](adr/02-permissions.md) · [Source](diagrams/02-permissions.dot) · [Diagram](diagrams/02-permissions.svg)
- [Crop faces from pose landmarks](adr/03-vision.md) · [Source](diagrams/03-vision.dot) · [Diagram](diagrams/03-vision.svg)
- [Align sparse timing labels](adr/04-alignment.md) · [Source](diagrams/04-alignment.dot) · [Diagram](diagrams/04-alignment.svg)
- [Keep isolated and continuous models separate](adr/05-training.md) · [Source](diagrams/05-training.dot) · [Diagram](diagrams/05-training.svg)
- [Retain timed prefix witnesses](adr/06-beam.md) · [Source](diagrams/06-beam.dot) · [Diagram](diagrams/06-beam.svg)
- [Separate activity from token identity](adr/07-boundaries.md) · [Source](diagrams/07-boundaries.dot) · [Diagram](diagrams/07-boundaries.svg)
- [Keep meaning separate from recognition](adr/08-meaning.md) · [Source](diagrams/08-meaning.dot) · [Diagram](diagrams/08-meaning.svg)
- [Bind confirmation to one revision](adr/09-confirmation.md) · [Source](diagrams/09-confirmation.dot) · [Diagram](diagrams/09-confirmation.svg)
- [Issue audio only after validation](adr/10-speech.md) · [Source](diagrams/10-speech.dot) · [Diagram](diagrams/10-speech.svg)
- [Limit durable state to encrypted reviews](adr/11-retention.md) · [Source](diagrams/11-retention.dot) · [Diagram](diagrams/11-retention.svg)
- [Recompute evidence against frozen inputs](adr/12-verification.md) · [Source](diagrams/12-verification.dot) · [Diagram](diagrams/12-verification.svg)
