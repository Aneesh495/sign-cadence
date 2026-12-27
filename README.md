# Sign Cadence

A local lab for studying ASL video, caption revision and the decision to speak. The first vertical slice decodes a synthetic movement probe with variable frame timing and an occlusion. It emits a WebVTT track of provisional probe labels. This is a research tool. The generated movements have no ASL meaning.

Use Python 3.12 and uv. Run `make bootstrap test demo` in a clean checkout. The demo writes `probe.mkv` and `probe.vtt` once. Use `python -m cadence.cli inspect probe.mkv` in the environment to inspect intervals.

The probe models a single frontal scene. Its hand colors make geometry observable. It cannot interpret real signers.
