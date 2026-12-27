# Data contracts

All persisted JSON uses UTF-8, sorted keys, compact separators, finite values and unique object keys. The SHA-256 of the canonical bytes identifies a manifest. File digests use exact bytes. All clocks are integer milliseconds relative to the first decoded video PTS. Intervals include the start and exclude the end.

## Private plan

```json
{
  "version": 1,
  "clips": [{
    "id": "clip01",
    "source": "local",
    "license": "direct-consent",
    "use": "private",
    "permission": "approved",
    "task": "continuous",
    "profile": "fluent",
    "split": "train",
    "signer": "subject-17",
    "session": "session-9",
    "studio": "room-b",
    "content": "story-2",
    "video": "<64 lowercase hex characters>",
    "annotation": "<64 lowercase hex characters>"
  }]
}
```

Use anonymous, consistent group IDs across runs. Each of the four group keys must be exclusive to one partition. A studio shared by train and test invalidates the plan. This check depends on accurate declarations. The operator must reconcile aliases and duplicate recordings before approval. Use `train`, `dev` or `test`. Allowed profiles are `beginner`, `fluent` and `unspecified`. Generated probes have their own policy.

| Source | License field | Task | Use |
|---|---|---|---|
| local | direct-consent | isolated or continuous | private |
| how2sign | CC-BY-NC-4.0 | continuous | research |
| asl-citizen | MSR-ASL-Citizen | isolated | research |
| probe | synthetic-v1 | isolated or continuous | public |

Record the rights decision separately. A digest binds an operator decision to bytes. It cannot authenticate consent or qualification. Treat all private checkpoints as sensitive.

## Labels

For `clip01.mp4` use `clip01.json`. Each token is one annotated symbol. An untimed token has two null bounds. A continuous example may supply reviewed target sentences keyed by locale. Phrase mappings are learned only from training rows. Unknown test vocabulary is a hard error during fitting.

```json
{"version":1,"tokens":[{"text":"X","start":100,"end":550},{"text":"Y","start":null,"end":null}],"targets":{"en-US":"I need help."}}
```

## Review and release

A review digest commits to the source hash, revision number and ordered cues. Each cue has `start`, `end`, `locale` and `text`. Confirmation repeats the digest. An edit clears all earlier approvals and audio. The [export](../cadence/export.py) is one ZIP with captions, review state, optional WAV and a member hash manifest. The review carries the original hypothesis and correction. Do not put identities in captions.

Receipt parts bind the expanded text, engine, voice, sample count, PCM digest and duration to the confirmed revision. The packaged PCM uses mono signed 16-bit samples at 22,050 Hz. Mixed-language cues have 100 ms of silence between utterances. Audio is concatenated in cue order and does not follow video timing.

The [verifier](../cadence/verify.py) checks generated evidence against a clean checkout of its exact source revision. SHA-256 detects changes relative to a known digest. It does not independently attest human meaning or the speaker's intent.
