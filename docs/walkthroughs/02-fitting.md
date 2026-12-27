# Fit a private checkpoint

Prepare an approved local directory with one MP4 and one JSON annotation per recording. Review the [data contracts](../contracts.md) and [rights implementation](../../cadence/rights.py). Keep an external approval record for the canonical manifest digest. A split must be disjoint by signer, session, studio and content. Use one task per fit.

```sh
make vision
.venv/bin/cadence manifest private/plan.json --approved APPROVED_DIGEST
.venv/bin/cadence fit private/plan.json private .local/models private/fit17.json \
  --approved APPROVED_DIGEST --seed 17
```

The [trainer](../../cadence/private.py) checks approval, label hashes and the training vocabulary, then checks recording hashes before extracting features. It fits one [randomly initialized encoder](../../cadence/model.py) and a [phrase table](../../cadence/phrases.py) using the training partition. Scores are separate by partition. Repeat for seeds 43 and 109 with distinct file names.

For a continuous checkpoint, use the digest printed by fitting.

```sh
.venv/bin/cadence serve --models .local/models --checkpoint private/fit17.json --digest CHECKPOINT_DIGEST
```

Keep the checkpoint private. Its vocabulary and phrase counts may contain sensitive information. A model trained on data from a signer who withdraws must be retired and retrained from a newly approved plan.

The [blind review module](../../cadence/adjudication.py) accepts separately authorized local candidates. A coordinator assigns random handles and supplies clips only through a permissioned review channel. Collect two qualified independent assessments, resolve disagreements and report scripted and conversational groups independently. The example [test](../../tests/test_adjudication.py) uses simulated ratings.
