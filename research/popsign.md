# Real ASL single-sign study

[PopSign ASL v1.0](https://signdata.cc.gatech.edu/view/datasets/popsign_v1_0/index.html), Starner et al., Georgia Institute of Technology and Deaf Professional Arts Network. [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). The dataset card describes consent for public recordings and the intended isolated-sign use. This study samples the game category and derives new model parameters. It publishes no video, raw landmarks or participant names. The model is for single signs in short clips.

## Collection and holdout

The [extractor](pop_extract.py) reads 18 MB aligned ranges from the official [archives](https://signdata.cc.gatech.edu/view/guides/downloading_popsign/index.html). It checks tar headers, retains only complete MP4 members and uses the participant suffix to group recordings. The [manifest](results/popsign/manifest.json) pins the exact byte offsets, lengths, reference classes, SHA-256 digests and anonymous group numbers. Cross-split collisions and duplicate video bytes fail the run. Groups identify declared participants, not verified real-world identities. Separate studio metadata is unavailable. This is a subset chosen by archive position, with possible sampling bias.

The target signs are hello, yes, no, drink, sleep and thank you. The negative training examples are dad, book, hungry and please. Cat and mom are additional unfamiliar validation examples. Milk and water are held out until testing. The `other` category pools the four negative training classes. The validation rule penalizes a wrong suggestion three times as much as a missed correct suggestion. It searches confidence cutoffs from 0.75 to 0.99 and class gaps from 0.1 to 0.4. It never fits on the test partition.

## Features

The [video decoder](../cadence/video.py) downsizes phone clips to a 640-pixel long edge. The first frame and subsequent samples at least 85 ms apart pass through pose, hand and face tasks. A wrist-height and detection rule selects one hand. The [descriptor](../cadence/isolated.py) mirrors horizontal coordinates, normalizes by palm scale, and summarizes fingertip positions, reach, spread and movement. A missing second hand is common in this setting. Less than two observed primary-hand frames, poor framing, gaps, multiple people and excessive duration can all cause abstention.

The [classifier](../cadence/classifier.py) averages three random-init networks, each with 48 hidden units and 110 epochs. The comparison baseline uses nearest class centroids on standardized features. This design recognizes a small number of isolated signs. It does not infer sentence structure. An unrecognized sign may still resemble a supported class, so every output remains unconfirmed.

## Original model on held-out recordings

We sampled 486 videos across 45 participants. The training split had 29 participants, validation eight and test eight. From 204 training clips, 201 had sufficient usable observations. Each seed made 990 optimizer updates. The validation set selected a minimum score of 0.80 and a margin of 0.40. The test set included 136 in-vocabulary clips and 43 clips of unfamiliar signs.

| Model | Correct top class, known clips | Correct suggestions / issued, known clips | Wrong suggestions, unfamiliar clips |
|---|---:|---:|---:|
| Seed 17 | 111 / 136 | 93 / 93 | 7 / 43 |
| Seed 43 | 111 / 136 | 91 / 91 | 4 / 43 |
| Seed 109 | 109 / 136 | 91 / 91 | 7 / 43 |
| Ensemble | 111 / 136 | 92 / 92 | 6 / 43 |
| Centroid | 95 / 136 | 0 / 0 | 0 / 43 |

The ensemble's raw top-class accuracy was 81.6% on the six known signs. After rejection it supplied a correct suggestion on 67.6% of known clips. Across both groups, 92 of 98 suggestions were correct. Five milk clips and one water clip were mislabeled. The centroid comparison uses the same cutoff, which it never reached. Its top-class count is the useful comparison.

The [CLI trial](results/popsign/demo.json) read the first held-out recording for each of the eight signs. It suggested hello, no, sleep and thank you correctly. It abstained on yes, drink, milk and water. The [browser trial](results/popsign/browser.json) displayed hello and no, then withheld a reading for water. No automatic speech was issued. These trials use the same holdout as the benchmark. They check integration, not a second independent test population.

## Fresh recordings and camera replay

The [shape and motion comparison](results/comparison/development.json) retained the original shape features on validation. Shape gave 52 correct suggestions, one wrong known-sign suggestion and two unfamiliar suggestions. Motion gave 43 correct suggestions and one unfamiliar suggestion. The selected weights matched the original SHA-256. Re-extracting all 486 recordings reproduced every feature hash and held-out score.

The [second sample](results/comparison/fresh-report.json) came from new ranges in the official test archives. Eight recordings appeared twice because two dog ranges overlapped. The [manifest](results/comparison/fresh-manifest.json) records those repeats and counts each video once. Of 88 distinct clips, 41 contained known signs and 47 contained dog, happy, bye, food, where or go. All 26 known-sign suggestions were correct. The model mislabeled 19 unfamiliar clips, including six food clips as sleep. This exposes a failure mode even at high scores.

The [camera replay](results/comparison/camera.json) converted eight original held-out recordings to timed JPEGs. The [adapter](video_replay.py) rejected a frame while paused, resumed, kept the result unconfirmed, encrypted the review, reopened it and deleted it for each recording. It suggested four correct labels and abstained four times. This exercise used the original model and recorded input.

## Expanded training

A [frozen plan](pop_wide.py) added 59 training recordings of 14 unfamiliar signs and 37 validation recordings of eight other unfamiliar signs. The new examples came from the official train and validation archives. Both encoders used the same 259 usable training examples. The [development study](results/wide/development.json) scored each correct suggestion at +1 and each wrong suggestion at −3.

| Model | Correct suggestions / 82 known | Wrong known suggestions | False suggestions / 58 unfamiliar | Score |
|---|---:|---:|---:|---:|
| Original | 52 | 1 | 12 | 13 |
| Expanded shape | 40 | 0 | 4 | 28 |
| Expanded motion | 21 | 0 | 1 | 18 |

The expanded shape model won with a 0.90 threshold and 0.40 class gap. The [weight digest and development choice](https://github.com/Aneesh495/sign-cadence/commit/82dfcfd8dd603f2a7be83a5ec98db23e2f52b98c) were committed before fetching the final test ranges. On the [original holdout](results/wide/retrospective.json) it suggested 74 correct labels out of 136 known clips and mislabeled 2 of 43 unfamiliar clips. The original model had 92 correct suggestions and six false suggestions on the same recordings. The new model abstains more often.

### Final test on new recordings

The [audit manifest](results/wide/audit-manifest.json) records 122 sampled videos and excludes one previously evaluated thank you recording. The 121 remaining clips came from eight participant groups in the official test partition. These are fresh videos from the same test population. The [paired results](results/wide/audit.json) include every prediction and abstention.

| Model | Correct suggestions / 60 known | Incorrect known suggestions | False suggestions / 61 unfamiliar | Abstentions across all 121 |
|---|---:|---:|---:|---:|
| Original | 42 | 1 | 18 | 60 |
| Expanded | 33 | 0 | 8 | 80 |

The expanded model issued 41 suggestions, 33 of them correct. Its false suggestion rate on unfamiliar signs fell from 29.5% to 13.1%. Known-sign coverage fell from 71.7% to 55%. All seven cut clips were mislabeled as no. One sad clip was mislabeled as thank you. The review step is essential even at the higher threshold.

The [CLI](results/wide/demo.json), [browser](results/wide/browser.json), [camera adapter](results/wide/camera.json) and [controlled correction](results/wide/correction.json) repeated the integration trials with the new weights. The CLI and camera both suggested hello, no, sleep and thank you. Both abstained on yes, drink, milk and water. The browser displayed hello and no and abstained on water. The masked hello recording produced no suggestion. Speech followed a manual correction and confirmation.

## Controlled correction

The [operator trial](pop_correction.py) masked a real held-out hello recording from 650 to 1,050 ms. The sampled visibility track marked 702 to 1,103 ms as out of frame. The recognizer abstained because it had insufficient hand detail. The operator supplied the known reference “Hello.” as a correction. The CLI rejected the stale revision, then generated 11,960 PCM samples for the confirmed revision using macOS Samantha. The [redacted trace](results/popsign/correction.json) includes the source and modified video hashes, timed issues and receipt. The operator used the dataset reference. This was a controlled masking exercise, with no live signer or independent linguistic adjudication.

## Reproduce

```sh
make bootstrap vision verify-real
mkdir -p .local/pop
.venv/bin/python -m research.pop_extract .local/models .local/pop
.venv/bin/python -m research.pop_fit .local/pop .local/pop-run
.venv/bin/python -m research.pop_verify --cache .local/pop
```

The extraction requests up to 3.38 GB of archive ranges before retries. It holds video in memory and caches private landmark arrays for replay. Keep these arrays outside the repository and remove them after the study. The fixed inputs are described in [the manifest](results/popsign/manifest.json). Detector outputs can differ across hardware and runtimes. The verifier checks exact feature hashes in cache mode, and separately checks counts, coverage and model identity without the cache.

The current [CLI demonstration](pop_demo.py) and [browser test](pop_browser.py) target the expanded model. The original integration trials are archived under `results/popsign/`.

For the comparison, reacquire the original clips and fit on verified features. The expanded study uses 78 additional 18 MB ranges across the three partitions. Use separate private folders and run the audit after freezing the weights.

```sh
.venv/bin/python -m research.pop_replay .local/models .local/replay
.venv/bin/python -m research.pop_motion .local/replay .local/selected
.venv/bin/python -m research.pop_motion .local/replay .local/selected --test
.venv/bin/python -m research.pop_extra .local/models .local/extra
.venv/bin/python -m research.pop_compare .local/extra .local/selected .local/fresh
.venv/bin/python -m research.pop_wide .local/models .local/blocks train
.venv/bin/python -m research.pop_wide .local/models .local/blocks val
.venv/bin/python -m research.pop_wide_fit .local/replay .local/blocks .local/expanded
.venv/bin/python -m research.pop_wide .local/models .local/blocks test
.venv/bin/python -m research.pop_wide_fit .local/replay .local/blocks .local/expanded --audit
make verify-real
```

The [audit](pop_wide_verify.py) checks the frozen development choice, clip IDs, class coverage, range counts, group separation, model hash and per-clip suggestions. It uses the published study files. To reproduce predictions, compare the local result files and model hashes with the [published records](results/wide/).
