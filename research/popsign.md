# Real ASL single-sign study

[PopSign ASL v1.0](https://signdata.cc.gatech.edu/view/datasets/popsign_v1_0/index.html), Starner et al., Georgia Institute of Technology and Deaf Professional Arts Network. [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). The dataset card describes consent for public recordings and the intended isolated-sign use. This study samples the game category and derives new model parameters. It publishes no video, raw landmarks or participant names. The model is for single signs in short clips.

## Collection and holdout

The [extractor](pop_extract.py) reads 18 MB aligned ranges from the official [archives](https://signdata.cc.gatech.edu/view/guides/downloading_popsign/index.html). It checks tar headers, retains only complete MP4 members and uses the participant suffix to group recordings. The [manifest](results/popsign/manifest.json) pins the exact byte offsets, lengths, reference classes, SHA-256 digests and anonymous group numbers. Cross-split collisions and duplicate video bytes fail the run. Groups identify declared participants, not verified real-world identities. Separate studio metadata is unavailable. This is a subset chosen by archive position, with possible sampling bias.

The target signs are hello, yes, no, drink, sleep and thank you. The negative training examples are dad, book, hungry and please. Cat and mom are additional unfamiliar validation examples. Milk and water are held out until testing. The `other` category pools the four negative training classes. The validation rule penalizes a wrong suggestion three times as much as a missed correct suggestion. It searches confidence cutoffs from 0.75 to 0.99 and class gaps from 0.1 to 0.4. It never fits on the test partition.

## Features

The [video decoder](../cadence/video.py) downsizes phone clips to a 640-pixel long edge. The first frame and subsequent samples at least 85 ms apart pass through pose, hand and face tasks. A wrist-height and detection rule selects one hand. The [descriptor](../cadence/isolated.py) mirrors horizontal coordinates, normalizes by palm scale, and summarizes fingertip positions, reach, spread and movement. A missing second hand is common in this setting. Less than two observed primary-hand frames, poor framing, gaps, multiple people and excessive duration can all cause abstention.

The [classifier](../cadence/classifier.py) averages three random-init networks, each with 48 hidden units and 110 epochs. The comparison baseline uses nearest class centroids on standardized features. This design recognizes a small number of isolated signs. It does not infer sentence structure. An unrecognized sign may still resemble a supported class, so every output remains unconfirmed.

## Held-out results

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

The [CLI demonstration](pop_demo.py) and [browser test](pop_browser.py) read individual held-out ranges, check the original hashes and inspect the result. Both test that uncertain outputs remain silent. They do not require access to a physical camera.
