# Real ASL single-sign study

[PopSign ASL v1.0](https://signdata.cc.gatech.edu/view/datasets/popsign_v1_0/index.html), Starner et al., Georgia Institute of Technology and Deaf Professional Arts Network. [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). The dataset card describes consent for public recordings and the intended isolated-sign use. This study samples the game category and derives new model parameters. It publishes no video, raw landmarks or participant names. The model is for single signs in short clips.

## Collection and holdout

The [extractor](pop_extract.py) reads 18 MB aligned ranges from the official [archives](https://signdata.cc.gatech.edu/view/guides/downloading_popsign/index.html). It checks tar headers, retains only complete MP4 members and uses the participant suffix to group recordings. The [manifest](results/popsign/manifest.json) pins the exact byte offsets, lengths, reference classes, SHA-256 digests and anonymous group numbers. Cross-split collisions and duplicate video bytes fail the run. Groups identify declared participants, not verified real-world identities. Separate studio metadata is unavailable. This is a subset chosen by archive position, with possible sampling bias.

The target signs are hello, yes, no, drink, sleep and thank you. The negative training examples are dad, book, hungry and please. Cat and mom are additional unfamiliar validation examples. Milk and water are held out until testing. The `other` category pools the four negative training classes. The validation rule penalizes a wrong suggestion three times as much as a missed correct suggestion. It searches confidence cutoffs from 0.75 to 0.99 and class gaps from 0.1 to 0.4. It never fits on the test partition.

## Features

The [video decoder](../cadence/video.py) downsizes phone clips to a 640-pixel long edge. The first frame and subsequent samples at least 85 ms apart pass through pose, hand and face tasks. A wrist-height and detection rule selects one hand. The [descriptor](../cadence/isolated.py) mirrors horizontal coordinates, normalizes by palm scale, and summarizes fingertip positions, reach, spread and movement. A missing second hand is common in this setting. Less than two observed primary-hand frames, poor framing, gaps, multiple people and excessive duration can all cause abstention.

The [classifier](../cadence/classifier.py) averages three random-init networks, each with 48 hidden units and 110 epochs. The comparison baseline uses nearest class centroids on standardized features. This design recognizes a small number of isolated signs. It does not infer sentence structure. An unrecognized sign may still resemble a supported class, so every output remains unconfirmed.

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
