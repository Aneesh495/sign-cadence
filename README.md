# Sign Cadence

A local research lab for ASL video, timed captions and speech. The studio shows each tentative reading beside its source interval. A person can pause, correct a caption, confirm that revision and then request speech.

**Research preview.** The studio includes a real ASL recognizer for six isolated signs. It also has a generated motion sample for testing interruptions. For continuous video, use a separately trained private checkpoint or enter reviewed captions. Real-video predictions always require correction and confirmation. No clinical, legal or interpreter-grade validation.

![A generated occlusion, the interrupted hypothesis and a reviewed caption](docs/images/studio.png)

## Start locally

Use Python 3.12 and [uv](https://docs.astral.sh/uv/). The tested local tools were Python 3.12.14, uv 0.12.17 and Google Chrome on macOS arm64. Linux CI uses Chromium. Speech uses installed macOS voices or `espeak-ng` on Linux.

```sh
git clone https://github.com/Aneesh495/sign-cadence.git
cd sign-cadence
make bootstrap test
make demo
```

Open [the local studio](http://127.0.0.1:8765). Select **Run sample** and click the striped interval. Review the interrupted hypothesis. Type “They do not need help.”, save the revision and confirm it. Generate speech, play it with the audio controls or download the ZIP. The sample is a generated clock and visibility test.

For file and camera capture, stop the demo with Ctrl+C and run:

```sh
make vision
.venv/bin/cadence serve --models .local/models
```

The optional setup downloads three hash-pinned MediaPipe tasks. For a short video, open a file or camera, select **Identify one ASL sign** and confirm recording permission. Use one sign per clip, up to 5.5 seconds. The supported vocabulary is **hello, yes, no, drink, sleep and thank you**. Inference runs locally. The studio asks about review, speech, export and encrypted retention separately. The camera uses video only. For a local private checkpoint use `--checkpoint PATH --digest SHA256`. See [private fitting](docs/walkthroughs/02-fitting.md) before training.

## CLI

```sh
.venv/bin/cadence demo example.mkv
.venv/bin/cadence inspect example.mkv --probe
```

The default output includes partial hypotheses, uncertainty, timed spans and the revision digest. The [correction walkthrough](docs/walkthroughs/01-review.md) shows how to confirm and export. Never use `--probe` for human footage.

For a single real sign after installing the vision tasks:

```sh
.venv/bin/cadence inspect clip.mp4 --models .local/models --consent --isolated
```

The result shows an experimental gloss or an abstention. The model score is a relative score over seven classes including “other”. The review starts with an empty caption, even when the model suggests a gloss. The `isolated_model` field identifies the weights by SHA-256.

## What was measured

On **121 new PopSign recordings** from the held-out partition, the expanded model gave 33 correct suggestions and abstained on 27 of 60 known-sign clips. It mislabeled 8 of 61 unfamiliar clips, including all seven “cut” recordings as “no.” The original model gave 42 correct suggestions, one wrong known-sign suggestion and 18 false suggestions on unfamiliar clips. See [the real-footage study](research/popsign.md) and run `make verify-real` to audit the evidence.

The synthetic continuous landmark runs had zero symbol edits across 102 held-out symbols per seed, with 40–45 ms mean absolute matched boundary error. The same RGB runs had 26, 25 and 55 edits. The live decoder resets on occlusion and repeats a negation in the demonstration. This is why it withholds a complete caption.

The [continuous How2Sign experiment](research/continuous.md) used 36 held-out parent videos. The ensemble matched one of 201 words and zero sentences. Its 202 word edits exceeded the 201 edits from empty output. The decoder is available for private research and review. The study has no verified signer separation.

The [speech matrix](docs/operations.md) covers English, Spanish and French with local voices. Human pronunciation feedback is pending. The browser camera uses a simulated device. Eight real PopSign recordings also passed through the camera adapter with pause, resume and encrypted deletion. The [preview notes](docs/preview.md) list all open gates.

## Reproduce

```sh
make test
make acceptance verify
```

Use a clean checkout and a new output path for each run. The verifier reconstructs generated examples, replays 16 experiments, checks the independent timing fixture and confirms audio receipts. The controls alter evidence and regenerate hashes before attempting verification. For the published evidence, use the exact release tag and [replay instructions](docs/walkthroughs/04-replay.md).

- [Architecture and decisions](docs/architecture.md)
- [Data contracts and rights policy](docs/contracts.md)
- [Review and correction](docs/walkthroughs/01-review.md)
- [Private training and evaluation](docs/walkthroughs/02-fitting.md)
- [Consent, retention and deletion](docs/walkthroughs/03-retention.md)
- [Replay and release](docs/walkthroughs/04-replay.md)
- [Operations and recovery](docs/operations.md)
