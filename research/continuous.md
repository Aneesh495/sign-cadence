# Continuous ASL video experiment

[How2Sign](https://how2sign.github.io/) by Duarte et al., CVPR 2021, [CC BY-NC 4.0](https://creativecommons.org/licenses/by-nc/4.0/). This noncommercial experiment uses a [pinned mirror](https://huggingface.co/datasets/martinctl/how2sign-asl-clips/tree/cfe9b6482aa34d6f6bda1974a7b7cae822c16613). The public artifacts contain hashes, aggregate results, times and counts. Keep the private cache and checkpoint out of the repository. The wheel includes the decoder.

## Data and training

The [collector](continuous_data.py) verifies the annotation table hash. It selects one 1–4 second frontal segment with 2–7 English words from each parent video. A hash of the parent determines the order before frame extraction. The [manifest](results/continuous/manifest.json) records 120 training, 24 development and 36 held-out clips from distinct parents in the provider's training split. Multiple parents can share a signer, room or session. This is an internal experiment on short segments.

The pose, face and hand tasks sampled 3,244 frames at intervals of at least 85 ms. There were 1,804 clear frames, 988 missing a hand, 247 out of frame, 203 occluded and 2 with multiple people. The [decoder](../cadence/continuous.py) tracks position and velocity only across consecutive observations of each visible body part. The [fit](continuous_fit.py) trains three recurrent CTC models from random initialization for 2,640 updates each. The vocabulary uses the 96 most frequent training words and an unknown token. Development word edits select the blank bias. The ensemble averages logits before decoding.

## Held-out performance

The [report](results/continuous/report.json) contains all counts, per-clip model spans, confidence, hypothesis hashes and edit operations. There were 97 out-of-vocabulary reference words among 201. The English sentences are translations, with no word-level timing labels. Model spans indicate where the decoder emitted a hypothesis.

| Method | Word edits / 201 |
|---|---:|
| Empty output | 201 |
| Most frequent training word | 196 |
| Nearest training clip | 222 |
| Seed 17 | 203 |
| Seed 43 | 207 |
| Seed 109 | 200 |
| Ensemble | 202 |

The ensemble matched **one word** and **zero complete sentences**. The word error rate was 100.5%. Insertions can push this above 100%. The decoder emitted 151 updates and retracted 29 tokens. The frequency baseline beat the ensemble. These results rule out using this checkpoint for unattended captions.

The [integration trial](results/continuous/demo.json) checked six held-out videos against the benchmark through the file path. One also went through the browser. All seven observations stayed uncertain, with an empty draft and speech locked. The decoder is useful for inspecting failures and testing review behavior.

## Reproduce privately

After `make bootstrap vision`, install PyArrow and collect the pinned segments. Use a new output folder for each fit. The collection command resumes interrupted downloads.

```sh
uv pip install pyarrow==22.0.0
mkdir -p .local
.venv/bin/python -m research.continuous_data .local/segments .local/models
.venv/bin/python -m research.continuous_fit .local/segments .local/ctc
.venv/bin/python -m research.continuous_verify --directory .local/ctc --cache .local/segments --weights .local/ctc/checkpoint.json
```

Use the checkpoint SHA-256 printed by the fit for the next command. The program checks it before loading. Use an authorized recording for research.

```sh
.venv/bin/cadence inspect clip.mp4 --consent --models .local/models \
  --checkpoint .local/ctc/checkpoint.json --digest "$CHECKPOINT_SHA256"
```

The local server accepts the same `--models`, `--checkpoint` and `--digest` flags. Use the English locale and leave single-sign recognition unchecked. The [verifier](continuous_verify.py) tests the public counts and rejects changes to the license, parent split, timing, errors and training trace. Cache mode also replays the three networks and ensemble. Exact features can vary across machines.
