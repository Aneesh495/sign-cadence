# What the experiments measure

The [generated test corpus](../cadence/corpus.py) comprises two tasks. Each has 56 training clips, 14 development clips reserved for future selection, and 28 held-out clips. The IDs and partitions are frozen before fitting. Each clip is an artificial scene with two colored hand markers. These are neither recordings of people nor validated ASL signs. A synthetic signer ID identifies one generated clip. The studio and session keys are artificial.

## Generated motion

Train seeds 17, 43 and 109 for eight epochs, with 448 optimizer steps each. Each path uses the same video bytes and labels. The recurrent model sees a time window for alternate symbols. The centroid baseline uses timed examples plus the two adjacent idle observations. For the RGB model we average pixels into a 12 by 9 grid. The landmark path detects known colors and uses normalized coordinates and motion. The latter is a privileged signal in this environment.

The numbers below are from the local run after moving the shoulder markers above the hand layer. The release evidence contains per-clip reference and predicted sequences, timing, scores, loss traces and the source digest. Error counts include insertions, so they can exceed the reference length.

| Task | Path | Method | Edits / symbols | Matched boundary MAE (ms) | Retracted tokens |
|---|---|---|---:|---:|---:|
| Isolated | Landmark | Centroid | 13 / 28 | 22.68 | 0 |
| Isolated | Landmark | 17, 43, 109 | 0 / 28 each | 22.86 each | 0 |
| Isolated | RGB | Centroid | 74 / 28 | 124.17 | 54 |
| Isolated | RGB | 17 | 8 / 28 | 22.25 | 0 |
| Isolated | RGB | 43 | 2 / 28 | 24.62 | 0 |
| Isolated | RGB | 109 | 5 / 28 | 20.22 | 0 |
| Continuous | Landmark | Centroid | 32 / 102 | 44.71 | 0 |
| Continuous | Landmark | 17 | 0 / 102 | 43.48 | 0 |
| Continuous | Landmark | 43 | 0 / 102 | 40.05 | 0 |
| Continuous | Landmark | 109 | 0 / 102 | 45.10 | 0 |
| Continuous | RGB | Centroid | 281 / 102 | 253.35 | 195 |
| Continuous | RGB | 17 | 26 / 102 | 76.69 | 2 |
| Continuous | RGB | 43 | 25 / 102 | 87.41 | 3 |
| Continuous | RGB | 109 | 55 / 102 | 175.00 | 4 |

Earlier trials exposed a synthetic rendering bug. Both palms covered the shoulder reference dots for HELP. Before fixing this, the three continuous landmark seeds had six edits each. Adding a learned activity boundary cut their matched timing error from 163–165 ms to 77–78 ms. Moving the dots changed the generated inputs. These successive development runs share the same generator seeds. Treat the final table as a regression result, with no independent generalization claim.

The offline comparison decodes through missing frames. The live path resets at a missing observation, making a repeated negation visible on the harder [demo fixture](annotation.json). The extended run repeats 40 artificial clauses in 84.05 seconds. The grammar rejects the combined sequence. No audio is issued.

## Real continuous ASL

The [180-clip How2Sign study](continuous.md) evaluates a private model against 36 held-out parent videos. It made 202 edits on 201 reference words and matched no complete sentences. The separate diagnostic below used only training clips.

## Earlier three-clip diagnostic

[How2Sign](https://how2sign.github.io/) by Duarte, Palaskar, Ventura, Ghadiyaram, DeHaan, Torres and Giró-i-Nieto, CVPR 2021. Research only under [CC BY-NC 4.0](https://creativecommons.org/licenses/by-nc/4.0/). The [pinned mirror](https://huggingface.co/datasets/martinctl/how2sign-asl-clips/tree/cfe9b6482aa34d6f6bda1974a7b7cae822c16613) cuts frontal segments using realigned timestamps. We decoded three clips in memory, sampled every other frame for fitting, and lowercased and split English annotations on whitespace. We publish only counts, timing, hashes and loss. No recordings, sentences, landmarks or weights are included.

| Observation | Frames |
|---|---:|
| Before pose-guided cropping, face missing | 536 / 536 |
| After cropping, body, face and two hands visible | 333 / 536 |
| One missing hand | 98 / 536 |
| Both hands missing | 96 / 536 |
| Out of frame | 9 / 536 |

The [initial run](results/observed.json) used [the original full-frame detector](https://github.com/Aneesh495/sign-cadence/blob/9a2b5b5894de6a39de2e7ecee0bb1871473c4a1c/cadence/vision.py). The [retest](results/observed-crop.json) used [the pose crop](https://github.com/Aneesh495/sign-cadence/blob/1cb19a320fe1b8c2b7a9b6e206c3725b5c969088/cadence/vision.py). The [fitting run](results/fit-real.json) used [this script](https://github.com/Aneesh495/sign-cadence/blob/53c32412c70cd2367c1ba0c95d5377841796b548/research/fit.py) on macOS arm64. The two observation runs precede the addition of the metadata digest. Compare their manifests against the corresponding revisions.

The training vocabulary contains 36 distinct tokens across 47 target words. Each model received 90 optimizer steps. Training edits for seeds 17, 43 and 109 were 22, 37 and 44 on landmarks, and 41, 44 and 46 on RGB. The clips lack verified signer, session and studio separation. They all belong to one training partition. The results cannot establish translation accuracy. The [real-data manifest](how2sign.json) fixes all inputs.

```sh
make bootstrap vision
uv pip install pyarrow==22.0.0
.venv/bin/python -m research.observe .local/models .local/observed.json
.venv/bin/python -m research.fit .local/models .local/fit-real.json
```

## Isolated signs

The [PopSign study](popsign.md) measures six-sign recognition and false suggestions on unfamiliar recordings.

[ASL Citizen](https://www.microsoft.com/en-us/research/project/asl-citizen/) by Desai et al. has separate [Microsoft Research terms](https://www.microsoft.com/en-us/research/project/asl-citizen/dataset-license/). The private fitting path requires an explicitly approved isolated-task manifest. No ASL Citizen materials were used in these runs. A gloss classifier trained on isolated examples does not measure sentence translation.

## Timing

The recorded frame timings exclude decoding and feature extraction. They include sequence inference and beam search. The first frame is retained. The real-video observation script measures all three detector calls and coordinate processing, excluding initialization and network transfer. The speech receipt measures local synthesis per cue, including process startup and file IO. No percentile claim is made from the three-clip diagnostic.
