# Sign Cadence research preview

The wheel contains the review studio, CLI, a six-sign ASL recognizer trained on PopSign and a model for generated motion probes. The optional vision setup adds local pose, hand and face tracking. Use a separately approved private checkpoint or enter reviewed captions for real clips.

This preview includes generated training and replay evidence, a timed occlusion, corrected captions, English, Spanish and French speech and a mixed-language example. Speech requires a confirmed revision. The downloadable evidence contains no real signer footage.

## Real ASL review

Select single-sign recognition after installing the vision dependencies. The model covers hello, yes, no, drink, sleep and thank you. On 136 known-sign clips from eight held-out participants the expanded model gave 74 correct suggestions and abstained on 62. It mislabeled two of 43 unfamiliar clips. The original model had 92 correct suggestions and six false suggestions on those recordings. The studio keeps an empty draft until human review. The [study](https://github.com/Aneesh495/sign-cadence/blob/v0.3.0-preview.1/research/popsign.md) includes training traces and clip-level evidence. PopSign ASL v1.0 by Georgia Tech and Deaf Professional Arts Network is licensed under [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/).

The final test used 121 new recordings from the official test partition. Of 60 known clips, the expanded model gave 33 correct suggestions and abstained on 27. It mislabeled 8 of 61 unfamiliar clips, including all seven “cut” clips as “no.” The original model gave 42 correct suggestions, one wrong known-sign suggestion and 18 false suggestions on unfamiliar clips.

The earlier test of the original model found 26 correct suggestions on 41 known clips and 19 false suggestions on 47 unfamiliar clips. The [camera replay](https://github.com/Aneesh495/sign-cadence/blob/v0.3.0-preview.1/research/results/wide/camera.json) fed eight recorded videos to the camera adapter. Each run tested interruption, encrypted retention and deletion. All stayed unconfirmed and silent. The browser suggested hello and no and abstained on water. In a separate trial the reviewer corrected a masked recording, and only the confirmed revision produced audio.

## Continuous ASL

The [How2Sign study](https://github.com/Aneesh495/sign-cadence/blob/v0.3.0-preview.1/research/continuous.md) tested a private CTC ensemble on 36 held-out parent videos. It matched one of 201 words and zero sentences, with 202 word edits. The wheel includes the decoder. The research checkpoint stays private under the noncommercial study policy. Six real file trials and one browser trial kept speech locked.

## Replay portability

The original Linux evidence produced a confidence difference of 3 × 10⁻¹⁶ during macOS replay. The new verifier accepts absolute differences up to 10⁻¹² for confidence only. Labels, timestamps, corrections, hashes and all other fields still require exact agreement. It also checks the browser export and screenshot directly in the unpacked evidence.

## Open work

- G01 needs independent timed real captures and signer isolation checks.
- G02 needs usable continuous ASL accuracy, independent signer and studio splits, ASL Citizen evaluation, blinded meaning review and field calibration.
- G03 needs pronunciation feedback and unsupported-sign coverage from fluent signers.
- G04 needs extended conversational sequences and consent withdrawal with real participants.
- G05 has eight generated tampering checks. Real referent and negation annotations remain open.
- G06 has real ASL file review, recorded camera input and a simulated browser camera. A physical camera and signer-led correction demonstration remain open.

This is an experimental lab outside clinical, legal and interpreter-grade use. See the README for installation and the source tag for verification commands.
