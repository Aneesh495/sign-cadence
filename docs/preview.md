# Sign Cadence research preview

The wheel contains the review studio, CLI, a six-sign ASL recognizer trained on PopSign and a model for generated motion probes. The optional vision setup adds local pose, hand and face tracking. Use a separately approved private checkpoint or enter reviewed captions for real clips.

This preview includes generated training and replay evidence, a timed occlusion, corrected captions, English, Spanish and French speech and a mixed-language example. Speech requires a confirmed revision. The downloadable evidence contains no real signer footage.

## Real ASL review

Select single-sign recognition after installing the vision dependencies. The model covers hello, yes, no, drink, sleep and thank you. On 136 known-sign clips from eight held-out participants it suggested 92 correct labels and abstained on 44. It mislabeled six of 43 unfamiliar signs. The studio keeps an empty draft until human review. The [study](https://github.com/Aneesh495/sign-cadence/blob/v0.2.0-preview.1/research/popsign.md) includes training traces and clip-level evidence. PopSign ASL v1.0 by Georgia Tech and Deaf Professional Arts Network is licensed under [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/).

## Replay portability

The original Linux evidence produced a confidence difference of 3 × 10⁻¹⁶ during macOS replay. The new verifier accepts absolute differences up to 10⁻¹² for confidence only. Labels, timestamps, corrections, hashes and all other fields still require exact agreement. It also checks the browser export and screenshot directly in the unpacked evidence.

## Open work

- G01 needs independent timed real captures and signer isolation checks.
- G02 now has held-out isolated-sign results. Continuous ASL, ASL Citizen, blinded meaning review and field calibration remain open. The three-clip How2Sign exercise measured training behavior only.
- G03 needs pronunciation feedback and unsupported-sign coverage from fluent signers.
- G04 needs extended conversational sequences and consent withdrawal with real participants.
- G05 has eight generated tampering checks. Real referent and negation annotations remain open.
- G06 has real ASL file review and a simulated-camera workflow. A physical camera and signer-led correction demonstration remain open.

This is an experimental lab outside clinical, legal and interpreter-grade use. See the README for installation and the source tag for verification commands.
