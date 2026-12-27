# Sign Cadence research preview

The wheel contains the review studio, CLI and a model for generated motion probes. The optional vision setup adds local pose, hand and face tracking. Use a separately approved private checkpoint or enter reviewed captions for real clips.

This preview includes generated training and replay evidence, a timed occlusion, corrected captions, English, Spanish and French speech and a mixed-language example. Speech requires a confirmed revision. The downloadable evidence contains no real signer footage.

## Preview 2

The original Linux evidence produced a confidence difference of 3 × 10⁻¹⁶ during macOS replay. The new verifier accepts absolute differences up to 10⁻¹² for confidence only. Labels, timestamps, corrections, hashes and all other fields still require exact agreement. It also checks the browser export and screenshot directly in the unpacked evidence.

## Open work

- G01 needs independent timed real captures and signer isolation checks.
- G02 needs held-out ASL training and blinded meaning review. The three-clip How2Sign exercise measured training behavior only.
- G03 needs pronunciation feedback and unsupported-sign coverage from fluent signers.
- G04 needs extended conversational sequences and consent withdrawal with real participants.
- G05 has eight generated tampering checks. Real referent and negation annotations remain open.
- G06 has a file and simulated-camera workflow. A physical camera and signer-led demonstration remain open.

This is an experimental lab outside clinical, legal and interpreter-grade use. See the README for installation and the source tag for verification commands.
