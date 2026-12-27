# Operators

## Input and budgets

The file input accepts a single H.264 or MPEG-4 video track in MP4, VP8 or VP9 in WebM, or the lab's lossless FFV1 Matroska fixtures. It reads at most 64 MiB, 3,600 frames and 120 seconds. Use upright, frontal video up to 1920 by 1080. Leave both hands and the face in view. The simulated camera test uses Chromium's fake device. No physical camera result is claimed.

Camera capture limits JPEG frames to 600,000 bytes and 1280 by 720. A single frame waits for its successor. Gaps over 400 ms interrupt the timeline. Sessions expire after 15 minutes of inactivity. The server is single-process on loopback, with up to four isolated page sessions. Run it only on a trusted local workstation.

Private training limits are 96 clips, 12,000 frames, 64 tokens per clip and 511 vocabulary items. It holds extracted features in memory. The approved clip and annotation hashes are checked before use. Reserve adequate CPU time. Stop with Ctrl+C before issuing a new run. Avoid reusing a previous output file or directory.

The project budget is 5 GB including caches. The Mac allocation cap is 400 GB. Review `du -sk .` and `df -kP .` before downloading research data. The repository uses a checkout-local uv cache unless overridden. The small research script streams bounded responses and never saves source clips. The vault and acceptance scripts check disk allocation before writing.

## Speech and latency

| Locale | macOS | Linux | Route exercised | Pronunciation |
|---|---|---|---|---|
| en-US | Samantha | en-us | Confirmed English correction | Pending |
| es-ES | Mónica | es | Confirmed Spanish correction | Pending |
| fr-FR | Thomas | fr-fr | Confirmed French correction | Pending |

The supplied speech routes use local `say` or `espeak-ng`. macOS measurements from one sample per language were 1.04, 0.79 and 0.83 seconds, respectively, including synthesis startup. Linux evidence carries its own measured times. These are sample durations, with no latency guarantee. The studio never plays audio automatically. Voice availability depends on the installed system. Use the native controls to mute or lower the volume.

## Failure and recovery

| Status | Operator action |
|---|---|
| `clock`, `decode`, `stream` | Check the source's video track and presentation timestamps. |
| `out-of-frame`, `missing-hand`, `occluded` | Review the highlighted interval and write a correction. |
| `no-authorized-model` | Enter reviewed text or load an approved private checkpoint. |
| `stale`, `unconfirmed` | Reopen the current draft, inspect it and confirm again. |
| `voice`, `audio` | Check the local voice installation. Export text alone if needed. |
| `rights`, `leakage`, `approval` | Reconcile source rights, identities and approved hashes before rerunning. |
| `exists` | Choose a new destination. Existing files are protected. |
| `session` | Reload the page. Unretained captures expire in memory. |
| `vault` | Check the record ID and passphrase. Encrypted data cannot be recovered without the passphrase. |

The studio does not validate the signer’s identity. Do not include names or sensitive details in exported captions. Real-world accuracy, pronunciation, signer diversity and deletion from external copies need independent evaluation.
