# Replay a published preview

Use the [release page](https://github.com/Aneesh495/sign-cadence/releases) to obtain the wheel, requirements, evidence archive, notes and SHA256SUMS together. In their directory run `shasum -a 256 -c SHA256SUMS` on macOS or `sha256sum -c SHA256SUMS` on Linux.

```sh
uv venv --python 3.12
uv pip sync --require-hashes requirements.txt
uv pip install --no-deps sign_cadence-*.whl
.venv/bin/cadence demo test.mkv
.venv/bin/cadence inspect --probe test.mkv
```

The [release builder](../../scripts/release.py) performs an independent wheel install and tests a missing-consent response. To replay training evidence use a clean checkout of the tag, then extract the evidence archive into a new directory. Move the packaged browser capture and verification summary outside the replay input directory first.

```sh
git clone --branch v0.1.0-preview.1 https://github.com/Aneesh495/sign-cadence.git
cd sign-cadence
make bootstrap test
mkdir -p .local/replay
unzip ../evidence.zip -d .local/replay
mv .local/replay/verification.json .local/replay/browser.zip .local/replay/studio.png .local/
make verify OUT=.local/replay
```

The [verifier](../../cadence/verify.py) binds the git commit and tracked input hashes, regenerates clips and evaluates each checkpoint. The [controls](../../cadence/controls.py) rehash altered records before checking their semantic constraints. A clean replay does not certify human translation quality.

To reproduce a new run use `make acceptance verify OUT=.local/new-run`. Use the same toolchain and platform for byte-level comparisons. Timing, local voice output and floating-point training may vary.
