# Correct an interrupted caption

The [generated fixture](../../cadence/fixture.py) has 40 frames. A hand disappears between 890 and 1,040 ms. The [stream](../../cadence/stream.py) resets, retaining separate NOT spans on the two sides. The [review object](../../cadence/review.py) starts with an empty draft.

```sh
.venv/bin/cadence demo example.mkv
printf '%s\n' '[{"start":0,"end":2000,"text":"They do not need help.","locale":"en-US"}]' > cues.json
.venv/bin/cadence inspect --probe example.mkv --cues cues.json
```

Read the clip, the provisional spans and your own draft. Copy the returned `digest` after reviewing the exact wording. Replace the placeholder in the next command.

```sh
.venv/bin/cadence inspect --probe example.mkv --cues cues.json \
  --confirm REVIEWED_DIGEST --speech --export reviewed.zip
unzip -p reviewed.zip captions.vtt
```

Changing the text after copying the digest rejects this command. The [speech renderer](../../cadence/speech.py) expands supported symbols, validates the waveform and records a receipt. Use separate nonoverlapping cues and explicit locales for a language switch. Omit `--speech` for text only. The [WebVTT writer](../../cadence/captions.py) escapes markup in the caption payload.

For a real video substitute `--consent --models .local/models` for `--probe`. Ensure the recording and all requested uses have permission. The CLI produces no output bundle until confirmation.
