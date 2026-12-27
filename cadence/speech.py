"""Render local speech privately and publish only complete, checked PCM."""

from io import BytesIO
import platform
import shutil
import subprocess
from pathlib import Path
from tempfile import TemporaryDirectory
from time import perf_counter_ns
import wave
import numpy as np
from .errors import require, Fault
from .language import expand
from .io import sha, read

MAC = {"en-US": "Samantha", "es-ES": "Mónica", "fr-FR": "Thomas"}
LINUX = {"en-US": "en-us", "es-ES": "es", "fr-FR": "fr-fr"}
MAX_WAVE = 16 * 1024**2


def render(text, locale):
    if platform.system() == "Darwin":
        voice = MAC[locale]
        with TemporaryDirectory(prefix="cadence-") as directory:
            path = Path(directory) / "speech.wav"
            args = [
                "/usr/bin/say",
                "-v",
                voice,
                "--data-format=LEI16@22050",
                "-o",
                str(path),
                "-f",
                "-",
            ]
            subprocess.run(
                args,
                input=text.encode(),
                timeout=20,
                check=True,
                stdout=subprocess.DEVNULL,
                stderr=subprocess.DEVNULL,
            )
            return "say", voice, read(path, MAX_WAVE)
    engine = shutil.which("espeak-ng")
    require(engine, "voice", "Install espeak-ng or use macOS voices.")
    voice = LINUX[locale]
    with TemporaryDirectory(prefix="cadence-") as directory:
        path = Path(directory) / "speech.wav"
        subprocess.run(
            [engine, "--stdin", "-w", str(path), "-v", voice],
            input=text.encode(),
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
            timeout=20,
            check=True,
        )
        return "espeak-ng", voice, read(path, MAX_WAVE)


def pcm(data):
    require(44 < len(data) <= MAX_WAVE, "audio", "Speech output size invalid.")
    try:
        with wave.open(BytesIO(data), "rb") as src:
            require(
                src.getnchannels() == 1 and src.getsampwidth() == 2 and src.getframerate() == 22050,
                "audio",
                "Expected 22.05 kHz mono PCM.",
            )
            samples = src.readframes(src.getnframes())
            require(len(samples) == src.getnframes() * 2, "audio", "Truncated waveform.")
            require(
                len(samples) >= 4400
                and np.max(np.abs(np.frombuffer(samples, "<i2").astype(int))) > 100,
                "audio",
                "Missing speech signal.",
            )
            return samples
    except (EOFError, wave.Error) as exc:
        raise Fault("audio", "Bad waveform.") from exc


def speak(review):
    cues = review.approved()
    require(review.consent.speech, "consent", "Speech requires permission.")
    if review.audio is not None:
        return review.audio
    parts = []
    trace = []
    size = 0
    for cue in cues:
        text = expand(cue.text, cue.locale)
        tick = perf_counter_ns()
        try:
            engine, voice, wav = render(text, cue.locale)
        except (OSError, subprocess.SubprocessError) as exc:
            raise Fault("voice", "Local synthesis failed.") from exc
        data = pcm(wav)
        size += len(data) + 4410
        require(size < MAX_WAVE, "audio", "Speech exceeds budget.")
        parts.append(data)
        trace.append(
            {
                "locale": cue.locale,
                "engine": engine,
                "voice": voice,
                "spoken_sha256": sha(text.encode()),
                "pcm_sha256": sha(data),
                "samples": len(data) // 2,
                "elapsed_us": (perf_counter_ns() - tick) // 1000,
            }
        )
    buffer = BytesIO()
    with wave.open(buffer, "wb") as result:
        result.setparams((1, 2, 22050, 0, "NONE", "none"))
        result.writeframes((b"\0" * 4410).join(parts))
    audio = buffer.getvalue()
    review.audio = audio
    review.receipt = {"revision": review.confirmed, "sha256": sha(audio), "parts": trace}
    return audio
