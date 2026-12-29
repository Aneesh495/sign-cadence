"""One decoder per recording. Uncertainty stays on the timeline after recovery."""

from dataclasses import asdict, replace
from pathlib import Path
import numpy as np
from .beam import Beam
from .boundary import refine
from .corpus import VOCAB
from .errors import require
from .features import Motion, probe, PROBE_SIZE
from .io import read, sha, parse
from .language import translate, LOCALES
from .limits import MAX_FRAMES, MAX_MS
from .model import Encoder
from .video import frames
from .isolated import SAMPLE_MS, MAX_CLIP_MS
from .classifier import Recognizer
from .continuous import Decoder, SentenceModel, SAMPLE_MS as SENTENCE_MS, UNKNOWN
from .phrases import decode as translate_private

ASSETS = Path(__file__).with_name("weights")
DEMO_SHA = "7e4eff2044be492a6c86e59168eb75228d0769154299e3df0a43de62df34d393"
BOUNDARY_SHA = "8aaee18e738a95aae16306227529e60b7c1664b2cccc3c7f99d88af440296a14"


def demo_model():
    data = read(ASSETS / "continuous-landmark-17.npz")
    edges = read(ASSETS / "continuous-landmark-boundary.json")
    require(sha(data) == DEMO_SHA and sha(edges) == BOUNDARY_SHA, "model", "Probe weights changed.")
    return Encoder.load(data, 2 * PROBE_SIZE, len(VOCAB)), np.array(parse(edges))


class Stream:
    def __init__(self, locale, detector=None, model=None, words=None):
        require(locale in LOCALES, "locale", "Unsupported locale.")
        self.locale = locale
        self.probe = detector is None
        self.observe = (lambda frame: probe(frame.rgb)) if self.probe else detector.observe
        self.model, self.edges = demo_model() if self.probe else (model, None)
        self.vocab = VOCAB if self.probe else words
        self.isolated = isinstance(self.model, Recognizer)
        self.sentence = Decoder(model) if isinstance(model, SentenceModel) else None
        self.samples = []
        self.next_sample = 0
        self.sample_ends = {}
        self.frame_count = 0
        self.motion = Motion()
        self.clock = []
        self.vectors = []
        self.issues = []
        self.history = []
        self.sealed = []
        self.active = ()
        self.last = -1
        self.restart()

    def restart(self):
        if self.sentence:
            self.sentence.break_segment()
        self.sealed.extend(self.active)
        self.active = ()
        self.state = None
        self.beam = Beam()

    def issue(self, start, end, quality):
        if self.issues and self.issues[-1]["end"] == start and self.issues[-1]["reason"] == quality:
            self.issues[-1]["end"] = end
        else:
            self.issues.append({"start": start, "end": end, "reason": quality})

    def push(self, frame):
        require(
            self.frame_count < MAX_FRAMES and 0 <= frame.start < frame.end <= MAX_MS,
            "limit",
            "Capture limit exceeded.",
        )
        self.frame_count += 1
        if self.clock:
            prior = self.clock[-1][1]
            require(prior <= frame.start, "clock", "Overlapping capture.")
            if prior < frame.start:
                self.issue(prior, frame.start, "gap")
                self.restart()
            elif (self.isolated or self.sentence) and frame.start < self.next_sample:
                start, _, quality = self.clock[-1]
                self.clock[-1] = (start, frame.end, quality)
                if self.sentence:
                    self.sample_ends[self.sample_end] = frame.end
                if self.issues and self.issues[-1]["end"] == frame.start:
                    self.issues[-1]["end"] = frame.end
                self.motion.end = frame.end
                return
        obs = self.observe(frame)
        vector = self.motion.push(frame, obs)
        self.vectors.append(vector)
        self.clock.append((frame.start, frame.end, obs.quality))
        if obs.quality != "clear":
            self.issue(frame.start, frame.end, obs.quality)
        if self.sentence:
            self.sample_end = frame.end
            self.sample_ends[frame.end] = frame.end
            self.sentence.push(frame.start, frame.end, obs.vector, obs.quality)
            self.next_sample = frame.start + SENTENCE_MS
            self.active = self.sentence.hits
            self.history = self.sentence.history
            return
        if obs.quality != "clear":
            self.restart()
        elif self.model is not None and not self.isolated:
            self.state, scores = self.model.step(vector, self.state)
            self.active = self.beam.push(scores, frame.start, frame.end)
            require(len(self.active) + len(self.sealed) <= 256, "limit", "Too many symbols.")
        if self.isolated and frame.start >= self.next_sample:
            self.samples.append(obs.vector)
            self.next_sample = frame.start + SAMPLE_MS
        if frame.end - self.last >= 120 or obs.quality != "clear":
            self.publish(frame.end)

    def publish(self, at):
        hits = (*self.sealed, *self.active)
        tokens = [self.vocab[h.symbol] for h in hits]
        if not self.history or self.history[-1]["symbols"] != tokens:
            self.history.append({"at": at, "symbols": tokens})
        self.last = at

    def isolated_reading(self, reasons, end):
        reasons.append("single-sign-review")
        if end > MAX_CLIP_MS or "gap" in reasons or "multiple-people" in reasons:
            reasons.append("invalid-single-sign-clip")
            return {
                "label": None,
                "score": 0.0,
                "margin": 0.0,
                "reason": "invalid-single-sign-clip",
                "candidates": [],
            }
        result = self.model.infer(self.samples)
        if result.reason:
            reasons.append(result.reason)
        return asdict(result)

    def result(self):
        require(self.clock, "empty", "No frames received.")
        end = self.clock[-1][1]
        self.publish(end)
        hits = (*self.sealed, *self.active)
        if self.sentence:
            hits = [replace(h, end=self.sample_ends[h.end]) for h in hits]
        if hits and self.edges is not None:
            hits = refine(hits, self.clock, np.array(self.vectors), self.edges)
        tokens = [self.vocab[h.symbol] for h in hits]
        meaning = translate(tokens, self.locale) if self.probe else None
        text = meaning.text if self.probe else " ".join(tokens)
        reasons = sorted({issue["reason"] for issue in self.issues})
        prediction = None
        if self.isolated:
            prediction = self.isolated_reading(reasons, end)
            text = prediction["label"] or ""
        elif self.sentence:
            reasons.append("research-word-review")
            if UNKNOWN in tokens:
                reasons.append("unsupported-vocabulary")
            if self.locale != "en-US" or "multiple-people" in reasons:
                text = ""
                reasons.append("unsupported-sequence")
            if len(text) > 300:
                text = ""
                reasons.append("caption-limit")
        elif not self.probe and self.model:
            reading = translate_private(tokens, self.locale, self.model.phrases)
            text = reading.text
            reasons.extend(reading.reasons)
            reasons.append("private-model-review")
            if len(text) > 300:
                text = ""
                reasons.append("caption-limit")
        if not self.model:
            reasons.append("no-authorized-model")
        elif not self.isolated and (not hits or (meaning and not meaning.complete)):
            reasons.append("unsupported-sequence")
        if hits and min(h.confidence for h in hits) < 0.65:
            reasons.append("low-confidence")
        return {
            "version": 1,
            "source": "synthetic" if self.probe else "capture",
            "locale": self.locale,
            "frames": self.frame_count,
            "end": end,
            "text": text,
            "spans": [{**asdict(h), "label": self.vocab[h.symbol]} for h in hits],
            "issues": self.issues,
            "reasons": reasons,
            "history": self.history,
            "meaning": asdict(meaning) if meaning else None,
            **(
                {
                    "isolated": prediction,
                    "isolated_model": self.model.digest,
                    "sampled_frames": len(self.samples),
                }
                if self.isolated
                else {}
            ),
            **(
                {"research_model": self.model.digest, "sampled_frames": len(self.clock)}
                if self.sentence
                else {}
            ),
            "status": "uncertain" if reasons else "provisional",
        }


def decode(data, locale, detector=None, model=None, words=None):
    stream = Stream(locale, detector, model, words)
    for frame in frames(data, long_edge=640 if stream.isolated or stream.sentence else None):
        stream.push(frame)
    return stream.result()
