"""Explicit human confirmation is the only path from a hypothesis to speech."""

from dataclasses import dataclass, field, asdict
from .captions import clean, vtt
from .errors import require
from .io import sha, encode, parse
from .language import LOCALES
from .rights import is_hash


@dataclass(frozen=True)
class Cue:
    start: int
    end: int
    text: str
    locale: str

    def __post_init__(self):
        require(
            type(self.start) is int
            and type(self.end) is int
            and 0 <= self.start < self.end
            and self.locale in LOCALES,
            "cue",
            "Invalid time or locale.",
        )
        object.__setattr__(self, "text", clean(self.text))


@dataclass(frozen=True)
class Consent:
    review: bool
    speech: bool = False
    retain: bool = False
    export: bool = False

    def __post_init__(self):
        require(
            self.review is True and all(type(x) is bool for x in asdict(self).values()),
            "consent",
            "Explicit recording permission required.",
        )


@dataclass
class Review:
    observation: dict
    source_hash: str
    consent: Consent
    revision: int = 0
    draft: tuple = field(default_factory=tuple)
    confirmed: str | None = None
    audio: bytes | None = None
    receipt: dict | None = None

    def __post_init__(self):
        require(is_hash(self.source_hash), "source", "Source hash required.")
        self.observation = parse(encode(self.observation))
        if not self.observation["reasons"] and self.observation["text"]:
            self.draft = (
                Cue(
                    0, self.observation["end"], self.observation["text"], self.observation["locale"]
                ),
            )

    def digest(self):
        return sha(
            encode(
                {
                    "version": 1,
                    "revision": self.revision,
                    "source": self.source_hash,
                    "cues": [asdict(c) for c in self.draft],
                }
            )
        )

    def edit(self, cues, expected):
        require(expected == self.digest(), "stale", "Reload the current draft.")
        require(isinstance(cues, list) and 0 < len(cues) <= 64, "cue", "Use 1 to 64 cues.")
        require(
            all(isinstance(c, dict) and set(c) == {"locale", "start", "end", "text"} for c in cues),
            "cue",
            "Incorrect cue fields.",
        )
        next_draft = tuple(Cue(**c) for c in cues)
        end = 0
        for cue in next_draft:
            require(
                end <= cue.start and cue.end <= self.observation["end"],
                "span",
                "Cues must be ordered and within the clip.",
            )
            end = cue.end
        self.revision += 1
        self.draft = next_draft
        self.confirmed = self.audio = self.receipt = None

    def confirm(self, expected):
        require(
            self.draft and self.digest() == expected, "stale", "Confirm exactly the reviewed text."
        )
        require(
            self.revision > 0 or not self.observation["reasons"],
            "uncertain",
            "Correct this clip first.",
        )
        self.confirmed = expected

    def approved(self):
        require(
            self.confirmed == self.digest(), "unconfirmed", "Review and confirm the exact caption."
        )
        return self.draft

    def export(self):
        require(self.consent.export, "consent", "Caption export requires permission.")
        cues = self.approved()
        return vtt((c.start, c.end, c.text) for c in cues)

    def state(self):
        return {
            "observation": self.observation,
            "source_sha256": self.source_hash,
            "revision": self.revision,
            "digest": self.digest(),
            "confirmed": self.confirmed,
            "cues": [asdict(c) for c in self.draft],
            "receipt": self.receipt,
            "consent": asdict(self.consent),
        }
