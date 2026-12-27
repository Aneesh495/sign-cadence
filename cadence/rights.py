"""Validate all declared uses before opening a video or fitting a model."""

from dataclasses import dataclass
import re
from .errors import require
from .io import encode, sha
from . import VERSION

POLICY = {
    "how2sign": ("continuous", "CC-BY-NC-4.0", "research"),
    "asl-citizen": ("isolated", "MSR-ASL-Citizen", "research"),
    "local": ("either", "direct-consent", "private"),
    "probe": ("either", "synthetic-v1", "public"),
}
GROUPS = ("signer", "session", "studio", "content")
FIELDS = {
    "id",
    "source",
    "license",
    "task",
    "use",
    "split",
    "permission",
    "video",
    "annotation",
    "profile",
    *GROUPS,
}


def is_hash(value):
    return isinstance(value, str) and re.fullmatch("[a-f0-9]{64}", value)


@dataclass(frozen=True)
class Plan:
    digest: str
    rows: tuple

    def check(self, row_id, video, annotation):
        for row in self.rows:
            if row["id"] == row_id:
                require(
                    row["video"] == sha(video) and row["annotation"] == sha(annotation),
                    "input",
                    "Input differs from approved plan.",
                )
                return row
        require(False, "rights", "Unknown recording.")


def freeze(obj, approved=None):
    from types import MappingProxyType

    require(
        isinstance(obj, dict)
        and obj.keys() == {"version", "clips"}
        and type(obj["version"]) is int
        and obj["version"] == VERSION,
        "schema",
        "Unknown manifest.",
    )
    rows = obj["clips"]
    require(isinstance(rows, list) and 0 < len(rows) <= 4096, "schema", "Invalid clip list.")
    seen = set()
    groups = {}
    for row in rows:
        require(
            isinstance(row, dict)
            and row.keys() == FIELDS
            and all(
                isinstance(x, str) and 0 < len(x) <= 96 and x.strip() == x for x in row.values()
            ),
            "schema",
            "Invalid recording declaration.",
        )
        require(row["source"] in POLICY, "rights", "Unknown source.")
        task, license_id, use = POLICY[row["source"]]
        require(
            row["task"] in ("isolated", "continuous")
            and task in ("either", row["task"])
            and row["license"] == license_id
            and row["use"] == use,
            "rights",
            "License, task or use is incompatible.",
        )
        require(
            row["permission"] == "approved"
            and row["profile"] in ("synthetic", "beginner", "fluent", "unspecified")
            and (row["source"] == "probe") == (row["profile"] == "synthetic"),
            "consent",
            "Permission and profile required.",
        )
        for field in ("video", "annotation"):
            require(is_hash(row[field]), "schema", "Expected SHA-256.")
        require(row["split"] in ("train", "dev", "test"), "split", "Unknown partition.")
        for field in ("id", "video"):
            key = field, row[field]
            require(key not in seen, "duplicate", "Duplicate video or ID.")
            seen.add(key)
        for field in GROUPS:
            key = field, row[field].casefold()
            require(
                groups.setdefault(key, row["split"]) == row["split"],
                "leakage",
                f"{field} crosses partitions.",
            )
    digest = sha(encode(obj))
    require(
        approved == digest or (approved is None and all(r["source"] == "probe" for r in rows)),
        "approval",
        "A separately approved manifest digest is required.",
    )
    return Plan(digest, tuple(MappingProxyType(dict(row)) for row in rows))
