import hashlib
import json
import os
from pathlib import Path
from tempfile import NamedTemporaryFile

from .errors import require, Fault
from .limits import MAX_BYTES


def sha(data: bytes):
    return hashlib.sha256(data).hexdigest()


def encode(obj):
    return json.dumps(obj, sort_keys=True, allow_nan=False, separators=(",", ":")).encode()


def parse(data):
    def unique(pairs):
        result = dict(pairs)
        require(len(result) == len(pairs), "schema", "Duplicate property.")
        return result

    try:
        value = json.loads(data, object_pairs_hook=unique)
        encode(value)
        return value
    except (ValueError, RecursionError, UnicodeError) as exc:
        raise Fault("schema", "Invalid JSON.") from exc


def read(path: Path, bound=MAX_BYTES):
    with path.open("rb") as stream:
        data = stream.read(bound + 1)
    require(0 < len(data) <= bound, "size", "Empty or oversized input.")
    return data


def create(path: Path, data: bytes):
    """Publish a complete file once, even if two writers compete."""
    with NamedTemporaryFile(dir=path.parent, delete=False) as stream:
        temp = Path(stream.name)
    try:
        with temp.open("wb") as stream:
            stream.write(data)
            stream.flush()
            os.fsync(stream.fileno())
        try:
            os.link(temp, path)
        except FileExistsError as exc:
            raise Fault("exists", "Destination already exists.") from exc
    finally:
        temp.unlink(missing_ok=True)
