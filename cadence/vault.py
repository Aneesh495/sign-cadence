"""Opt-in encrypted review retention. The caller supplies a passphrase on each access."""

from contextlib import contextmanager
import fcntl
from hashlib import scrypt
from pathlib import Path
import secrets
import re
from time import time

from cryptography.exceptions import InvalidTag
from cryptography.hazmat.primitives.ciphers.aead import AESGCM
from .errors import require, Fault
from .io import create, read, encode, parse
from .limits import storage

MAGIC = b"SCV1"
MAX_RECORD = 4 * 1024**2


def key(password, salt):
    require(
        isinstance(password, str) and 12 <= len(password) <= 256,
        "passphrase",
        "Use a passphrase of 12 to 256 characters.",
    )
    return scrypt(password.encode(), salt=salt, n=2**15, r=8, p=1, maxmem=64 * 1024**2, dklen=32)


class Vault:
    def __init__(self, directory: Path):
        self.directory = directory

    @contextmanager
    def locked(self):
        self.directory.mkdir(mode=0o700, exist_ok=True)
        require(
            not self.directory.is_symlink() and self.directory.stat().st_mode & 0o077 == 0,
            "vault",
            "Use a private directory.",
        )
        with (self.directory / ".lock").open("ab") as lock:
            fcntl.flock(lock, fcntl.LOCK_EX)
            yield

    def path(self, record):
        require(
            isinstance(record, str) and re.fullmatch("[a-f0-9]{32}", record),
            "record",
            "Invalid ID.",
        )
        return self.directory / (record + ".scv")

    def save(self, review, password, hours):
        require(review.consent.retain, "consent", "Retention requires permission.")
        require(type(hours) is int and 1 <= hours <= 168, "expiry", "Choose 1 to 168 hours.")
        record = secrets.token_hex(16)
        salt = secrets.token_bytes(16)
        nonce = secrets.token_bytes(12)
        expiry = int(time()) + hours * 3600
        header = MAGIC + expiry.to_bytes(8, "big") + salt + nonce
        state = review.state()
        state["receipt"] = None
        data = header + AESGCM(key(password, salt)).encrypt(
            nonce, encode(state), header + record.encode()
        )
        require(len(data) <= MAX_RECORD, "size", "Review too large.")
        with self.locked():
            storage(self.directory, MAX_RECORD)
            create(self.path(record), data)
        return record

    def open(self, record, password, delete=False):
        path = self.path(record)
        with self.locked():
            require(path.is_file(), "record", "Record unavailable.")
            data = read(path, MAX_RECORD)
            require(data.startswith(MAGIC) and len(data) >= 56, "vault", "Invalid record.")
            header = data[:40]
            try:
                payload = AESGCM(key(password, header[12:28])).decrypt(
                    header[28:], data[40:], header + record.encode()
                )
            except InvalidTag as exc:
                raise Fault("vault", "Incorrect passphrase or damaged record.") from exc
            if delete or int.from_bytes(header[4:12], "big") <= time():
                path.unlink()
                if delete:
                    return None
                raise Fault("expiry", "Expired record deleted.")
            return parse(payload)

    def purge(self):
        count = 0
        with self.locked():
            for path in self.directory.glob("*.scv"):
                if path.is_symlink() or not re.fullmatch("[a-f0-9]{32}.scv", path.name):
                    continue
                with path.open("rb") as stream:
                    header = stream.read(12)
                if (
                    len(header) == 12
                    and header.startswith(MAGIC)
                    and int.from_bytes(header[4:], "big") <= time()
                ):
                    path.unlink()
                    count += 1
        return count
