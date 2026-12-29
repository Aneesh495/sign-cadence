"""Loopback-only browser interface. Every page gets a distinct ephemeral capability."""

from http.server import HTTPServer, BaseHTTPRequestHandler
from pathlib import Path
import secrets
from time import monotonic
from io import BytesIO
from PIL import Image
from .capture import Capture
from .errors import Fault, require
from .io import encode, parse, sha
from .fixture import clip
from .video import frames
from .review import Consent, Review
from .stream import decode
from .speech import speak
from .export import bundle
from .vision import Landmarks, weights
from .vault import Vault
from .private import load
from .limits import MAX_BYTES

STATIC = Path(__file__).with_name("static")
TTL = 900
CONTENT = {
    "/poster.png": "image/png",
    "/": "text/html; charset=utf-8",
    "/app.js": "text/javascript",
    "/style.css": "text/css",
}


class Session:
    def __init__(self, models, vault, checkpoint):
        self.models = models
        self.vault = vault
        self.checkpoint = checkpoint
        self.active = None
        self.review = None
        self.expires = monotonic() + TTL
        self.sample = None
        self.record = None

    def clear(self):
        if self.active:
            self.active.close()
        self.active = self.review = self.sample = self.record = None

    def begin(self, kind, consent, locale, data, isolated=False):
        require(
            self.active is None and self.review is None,
            "active",
            "Clear the previous recording first.",
        )
        if kind == "demo":
            data = clip()
            self.review = Review(decode(data, locale), sha(data), consent)
            self.sample = data
        else:
            require(self.models, "vision", "Start the server with --models first.")
            checkpoint = self.checkpoint
            if isolated:
                from .classifier import DEFAULT_MODEL, load as load_isolated

                checkpoint = (load_isolated(name=DEFAULT_MODEL), None)
            if kind == "camera":
                self.active = Capture(consent, locale, self.models, *checkpoint)
                return {"status": "capturing"}
            with Landmarks(self.models) as detector:
                result = decode(data, locale, detector, *checkpoint)
            self.review = Review(result, sha(data), consent)
        return self.review.state()

    def action(self, name, body, options):
        if name == "clear":
            self.clear()
            return {"status": "cleared"}
        if name == "status":
            from .continuous import SentenceModel

            return {
                "models": bool(self.models),
                "checkpoint": self.checkpoint[0] is not None,
                "research": isinstance(self.checkpoint[0], SentenceModel),
            }
        if name in ("demo", "camera", "file"):
            require(options.get("version") == 1, "schema", "Invalid request version.")
            isolated = options.get("isolated", False)
            require(
                type(isolated) is bool and not (isolated and name == "demo"),
                "task",
                "Invalid recognition mode.",
            )
            return self.begin(
                name, Consent(**options["consent"]), options["locale"], body, isolated
            )
        if name in ("frame", "pause", "resume", "finish"):
            require(self.active, "capture", "Start a camera session first.")
            if name == "frame":
                return self.active.push(options["stamp"], body)
            if name == "finish":
                self.review = self.active.finish()
                self.active = None
                return self.review.state()
            self.active.paused = name == "pause"
            return {"status": name}
        if name in ("open", "delete"):
            state = self.vault.open(options["record"], options["password"], delete=name == "delete")
            if name == "delete":
                if self.record == options["record"]:
                    self.clear()
                return {"status": "deleted", "cleared": self.review is None}
            return state
        require(self.review, "review", "Choose a recording first.")
        r = self.review
        if name == "preview":
            require(self.sample and type(options["at"]) is int, "preview", "No probe preview.")
            frame = next((f for f in frames(self.sample) if f.end > options["at"]), None)
            require(frame, "preview", "Time outside clip.")
            buf = BytesIO()
            Image.fromarray(frame.rgb).save(buf, format="PNG")
            return buf.getvalue()
        if name == "edit":
            r.edit(options["cues"], options["digest"])
        elif name == "confirm":
            r.confirm(options["digest"])
        elif name == "speech":
            require(options["digest"] == r.digest(), "stale", "Review this revision first.")
            return speak(r)
        elif name == "export":
            require(options["digest"] == r.digest(), "stale", "Review this revision first.")
            return bundle(r)
        elif name == "retain":
            require(not self.record, "exists", "This recording is already retained.")
            self.record = self.vault.save(r, options["password"], options["hours"])
            return {"record": self.record}
        else:
            raise Fault("route", "Unknown operation.")
        return r.state()


class Server(HTTPServer):
    def __init__(self, port, models, vault, checkpoint=(None, None)):
        super().__init__(("127.0.0.1", port), Handler)
        self.origin = f"http://127.0.0.1:{self.server_port}"
        self.sessions = {}
        self.args = models, vault, checkpoint

    def page(self):
        require(len(self.sessions) < 4, "limit", "Too many open sessions.")
        token = secrets.token_hex(32)
        self.sessions[token] = Session(*self.args)
        return token

    def service_actions(self):
        for token, session in list(self.sessions.items()):
            if session.expires < monotonic():
                self.sessions.pop(token).clear()

    def server_close(self):
        for session in self.sessions.values():
            session.clear()
        super().server_close()


class Handler(BaseHTTPRequestHandler):
    timeout = 20

    def log_message(self, *args):
        pass

    def reply(self, data, kind="application/json", status=200):
        self.send_response(status)
        self.send_header("Content-Type", kind)
        self.send_header("Content-Length", str(len(data)))
        self.send_header("Cache-Control", "no-store")
        self.send_header("Referrer-Policy", "no-referrer")
        self.send_header("X-Content-Type-Options", "nosniff")
        self.send_header(
            "Content-Security-Policy",
            "default-src 'self'; img-src 'self' blob:; media-src blob:; "
            "frame-ancestors 'none'; base-uri 'none'; form-action 'none'",
        )
        self.end_headers()
        self.wfile.write(data)

    def do_GET(self):
        if self.headers.get("Host") != self.server.origin[7:] or self.path not in CONTENT:
            self.send_error(404)
            return
        data = (STATIC / (self.path[1:] or "index.html")).read_bytes()
        if self.path == "/":
            try:
                data = data.replace(b"SESSION_TOKEN", self.server.page().encode())
            except Fault as exc:
                self.reply(encode(exc.status()), status=429)
                return
        self.reply(data, CONTENT[self.path])

    def do_POST(self):
        try:
            require(
                self.headers.get("Host") == self.server.origin[7:]
                and self.headers.get("Origin") == self.server.origin,
                "origin",
                "Local page required.",
            )
            token = self.headers.get("X-Cadence")
            session = self.server.sessions.get(token)
            require(session and session.expires > monotonic(), "session", "Reload this page.")
            session.expires = monotonic() + TTL
            name = self.path.removeprefix("/api/")
            require(self.path == "/api/" + name, "route", "Invalid route.")
            size = int(self.headers.get("Content-Length", "0"))
            limit = MAX_BYTES if name == "file" else 600_000 if name == "frame" else 64 * 1024
            require(0 <= size <= limit, "size", "Request too large.")
            data = self.rfile.read(size)
            require(len(data) == size, "input", "Incomplete request.")
            if name in ("file", "frame"):
                options = parse(self.headers["X-Options"])
            else:
                options = parse(data)
            require(isinstance(options, dict), "schema", "Expected object.")
            result = session.action(name, data, options)
            if isinstance(result, bytes):
                kind = {"speech": "audio/wav", "preview": "image/png", "export": "application/zip"}[
                    name
                ]
                self.reply(result, kind)
            else:
                self.reply(encode(result))
        except Fault as exc:
            self.reply(encode(exc.status()), status=400)
        except (KeyError, TypeError, ValueError, OSError):
            self.reply(
                encode({"error": "request", "detail": "Invalid request or unavailable input."}),
                status=400,
            )


def serve(args):
    require(0 <= args.port <= 65535, "port", "Invalid port.")
    if args.models:
        weights(args.models)
    checkpoint = load(args.checkpoint, args.digest) if args.checkpoint else (None, None)
    vault = Vault(args.vault)
    vault.purge()
    with Server(args.port, args.models, vault, checkpoint) as server:
        print(server.origin, flush=True)
        server.serve_forever()
