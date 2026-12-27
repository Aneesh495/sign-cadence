"""One atomic, source-bound download. Never include frames or signer metadata."""

from io import BytesIO
from zipfile import ZipFile, ZIP_DEFLATED
from .io import encode, sha
from .errors import require


def bundle(review):
    vtt = review.export()
    files = {"captions.vtt": vtt}
    if review.audio is not None:
        require(
            review.receipt["sha256"] == sha(review.audio)
            and review.receipt["revision"] == review.confirmed,
            "audio",
            "Audio does not match revision.",
        )
        files["speech.wav"] = review.audio
    files["review.json"] = encode(review.state())
    manifest = {name: sha(data) for name, data in files.items()}
    files["sha256.json"] = encode(manifest)
    archive = BytesIO()
    with ZipFile(archive, "w", compression=ZIP_DEFLATED) as z:
        for name, data in files.items():
            z.writestr(name, data)
    return archive.getvalue()
