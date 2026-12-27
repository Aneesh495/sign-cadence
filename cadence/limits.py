from pathlib import Path
import shutil

from .errors import require

MAX_BYTES = 64 * 1024**2
MAX_PIXELS = 1920 * 1080
MAX_FRAMES = 3600
MAX_MS = 120_000
GAP_MS = 400
MAX_DISK = 400_000_000_000
PROJECT_LIMIT = 5_000_000_000


def storage(path: Path, reserve: int):
    usage = shutil.disk_usage(path)
    require(
        usage.used + reserve <= MAX_DISK and usage.free >= reserve, "disk", "Disk budget exceeded."
    )
    used = sum(p.stat().st_size for p in path.rglob("*") if not p.is_symlink() and p.is_file())
    require(used + reserve <= PROJECT_LIMIT, "disk", "Local storage budget exceeded.")
