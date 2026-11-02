"""Code fingerprint of the running platform server.

The browser always loads the page scripts from disk, the server keeps the Python code it was started with. After an
update on disk, a running server would answer the new pages with old data (e.g. without fields the new page needs).
`code_outdated()` tells the pages so they can say "restart the platform" instead of showing inconsistent results.
"""
import time
from pathlib import Path

PKG = Path(__file__).resolve().parent.parent              # vision_platform


def fingerprint():
    files = list(PKG.rglob("*.py"))
    return (round(max((f.stat().st_mtime for f in files), default=0.0), 3), len(files))


STARTED = fingerprint()                                    # at import = server start
_cache = {"t": 0.0, "outdated": False}


def code_outdated(every_s=10.0):
    """True when the platform's Python code on disk changed after this server started (checked at most every 10 s)."""
    now = time.monotonic()
    if now - _cache["t"] >= every_s:
        _cache.update(t=now, outdated=fingerprint() != STARTED)
    return _cache["outdated"]
