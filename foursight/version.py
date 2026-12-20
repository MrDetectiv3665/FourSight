"""
Which build produced a result?  `describe()` gives a short string for the
headers of experiment outputs (A/B runs, arena summaries, proxy files, PGNs):

    git 1a2b3c4 (clean) | src 9f8e7d6c | native 5e6f7a8b (or: native none)

- git: `git rev-parse --short HEAD` in the project folder, with "dirty" when
  the working tree differs. "git none" when the folder is not a repository
  (a zip of the project) or git is missing; FOURSIGHT_COMMIT overrides it.
- src: a hash of every foursight/*.py and native/src/**/*.rs file, so two
  folders with the same text have the same id even without git, and an
  uncommitted edit changes it.
- native: a hash of the loaded library file, or "none" when it is not loaded.
"""

import hashlib
import os
import subprocess

_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
_cache = {}


def _git():
    forced = os.environ.get("FOURSIGHT_COMMIT")

    if forced:
        return forced

    try:
        run = lambda *a: subprocess.run(
            ["git", *a], cwd=_ROOT, capture_output=True, text=True, timeout=5)
        head = run("rev-parse", "--short", "HEAD")

        if head.returncode != 0:
            return "none"

        dirty = bool(run("status", "--porcelain", "--untracked-files=no").stdout.strip())
        return f"{head.stdout.strip()} ({'dirty' if dirty else 'clean'})"
    except (OSError, subprocess.SubprocessError):
        return "none"


def source_hash():
    h = hashlib.sha1()
    paths = []

    for base, sub, ext in (("foursight", False, ".py"), ("native/src", True, ".rs")):
        top = os.path.join(_ROOT, base)

        for folder, _dirs, files in os.walk(top):
            if not sub and folder != top:
                continue
            paths += [os.path.join(folder, f) for f in files if f.endswith(ext)]

    for path in sorted(paths):
        h.update(os.path.relpath(path, _ROOT).replace("\\", "/").encode())
        with open(path, "rb") as f:
            h.update(f.read())

    return h.hexdigest()[:8]


def native_id():
    try:
        from foursight import native

        if not native.available():
            return "none"
        path = getattr(native, "loaded_path", lambda: None)()
    except Exception:
        return "none"

    if path and os.path.exists(path):
        with open(path, "rb") as f:
            return hashlib.sha1(f.read()).hexdigest()[:8]

    return "loaded"


def describe():
    if "text" not in _cache:
        _cache["text"] = f"git {_git()} | src {source_hash()} | native {native_id()}"

    return _cache["text"]
