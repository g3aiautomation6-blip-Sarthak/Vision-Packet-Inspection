"""Process exit codes of the platform and its utilities (VAPT checkpoint: exit code handling).

Rule: a process returns OK (0) only after it has finished its work AND its expected final output exists. Every
intermediate stage, early stop, partial result or refused input returns a non-zero code.

    0  OK               finished; the expected final output was produced and checked
    1  FAILED           an error, an incomplete run, a self-check that found problems, or missing / empty output
    2  USAGE            wrong command-line arguments (argparse uses 2 as well)
    3  ALREADY_RUNNING  another platform instance already serves this port; this process started nothing
    4  CONFIG_INVALID   platform_config.yaml (or a bundled settings file) is missing, empty or malformed
"""
from pathlib import Path

OK = 0
FAILED = 1
USAGE = 2
ALREADY_RUNNING = 3
CONFIG_INVALID = 4

MEANING = {OK: "completed, final output verified", FAILED: "failed or incomplete", USAGE: "invalid arguments",
           ALREADY_RUNNING: "already running - nothing started", CONFIG_INVALID: "configuration missing or invalid"}


def missing_outputs(*paths):
    """The paths among `paths` that do not exist or are empty (a file of 0 bytes, or a folder with no file)."""
    bad = []
    for p in paths:
        p = Path(p)
        if p.is_file():
            ok = p.stat().st_size > 0
        elif p.is_dir():
            ok = any(f.is_file() for f in p.rglob("*"))
        else:
            ok = False
        if not ok:
            bad.append(str(p))
    return bad


def finish(*outputs, label="output"):
    """Exit code for the end of a utility: OK only when every expected output exists and is not empty."""
    bad = missing_outputs(*outputs)
    for p in bad:
        print(f"ERROR: expected {label} missing or empty: {p}", flush=True)
    return FAILED if bad else OK
