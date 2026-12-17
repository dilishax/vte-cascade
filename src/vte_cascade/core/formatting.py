"""Number formatting for the Markdown result tables, and source hashes recorded in results files."""

from __future__ import annotations

import glob
import hashlib
import os

import numpy as np

from ..registration.prediction_files import sha256_file

PACKAGE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def f3(x) -> str:
    """Three decimals; "n/a" for None and non-finite floats."""
    return "n/a" if x is None or (isinstance(x, float) and not np.isfinite(x)) else f"{x:.3f}"


def ci(values) -> str:
    """ "point [low, high]" with three decimals."""
    return f"{f3(values[0])} [{f3(values[1])}, {f3(values[2])}]"


def ci6(values) -> str:
    """ "point [low, high]" with six decimals (USD-per-question differences are about 1e-4)."""
    return f"{values[0]:.6f} [{values[1]:.6f}, {values[2]:.6f}]"


def code_sha256() -> str:
    """SHA-256 over the bytes of every .py file of the package, in sorted path order."""
    digest = hashlib.sha256()
    for path in sorted(glob.glob(f"{PACKAGE_DIR}/**/*.py", recursive=True)):
        digest.update(open(path, "rb").read())
    return digest.hexdigest()


def spec_sha256(spec_path: str | None) -> str:
    """SHA-256 of the pre-registered SPEC.md, or "n/a" if it is not given / not found."""
    return sha256_file(spec_path) if spec_path and os.path.exists(spec_path) else "n/a"
