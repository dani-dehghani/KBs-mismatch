"""Run unchanged scientific verifiers from any checkout, preserving locked artifacts.

Only checksum path resolution and the destination of newly written audit reports
are adapted. Numerical functions, recorded manifests and expected hashes are not
modified. Invoke this script in a fresh Python process for each verifier.
"""

from __future__ import annotations

import argparse
import os
import runpy
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
RECORDED_ROOT = Path("/Users/nafas/Desktop/project semantic/project")
VERIFIERS = {
    "local": "verify_local_drift.py",
    "direct": "verify_direct_embedding.py",
    "prototype-channel": "verify_noisy_realignment.py",
    "direct-channel": "verify_direct_noisy.py",
    "surface": "verify_channel_surface.py",
}


def relocated_path(path, root=ROOT):
    """Map only the original project's absolute paths into this checkout."""
    path = Path(path)
    if path.is_absolute() and path.is_relative_to(RECORDED_ROOT):
        return root / path.relative_to(RECORDED_ROOT)
    return path


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("experiment", choices=VERIFIERS)
    args = parser.parse_args()
    os.chdir(ROOT)
    sys.path.insert(0, str(ROOT / "scripts"))
    from semantic_drift import drift_data

    original_hash = drift_data.file_hash
    original_write = drift_data.write_json
    mapped = set()
    reports = []

    def portable_hash(path):
        resolved = relocated_path(path)
        if resolved != Path(path):
            mapped.add(str(path))
        return original_hash(resolved)

    def separate_audit(path, value):
        path = Path(path)
        if path.name != "audit.json":
            raise ValueError(f"Unexpected verifier write: {path}")
        target = ROOT / "tmp/verification" / path.parent.name / path.name
        original_write(target, value)
        reports.append(target)

    # Patch before the verifier's imports bind these two I/O helpers. No math changes.
    drift_data.file_hash = portable_hash
    drift_data.write_json = separate_audit
    try:
        runpy.run_path(str(ROOT / "scripts" / VERIFIERS[args.experiment]), run_name="__main__")
    finally:
        drift_data.file_hash = original_hash
        drift_data.write_json = original_write
    if not reports:
        raise RuntimeError("Verifier did not produce an audit report.")
    print(f"Replayed with {len(mapped)} historical paths mapped into this checkout.")
    for report in reports:
        print(f"New audit: {report.relative_to(ROOT)}; recorded artifacts were not overwritten.")


if __name__ == "__main__":
    main()
