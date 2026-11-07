"""Check every published file against the release's SHA-256 inventory (stdlib only)."""

import hashlib
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def main():
    manifest = json.loads((ROOT / "publication_manifest.json").read_text())
    failures = []
    total = 0
    for entry in manifest["files"]:
        path = ROOT / entry["path"]
        if not path.is_file():
            failures.append(f"Missing: {entry['path']}")
            continue
        digest = hashlib.sha256()
        with path.open("rb") as stream:
            for chunk in iter(lambda: stream.read(1024 * 1024), b""):
                digest.update(chunk)
        if path.stat().st_size != entry["bytes"] or digest.hexdigest() != entry["sha256"]:
            failures.append(f"Size/checksum mismatch: {entry['path']}")
        total += path.stat().st_size
    if failures:
        print("\n".join(failures))
        raise SystemExit("Download incomplete or changed. Run git lfs install && git lfs pull.")
    print(f"Verified {len(manifest['files'])} published files ({total:,} bytes).")
    print("Byte integrity passed; this does not rerun the numerical experiments.")


if __name__ == "__main__":
    main()
