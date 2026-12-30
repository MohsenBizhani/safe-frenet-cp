"""Compare two finished cache splits field by field (G0 interruption check).

    python scripts/compare_cache.py cache_ref/g0_kill cache_kill/g0_kill

Prints one line per field and exits 0 only if every field's SHA-256 matches.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path


def field_hashes(split_dir: Path) -> dict[str, str]:
    manifest = json.loads((split_dir / "manifest.json").read_text(encoding="utf-8"))
    return {name: spec["sha256"] for name, spec in manifest["fields"].items()}


def main(argv: list[str] | None = None) -> int:
    argv = sys.argv[1:] if argv is None else argv
    if len(argv) != 2:
        print(__doc__)
        return 2
    first, second = (field_hashes(Path(arg)) for arg in argv)
    same = True
    for name in sorted(set(first) | set(second)):
        match = first.get(name) == second.get(name)
        same &= match
        print(f"{'same' if match else 'DIFFERENT':9s} {name}")
    print("identical" if same else "caches differ")
    return 0 if same else 1


if __name__ == "__main__":
    sys.exit(main())
