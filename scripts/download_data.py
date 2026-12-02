"""Download and verify the official Criteo Uplift v2.1 dataset."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.config import DATA_SHA256, OFFICIAL_GZ_PATH
from src.data import download_official_data, sha256_file


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--output", type=Path, default=OFFICIAL_GZ_PATH)
    parser.add_argument("--timeout", type=int, default=60)
    args = parser.parse_args()
    if args.output.exists():
        digest = sha256_file(args.output)
        if digest == DATA_SHA256:
            print(f"Existing file is valid: {args.output}")
            return 0
        print(f"Existing file SHA-256 mismatch: {digest}", file=sys.stderr)
        return 1
    succeeded, message = download_official_data(
        args.output, timeout_seconds=args.timeout
    )
    print(message)
    return 0 if succeeded else 1


if __name__ == "__main__":
    raise SystemExit(main())
