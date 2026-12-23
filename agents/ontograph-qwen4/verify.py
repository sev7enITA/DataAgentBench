"""Verify the frozen sources, plus optional downloaded question files."""
import argparse
from hashlib import sha256
import json
from pathlib import Path


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--questions", action="store_true", help="also check the 54 pinned question files")
    args = parser.parse_args()
    root = Path(__file__).resolve().parent
    config = json.loads((root / "configuration.json").read_text())
    checks = {root / name: expected for name, expected in config["source_sha256"].items()}
    if args.questions:
        for name, expected in config["input_sha256"].items():
            dataset, query = name.split("/")
            checks[root / "upstream" / f"query_{dataset}" / query / "query.json"] = expected
    for path, expected in checks.items():
        if sha256(path.read_bytes()).hexdigest() != expected:
            raise SystemExit(f"Checksum mismatch: {path.relative_to(root)}")
    print(f"Verified {len(checks)} files against configuration.json")


if __name__ == "__main__":
    main()
