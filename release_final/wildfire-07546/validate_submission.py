"""Validate an existing CSV without running models."""
import argparse
import json
from pathlib import Path
import sys
sys.path.insert(0, str(Path(__file__).resolve().parent / "src"))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, required=True)
    parser.add_argument("--submission", type=Path, required=True)
    args = parser.parse_args()
    from wildfire.submission import read_manifests, validate
    try:
        metadata, keys = read_manifests(args.data)
        print(json.dumps(validate(args.submission, metadata, keys), indent=2))
    except (ValueError, OSError, KeyError) as error:
        parser.exit(1, f"Validation failed: {error}\n")


if __name__ == "__main__":
    main()
