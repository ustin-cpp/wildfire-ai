"""Competition entry point: python inference.py --data-dir ... --output ..."""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path


ROOT = Path(__file__).resolve().parent
PACKAGE_ROOT = ROOT / "wildfire-07546"
IMPROVED_BS_ROOT = ROOT / "service_models" / "bs_improved"


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Generate the wildfire submission CSV.")
    parser.add_argument("--data-dir", type=Path, required=True, help="Test directory with meta.csv, sample_submission.csv, af/ and bs/")
    parser.add_argument("--output", type=Path, required=True, help="Destination submission CSV")
    parser.add_argument("--threads", type=int, default=4, help="CatBoost CPU threads (default: 4)")
    args = parser.parse_args(argv)
    if args.threads < 1:
        parser.error("--threads must be positive")
    if not args.data_dir.is_dir():
        parser.error(f"data directory does not exist: {args.data_dir}")
    if not IMPROVED_BS_ROOT.is_dir():
        parser.error(f"model assets are missing: {IMPROVED_BS_ROOT}")

    sys.path.insert(0, str(PACKAGE_ROOT / "src"))
    from wildfire.pipeline import run

    decision = json.loads((IMPROVED_BS_ROOT / "decisions.json").read_text(encoding="utf-8"))
    checks = run(
        args.data_dir,
        args.output,
        PACKAGE_ROOT,
        threads=args.threads,
        overwrite=True,
        bs_model_root=IMPROVED_BS_ROOT / "pixel",
        bs_object_model_root=IMPROVED_BS_ROOT / "object",
        bs_decision=decision,
        model_version="0.7546-bs-object-filter",
    )
    print(f"Saved: {args.output.resolve()}")
    print(f"Rows: {checks['rows']}")
    print(f"SHA256: {checks['submission_sha256']}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
