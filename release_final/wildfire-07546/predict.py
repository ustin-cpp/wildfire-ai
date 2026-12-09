"""Run from any working directory: python predict.py --data TEST --output RESULT.csv."""
import argparse
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT / "src"))


def main():
    parser = argparse.ArgumentParser(description="Generate the frozen 0.7546 AF+BS submission offline.")
    parser.add_argument("--data", type=Path, required=True, help="test/ directory containing af/, bs/, meta.csv and sample_submission.csv")
    parser.add_argument("--output", type=Path, default=Path("results/submission.csv"))
    parser.add_argument("--threads", type=int, default=8)
    parser.add_argument("--overwrite", action="store_true", help="Allow replacing generated output files")
    parser.add_argument("--reference", type=Path, help="Optional CSV to require an exact SHA256 match before writing output")
    args = parser.parse_args()
    try:
        from wildfire.pipeline import run
        checks = run(args.data, args.output, ROOT, args.threads, args.overwrite, args.reference)
    except (ValueError, OSError) as error:
        parser.exit(1, f"Error: {error}\n")
    print(f"Saved: {args.output.resolve()}\nRows: {checks['rows']}\nSHA256: {checks['submission_sha256']}")


if __name__ == "__main__":
    main()
