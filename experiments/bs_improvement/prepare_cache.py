"""Prepare bounded pixel samples and a frozen chronological BS experiment split."""
from __future__ import annotations

import argparse
import csv
import hashlib
import importlib.util
import json
from pathlib import Path
import sys
import time

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
DEFAULT_SOURCE = ROOT / "wildfire-07546" / "src"


def digest(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def write_json(path, obj):
    Path(path).write_text(json.dumps(obj, ensure_ascii=False, indent=2), encoding="utf-8")


def sample_indices(y, seed, extra_background):
    rng = np.random.default_rng(seed)
    pieces = []
    for cls in range(4):
        available = np.flatnonzero(y == cls)
        pieces.append(rng.choice(available, min(1024, len(available)), replace=False))
    base = np.sort(np.concatenate(pieces))
    remaining = np.setdiff1d(np.flatnonzero(y == 0), pieces[0], assume_unique=True)
    other = np.random.default_rng(seed + 1000000)
    extra = other.choice(remaining, min(extra_background, len(remaining)), replace=False)
    selected = np.sort(np.concatenate([base, extra]))
    is_base = np.isin(selected, base)
    assert np.array_equal(selected[is_base], base)
    return selected, is_base


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, required=True)
    parser.add_argument("--cache", type=Path, required=True)
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--extra-background", type=int, default=8192)
    parser.add_argument("--source", type=Path, default=DEFAULT_SOURCE)
    args = parser.parse_args()
    started = time.perf_counter()
    if args.extra_background < 0:
        raise ValueError("extra-background must be nonnegative")
    source_file = args.source.resolve() / "wildfire" / "bs_features.py"
    specification = importlib.util.spec_from_file_location("preparation_bs_features", source_file)
    feature_module = importlib.util.module_from_spec(specification)
    specification.loader.exec_module(feature_module)
    features, load = feature_module.features, feature_module.load
    with (args.data / "meta.csv").open(encoding="utf-8-sig", newline="") as stream:
        rows = sorted(csv.DictReader(stream), key=lambda row: row["chip_id"])
    if len(rows) != 224 or any(row["kind"] != "bs" for row in rows):
        raise ValueError("Expected all 224 labelled BS training chips")
    manifest = {"train": [], "calibration": [], "holdout": []}
    event_parts = {}
    for row in rows:
        year = int(row["date_post"][:4])
        if year not in range(2019, 2025):
            raise ValueError("Unexpected training year")
        part = "train" if year <= 2022 else "calibration" if year == 2023 else "holdout"
        event = row["fire_event_id"]
        if not event or (event in event_parts and event_parts[event] != part):
            raise ValueError("Missing event or event crossing the split")
        event_parts[event] = part
        manifest[part].append(row["chip_id"])
    if [len(manifest[k]) for k in ("train", "calibration", "holdout")] != [124, 18, 82]:
        raise ValueError("Unexpected temporal split sizes")
    manifest["policy"] = {
        "kind": "chronological_development_comparison",
        "train_years": "2019-2022", "calibration_year": 2023, "holdout_year": 2024,
        "geographic_holdout": False,
        "limitation": "All train data were used historically by the supplied model author. This freezes future candidate comparisons, not a historically untouched test.",
        "selection": "Choose candidates and decision settings on calibration only, then compare chosen candidate and baseline on holdout once.",
        "metadata_sha256": digest(args.data / "meta.csv"),
    }
    identity = {
        "version": 1, "feature_source_sha256": digest(source_file),
        "metadata_sha256": digest(args.data / "meta.csv"),
        "seed": 20260921, "base_per_class_per_chip": 1024,
        "extra_random_background_per_chip": args.extra_background,
        "chips": [row["chip_id"] for row in rows],
    }
    if hasattr(feature_module, "BASE_SOURCE_FILE"):
        identity["base_feature_source_sha256"] = digest(feature_module.BASE_SOURCE_FILE)
    args.cache.mkdir(parents=True, exist_ok=True)
    args.manifest.parent.mkdir(parents=True, exist_ok=True)
    cache_identity = args.cache / "cache.json"
    if cache_identity.exists():
        if json.loads(cache_identity.read_text(encoding="utf-8")) != identity:
            raise ValueError("Cache identity changed; use a new cache directory")
    elif any(args.cache.iterdir()):
        raise ValueError("Nonempty cache without identity")
    else:
        write_json(cache_identity, identity)
    if args.manifest.exists():
        if json.loads(args.manifest.read_text(encoding="utf-8")) != manifest:
            raise ValueError("Existing manifest differs; refusing to change frozen split")
    else:
        write_json(args.manifest, manifest)
    counts = {part: len(manifest[part]) for part in ("train", "calibration", "holdout")}
    print("Frozen split:", json.dumps(counts), flush=True)
    # Sample only fitting chips. Full images from the other parts are evaluated later.
    training_ids = set(manifest["train"])
    fitting_rows = [row for row in rows if row["chip_id"] in training_ids]
    for index, row in enumerate(fitting_rows, 1):
        cid = row["chip_id"]
        target = args.cache / f"{cid}.npz"
        if target.exists():
            with np.load(target, allow_pickle=False) as sample:
                if sample["x"].shape != (len(sample["y"]), len(sample["names"])) or len(sample["is_base"]) != len(sample["y"]):
                    raise ValueError(f"Invalid cached sample: {cid}")
            continue
        layers = load(args.data, cid, labelled=True)
        labels = layers["mask"][0].ravel()
        for cls in (1, 2, 3):
            if int((labels == cls).sum()) != int(float(row[f"sev{cls}_px"])):
                raise ValueError(f"Mask and metadata disagree: {cid}")
        x, names = features(layers)
        selected, is_base = sample_indices(labels, 20260921 + int(cid.split("_")[-1]), args.extra_background)
        np.savez_compressed(target, x=x[selected], y=labels[selected], is_base=is_base, names=np.asarray(names))
        del layers, labels, x
        if index % 10 == 0 or index == len(fitting_rows):
            print(f"Cached {index}/{len(fitting_rows)} fitting chips; {time.perf_counter()-started:.1f}s", flush=True)
    print(f"Cache ready in {time.perf_counter()-started:.1f}s", flush=True)


if __name__ == "__main__":
    main()
