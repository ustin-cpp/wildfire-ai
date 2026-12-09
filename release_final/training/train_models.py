"""Train one isolated BS experiment using only the manifest's training chips.

This module performs no training, file writes, or project imports on import.
"""

from __future__ import annotations

import argparse
from datetime import datetime, timezone
import hashlib
import io
import json
from pathlib import Path
import platform
import re
import sys
import time


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def write_json(path: Path, value: object) -> None:
    path.write_text(json.dumps(value, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")


def read_manifest(path: Path) -> dict[str, list[str]]:
    document = json.loads(path.read_text(encoding="utf-8-sig"))
    result = {}
    for split in ("train", "calibration", "holdout"):
        ids = document.get(split)
        if not isinstance(ids, list) or any(
            not isinstance(chip, str) or not re.fullmatch(r"BS_[A-Za-z0-9_]*_[0-9]+", chip)
            for chip in ids
        ):
            raise ValueError(f"Manifest {split!r} must be a list of BS chip identifiers")
        if len(ids) != len(set(ids)):
            raise ValueError(f"Duplicate chip IDs in manifest split {split}")
        result[split] = ids
    if not result["train"]:
        raise ValueError("The training split must not be empty")
    for left, right in (("train", "calibration"), ("train", "holdout"), ("calibration", "holdout")):
        if set(result[left]) & set(result[right]):
            raise ValueError(f"Overlapping manifest splits: {left}, {right}")
    return result


def select_indices(x, y, is_base, chip: str, variant: str, mining_model, threads: int):
    import numpy as np

    base = np.flatnonzero(is_base)
    info = {"base_pixels": int(base.size), "hard_background_pixels": 0, "random_background_pixels": 0}
    if variant == "baseline":
        return base, info
    candidates = np.flatnonzero((~is_base) & (y == 0))
    if candidates.size < 4096:
        raise ValueError(f"{chip}: need at least 4096 non-base background candidates, got {candidates.size}")
    probabilities = np.asarray(mining_model.predict_proba(x[candidates], thread_count=threads))
    if probabilities.shape != (candidates.size, 4) or not np.isfinite(probabilities).all():
        raise ValueError(f"{chip}: invalid baseline mining probabilities")
    burned = 1.0 - probabilities[:, 0]
    # Decreasing burn probability; cache row index breaks exact ties deterministically.
    hard = candidates[np.lexsort((candidates, -burned))[:2048]]
    remaining = np.setdiff1d(candidates, hard, assume_unique=True)
    rng = np.random.default_rng(20260923 + int(chip.rsplit("_", 1)[-1]))
    random_background = rng.choice(remaining, 2048, replace=False)
    selected = np.sort(np.concatenate((base, hard, random_background)))
    if selected.size != base.size + 4096 or np.unique(selected).size != selected.size:
        raise ValueError(f"{chip}: sampling did not preserve a unique base-plus-4096 dataset")
    info.update(hard_background_pixels=2048, random_background_pixels=2048)
    return selected, info


def parse_args(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cache", required=True, type=Path)
    parser.add_argument("--manifest", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--variant", required=True, choices=("baseline", "hard_negative", "binary"))
    parser.add_argument("--mining-model", type=Path)
    parser.add_argument("--threads", type=int, default=8)
    parser.add_argument("--task-type", choices=("CPU", "GPU"), default="CPU")
    parser.add_argument("--devices", default="0")
    parser.add_argument("--iterations", type=int)
    parser.add_argument("--depth", type=int, default=6)
    parser.add_argument("--learning-rate", type=float, default=0.08)
    args = parser.parse_args(argv)
    if args.threads < 1 or (args.iterations is not None and args.iterations < 1):
        parser.error("--threads and --iterations must be positive")
    if not 1 <= args.depth <= 10:
        parser.error("--depth must be between 1 and 10")
    if not 0 < args.learning_rate <= 1:
        parser.error("--learning-rate must be finite and in (0, 1]")
    if args.variant != "baseline" and args.mining_model is None:
        parser.error("--mining-model is required for hard_negative and binary")
    if args.variant == "baseline" and args.mining_model is not None:
        parser.error("--mining-model is not used by baseline")
    if args.task_type == "GPU" and not args.devices.strip():
        parser.error("--devices must not be empty for GPU training")
    return args


def main(argv=None) -> int:
    args = parse_args(argv)
    # Heavy dependencies are loaded only for an explicit run, never on module import.
    import catboost
    from catboost import CatBoostClassifier, Pool
    import numpy as np

    started = time.perf_counter()
    cache = args.cache.resolve()
    manifest_path = args.manifest.resolve()
    output = args.output.resolve()
    manifest = read_manifest(manifest_path)
    train_ids = manifest["train"]
    if not cache.is_dir():
        raise FileNotFoundError(f"Cache directory not found: {cache}")
    if output.exists() and (not output.is_dir() or any(output.iterdir())):
        raise FileExistsError(f"Output must be a new or empty directory: {output}")

    mining_model = None
    mining_record = None
    baseline_cache_hashes = None
    if args.mining_model is not None:
        mining_path = args.mining_model.resolve()
        provenance_path = mining_path.parent / "training.json"
        provenance = json.loads(provenance_path.read_text(encoding="utf-8"))
        if provenance.get("status") != "complete" or provenance.get("variant") != "baseline":
            raise ValueError("Mining requires a completed baseline run with training.json provenance")
        if set(provenance.get("train_ids", [])) != set(train_ids):
            raise ValueError("Mining baseline was not trained on exactly this manifest's training IDs")
        mining_hash = sha256_file(mining_path)
        if mining_hash != provenance.get("model_sha256"):
            raise ValueError("Mining model SHA256 does not match its training record")
        baseline_cache_hashes = {item["chip_id"]: item["sha256"] for item in provenance["cache_sources"]}
        if set(baseline_cache_hashes) != set(train_ids):
            raise ValueError("Mining baseline cache provenance does not cover the training split")
        mining_model = CatBoostClassifier()
        mining_model.load_model(str(mining_path))
        if list(mining_model.classes_) != [0, 1, 2, 3]:
            raise ValueError("Mining baseline must predict classes 0, 1, 2, 3 in that order")
        mining_record = {
            "path": str(mining_path), "sha256": mining_hash,
            "training_record": str(provenance_path), "training_record_sha256": sha256_file(provenance_path),
        }

    params = {
        "iterations": args.iterations if args.iterations is not None else (300 if args.variant == "binary" else 250),
        "depth": args.depth, "learning_rate": args.learning_rate, "l2_leaf_reg": 5, "random_seed": 20260921,
        "loss_function": "Logloss" if args.variant == "binary" else "MultiClass",
        "thread_count": args.threads, "nan_mode": "Min", "allow_writing_files": False,
        "verbose": False, "task_type": args.task_type,
    }
    if args.task_type == "GPU":
        params["devices"] = args.devices
    output.mkdir(parents=True, exist_ok=True)
    record = {
        "status": "running", "variant": args.variant, "params": params,
        "started_utc": datetime.now(timezone.utc).isoformat(), "train_ids": train_ids,
        "manifest": {"path": str(manifest_path), "sha256": sha256_file(manifest_path)},
        "split_sizes": {split: len(ids) for split, ids in manifest.items()},
        "versions": {"python": sys.version, "numpy": np.__version__, "catboost": catboost.__version__, "platform": platform.platform()},
        "source_files": [{"path": str(Path(__file__).resolve()), "sha256": sha256_file(Path(__file__))}],
        "mining_model": mining_record,
        "sampling": "exact is_base" if args.variant == "baseline" else "exact is_base + 2048 highest baseline burn-probability non-base background + 2048 remaining random background per chip",
        "sampling_seed": None if args.variant == "baseline" else "20260923 + numeric chip suffix",
        "note": "Training uses train IDs only. GPU floating-point training may not be bitwise deterministic.",
    }
    # Reserve the directory before loading data; partial runs are never silently resumed.
    with (output / "training.json").open("x", encoding="utf-8") as stream:
        json.dump(record, stream, ensure_ascii=False, indent=2)
        stream.write("\n")
    try:
        feature_parts, label_parts = [], []
        names = None
        cache_sources = []
        sampling_by_chip = []
        source_counts = np.zeros(4, dtype=np.int64)
        for index, chip in enumerate(train_ids, 1):
            path = cache / f"{chip}.npz"
            payload = path.read_bytes()
            cache_hash = hashlib.sha256(payload).hexdigest()
            if baseline_cache_hashes is not None and baseline_cache_hashes[chip] != cache_hash:
                raise ValueError(f"{chip}: cache differs from the mining baseline's training cache")
            with np.load(io.BytesIO(payload), allow_pickle=False) as cached:
                x, y, is_base = cached["x"], cached["y"], cached["is_base"]
                stored_names = cached["names"]
            del payload
            if stored_names.ndim != 1 or stored_names.size == 0 or stored_names.dtype.kind != "U":
                raise ValueError(f"{chip}: expected a nonempty vector of Unicode feature names")
            current_names = stored_names.tolist()
            feature_count = len(current_names)
            if len(set(current_names)) != feature_count or any(not name for name in current_names):
                raise ValueError(f"{chip}: feature names must be unique and nonempty")
            if x.dtype != np.float32 or x.ndim != 2 or x.shape[1] != feature_count or x.shape[0] == 0:
                raise ValueError(f"{chip}: expected nonempty float32 x[N,{feature_count}]")
            if y.dtype != np.uint8 or y.shape != (x.shape[0],) or not np.isin(y, [0, 1, 2, 3]).all():
                raise ValueError(f"{chip}: expected uint8 y[N] with classes 0..3")
            if is_base.dtype != np.bool_ or is_base.shape != y.shape or not is_base.any():
                raise ValueError(f"{chip}: expected nonempty bool is_base[N]")
            if names is None:
                names = current_names
            elif names != current_names:
                raise ValueError(f"{chip}: feature name/order mismatch")
            if mining_model is not None and names != mining_model.feature_names_:
                raise ValueError(f"{chip}: feature names do not match the mining baseline")
            if np.isinf(x).any() or np.any((y > 0) & ~is_base):
                raise ValueError(f"{chip}: cache contains infinite features or non-base positive pixels")
            base_counts = np.bincount(y[is_base], minlength=4)
            if np.any(base_counts > 1024):
                raise ValueError(f"{chip}: base sampling exceeds 1024 pixels per class")
            selected, sample_info = select_indices(x, y, is_base, chip, args.variant, mining_model, args.threads)
            selected_y = y[selected]
            class_counts = np.bincount(selected_y, minlength=4)
            source_counts += class_counts
            feature_parts.append(x[selected])
            label_parts.append((selected_y > 0).astype(np.uint8) if args.variant == "binary" else selected_y)
            sample_info.update(
                chip_id=chip, cache_pixels=int(y.size), selected_pixels=int(selected.size),
                severity_class_counts=class_counts.tolist(),
                selected_indices_sha256=hashlib.sha256(selected.astype("<i8", copy=False).tobytes()).hexdigest(),
            )
            sampling_by_chip.append(sample_info)
            cache_sources.append({"chip_id": chip, "path": str(path), "sha256": cache_hash})
            del x, y, is_base, selected_y, selected
            if index % 10 == 0 or index == len(train_ids):
                print(f"Prepared {index}/{len(train_ids)} training chips", flush=True)
        features = np.concatenate(feature_parts, axis=0)
        labels = np.concatenate(label_parts, axis=0)
        del feature_parts, label_parts
        expected_classes = [0, 1] if args.variant == "binary" else [0, 1, 2, 3]
        if np.unique(labels).tolist() != expected_classes:
            raise ValueError(f"Training data does not contain all expected classes {expected_classes}")
        record.update(
            cache_sources=cache_sources, sampling_by_chip=sampling_by_chip,
            sample_pixels=int(labels.size), features=len(names),
            severity_class_counts=source_counts.tolist(),
            class_counts=np.bincount(labels, minlength=len(expected_classes)).tolist(),
            feature_matrix_bytes=int(features.nbytes), preparation_seconds=time.perf_counter() - started,
        )
        write_json(output / "training.json", record)
        print(f"Fitting {args.variant}: {len(train_ids)} chips, {labels.size} pixels, {params['iterations']} iterations on {args.task_type}", flush=True)
        pool = Pool(features, labels, feature_names=names)
        del features, labels
        fit_started = time.perf_counter()
        model = CatBoostClassifier(**params)
        model.fit(pool)
        record["fit_seconds"] = time.perf_counter() - fit_started
        del pool
        if list(model.classes_) != expected_classes or model.feature_names_ != names:
            raise ValueError("Trained model classes or feature names differ from the requested schema")
        model_path = output / "model.cbm"
        features_path = output / "features.json"
        model.save_model(str(model_path))
        write_json(features_path, names)
        record.update(
            status="complete", model_sha256=sha256_file(model_path), features_sha256=sha256_file(features_path),
            runtime_seconds=time.perf_counter() - started, completed_utc=datetime.now(timezone.utc).isoformat(),
            fitted_params=model.get_all_params(),
        )
        write_json(output / "training.json", record)
        print(f"Completed {args.variant}: {model_path} ({record['runtime_seconds']:.1f} s)", flush=True)
        return 0
    except Exception as exc:
        record.update(status="failed", error=f"{type(exc).__name__}: {exc}", runtime_seconds=time.perf_counter() - started)
        write_json(output / "training.json", record)
        raise


if __name__ == "__main__":
    raise SystemExit(main())
