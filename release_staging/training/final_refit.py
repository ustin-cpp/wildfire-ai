"""Conditionally refit BS pixel/object models on all 224 labelled training chips.

Execution requires a successful, positive frozen holdout comparison. There is no
threshold search, AF processing, test access, or independent final-fit scoring.
"""

from __future__ import annotations

import argparse
import csv
from datetime import datetime, timezone
import hashlib
import importlib.util
import json
import math
from pathlib import Path
import platform
import re
import sys
import time


HERE = Path(__file__).resolve().parent
FEATURE_SOURCE = HERE.parents[1] / "wildfire-07546" / "src" / "wildfire" / "bs_features.py"
EXPECTED_BASE_COUNTS = (229376, 221425, 218093, 167246)
MAX_OBJECT_AUDIT_BYTES = 512 * 1024 * 1024


def digest(path):
    value = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            value.update(block)
    return value.hexdigest()


def read_json(path):
    return json.loads(Path(path).read_text(encoding="utf-8-sig"))


def write_json(path, value):
    path = Path(path)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    temporary.replace(path)


def validate_refit_gate(manifest, decision, decision_sha256, report, manifest_sha256):
    """Check the frozen development evidence without touching any data raster."""
    parts = {}
    for split, expected_count in (("train", 124), ("calibration", 18), ("holdout", 82)):
        ids = manifest.get(split)
        if not isinstance(ids, list) or len(ids) != expected_count or len(set(ids)) != len(ids):
            raise ValueError(f"Expected the original {expected_count}-chip {split} partition")
        if any(not isinstance(cid, str) or not re.fullmatch(r"BS_[A-Za-z0-9_]*_[0-9]+", cid) for cid in ids):
            raise ValueError(f"Invalid chip ID in {split}")
        parts[split] = set(ids)
    if any(parts[left] & parts[right] for left, right in (("train", "calibration"), ("train", "holdout"), ("calibration", "holdout"))):
        raise ValueError("Development partitions overlap")
    if decision.get("kind") != "object_filter" or decision.get("selected_on") != "calibration":
        raise ValueError("The object decision must have been frozen on development calibration")
    if decision.get("calibration_chip_ids") != manifest["calibration"] or decision.get("object_score_clip") != [0, 1]:
        raise ValueError("Unexpected calibration IDs or clipping rule")
    cutoff = decision.get("object_threshold")
    if not isinstance(cutoff, (int, float)) or not math.isfinite(cutoff) or not 0 <= cutoff <= 1:
        raise ValueError("Invalid frozen object threshold")
    if decision.get("provenance", {}).get("manifest_sha256") != manifest_sha256:
        raise ValueError("Decision belongs to a different development manifest")
    if report.get("status") != "complete" or report.get("split") != "holdout" or report.get("kind") != "object_filter":
        raise ValueError("A completed frozen object-filter holdout report is required")
    if report.get("decision") != decision or report.get("source_hashes", {}).get("decision_sha256") != decision_sha256:
        raise ValueError("Holdout report decision content or SHA256 differs from --decision")
    if report.get("chips") != len(manifest["holdout"]) or [row.get("chip_id") for row in report.get("per_chip", [])] != manifest["holdout"]:
        raise ValueError("Holdout report does not cover exactly the frozen holdout IDs")
    for key, value in report.get("provenance", {}).items():
        if decision["provenance"].get(key) != value:
            raise ValueError(f"Holdout report and decision provenance differ: {key}")
    required = ("base_model_sha256", "model_sha256", "feature_source_sha256", "object_feature_source_sha256", "manifest_sha256", "orchestrator_source_sha256")
    if any(not isinstance(report.get("provenance", {}).get(key), str) for key in required):
        raise ValueError("Holdout report is missing required model/source provenance")
    score = float(report.get("pooled", {}).get("BS_score_contribution", float("nan")))
    baseline_score = float(report.get("baseline_pooled", {}).get("BS_score_contribution", float("nan")))
    delta = float(report.get("delta_BS_score_contribution", float("nan")))
    if not all(math.isfinite(value) for value in (score, baseline_score, delta)):
        raise ValueError("Holdout comparison contains non-finite scores")
    if delta <= 0 or not math.isclose(score - baseline_score, delta, rel_tol=0, abs_tol=1e-12):
        raise ValueError("Final refit is permitted only after a consistent positive frozen holdout delta")
    return sorted(parts["train"] | parts["calibration"] | parts["holdout"])


def configs(threads):
    common = {"l2_leaf_reg": 5, "thread_count": threads, "nan_mode": "Min", "allow_writing_files": False, "verbose": False, "task_type": "CPU"}
    pixel = {**common, "iterations": 250, "depth": 6, "learning_rate": 0.08, "random_seed": 20260921, "loss_function": "MultiClass"}
    objects = {**common, "iterations": 300, "depth": 4, "learning_rate": 0.05, "random_seed": 20260925, "loss_function": "RMSE"}
    return pixel, objects


def load_pixel_samples(cache, ids, names, hashes):
    import numpy as np
    parts_x, parts_y = [], []
    for cid in ids:
        path = cache / f"{cid}.npz"
        if digest(path) != hashes[cid]:
            raise ValueError(f"Final-fit cache changed: {cid}")
        with np.load(path, allow_pickle=False) as stored:
            x, y = stored["x"], stored["y"]
            if stored["names"].tolist() != names or not stored["is_base"].all():
                raise ValueError(f"Final-fit cache feature/sampling mismatch: {cid}")
        if x.dtype != np.float32 or x.shape != (len(y), 95) or y.dtype != np.uint8:
            raise ValueError(f"Invalid compact final-fit cache: {cid}")
        parts_x.append(x)
        parts_y.append(y)
    x, y = np.concatenate(parts_x), np.concatenate(parts_y)
    if np.unique(y).tolist() != [0, 1, 2, 3]:
        raise ValueError("A pixel fitting split lacks a required severity class")
    return x, y


def fit_pixel(cache, ids, names, hashes, params, destination):
    from catboost import CatBoostClassifier, Pool
    import numpy as np
    x, y = load_pixel_samples(cache, ids, names, hashes)
    counts = np.bincount(y, minlength=4).tolist()
    pool = Pool(x, y, feature_names=names)
    del x, y
    started = time.perf_counter()
    model = CatBoostClassifier(**params)
    model.fit(pool)
    del pool
    if list(model.classes_) != [0, 1, 2, 3] or model.feature_names_ != names:
        raise ValueError("Unexpected fitted pixel model schema")
    destination.mkdir(parents=True)
    model.save_model(str(destination / "model.cbm"))
    write_json(destination / "features.json", names)
    information = {"fit_ids": ids, "class_counts": counts, "sample_pixels": sum(counts), "params": params,
                   "fit_seconds": time.perf_counter() - started, "model_sha256": digest(destination / "model.cbm"),
                   "features_sha256": digest(destination / "features.json")}
    write_json(destination / "training.json", {"status": "complete", "purpose": "final_fit_component", **information})
    return model, information


def parse_args(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("data", "development-manifest", "decision", "validation-report", "output"):
        parser.add_argument("--" + name, required=True, type=Path)
    parser.add_argument("--threads", type=int, default=8)
    args = parser.parse_args(argv)
    if args.threads < 1:
        parser.error("--threads must be positive")
    return args


def main(argv=None):
    args = parse_args(argv)
    started = time.perf_counter()
    development = read_json(args.development_manifest)
    decision = read_json(args.decision)
    validation = read_json(args.validation_report)
    development_hash, decision_hash = digest(args.development_manifest), digest(args.decision)
    fit_ids = validate_refit_gate(development, decision, decision_hash, validation, development_hash)
    if args.output.exists() and (not args.output.is_dir() or any(args.output.iterdir())):
        raise FileExistsError("Final refit requires a new or empty output directory; runs are never silently resumed")

    import catboost
    from catboost import CatBoostRegressor, Pool
    import numpy as np
    import object_features
    from object_experiment import grouped_folds
    from prepare_cache import sample_indices
    from evaluate_model import validate_decision

    validate_decision(decision["base_decision"])
    sources = {
        "feature_source_sha256": digest(FEATURE_SOURCE),
        "object_feature_source_sha256": digest(HERE / "object_features.py"),
        "orchestrator_source_sha256": digest(HERE / "object_experiment.py"),
        "sampler_source_sha256": digest(HERE / "prepare_cache.py"),
        "final_refit_source_sha256": digest(Path(__file__)),
    }
    for key in ("feature_source_sha256", "object_feature_source_sha256", "orchestrator_source_sha256"):
        if decision["provenance"].get(key) != sources[key]:
            raise ValueError(f"Source code differs from the validated development pipeline: {key}")
    for key, source in (("evaluator_sha256", HERE / "evaluate_object.py"), ("pixel_evaluator_sha256", HERE / "evaluate_model.py")):
        if validation["source_hashes"].get(key) != digest(source):
            raise ValueError(f"Validation evaluator source changed: {key}")
    metadata_path = args.data / "meta.csv"
    metadata_hash = digest(metadata_path)
    if development.get("policy", {}).get("metadata_sha256") != metadata_hash:
        raise ValueError("BS metadata differs from the frozen development dataset")
    with metadata_path.open(encoding="utf-8-sig", newline="") as stream:
        rows = sorted(csv.DictReader(stream), key=lambda row: row["chip_id"])
    if len(rows) != 224 or [row["chip_id"] for row in rows] != fit_ids or any(row["kind"] != "bs" for row in rows):
        raise ValueError("Expected exactly the 224 BS chips from the development manifest")
    assignments = grouped_folds(rows, folds=3, seed=20260925)
    for event in {row["fire_event_id"] for row in rows}:
        if not event or len({assignments[row["chip_id"]] for row in rows if row["fire_event_id"] == event}) != 1:
            raise ValueError("A missing event or event crossing OOF folds was found")
    specification = importlib.util.spec_from_file_location("final_refit_bs_features", FEATURE_SOURCE)
    feature_module = importlib.util.module_from_spec(specification)
    specification.loader.exec_module(feature_module)
    pixel_params, object_params = configs(args.threads)
    proposal = decision["base_decision"]
    args.output.mkdir(parents=True, exist_ok=True)
    cache = args.output / "cache"
    cache.mkdir()
    final_manifest = {
        "purpose": "final_fit", "fit_ids": fit_ids, "fit_chip_count": 224,
        "development_manifest_sha256": development_hash, "metadata_sha256": metadata_hash,
        "oof_seed": 20260925,
        "oof_groups": [{"chip_id": row["chip_id"], "date_post": row["date_post"], "fire_event_id": row["fire_event_id"], "fold": assignments[row["chip_id"]]} for row in rows],
        "policy": "All labelled BS chips, including the former development calibration and holdout, now enter final fitting. OOF predictions create object training targets; they are not an independent quality estimate.",
    }
    manifest_path = args.output / "final_fit_manifest.json"
    write_json(manifest_path, final_manifest)
    record = {
        "status": "running", "purpose": "final_fit", "started_utc": datetime.now(timezone.utc).isoformat(),
        "fit_ids": fit_ids, "pixel_params": pixel_params, "object_params": object_params,
        "fixed_decision": {"base_decision": proposal, "object_threshold": decision["object_threshold"], "object_score_clip": decision["object_score_clip"]},
        "sources": sources, "final_fit_manifest_sha256": digest(manifest_path),
        "development": {"manifest_sha256": development_hash, "decision_sha256": decision_hash,
                        "validation_report_sha256": digest(args.validation_report), "validated_delta_BS_score_contribution": validation["delta_BS_score_contribution"],
                        "provenance": decision["provenance"]},
        "versions": {"python": sys.version, "numpy": np.__version__, "catboost": catboost.__version__, "platform": platform.platform()},
        "warning": "No independent score is produced for the refitted models. The development comparison evaluates the earlier models only. AF is not changed by this script.",
    }
    with (args.output / "training.json").open("x", encoding="utf-8") as stream:
        json.dump(record, stream, ensure_ascii=False, indent=2)
        stream.write("\n")
    try:
        names, cache_sources = None, []
        counts = np.zeros(4, np.int64)
        for index, row in enumerate(rows, 1):
            cid = row["chip_id"]
            raw = feature_module.load(args.data, cid, labelled=True)
            truth = raw["mask"][0]
            if truth.shape != (512, 512) or not np.isin(truth, [0, 1, 2, 3]).all():
                raise ValueError(f"Invalid BS target for {cid}")
            for cls in (1, 2, 3):
                if int((truth == cls).sum()) != int(float(row[f"sev{cls}_px"])):
                    raise ValueError(f"Target and BS metadata disagree: {cid}")
            x, current_names = feature_module.features(raw)
            if names is None:
                names = current_names
            if current_names != names or x.dtype != np.float32 or x.shape != (truth.size, 95):
                raise ValueError(f"Unexpected original feature schema: {cid}")
            selected, is_base = sample_indices(truth.ravel(), 20260921 + int(cid.rsplit("_", 1)[-1]), extra_background=0)
            if not is_base.all():
                raise ValueError("Final fitting must use exactly the original base sampler")
            y = truth.ravel()[selected].astype(np.uint8)
            class_counts = np.bincount(y, minlength=4)
            if np.any(class_counts > 1024):
                raise ValueError(f"Original sampling limit exceeded: {cid}")
            counts += class_counts
            path = cache / f"{cid}.npz"
            np.savez_compressed(path, x=x[selected], y=y, is_base=is_base, names=np.asarray(names))
            cache_sources.append({"chip_id": cid, "sha256": digest(path), "class_counts": class_counts.tolist(),
                                  "selected_indices_sha256": hashlib.sha256(selected.astype("<i8", copy=False).tobytes()).hexdigest()})
            del raw, truth, x, y
            if index % 25 == 0 or index == len(rows):
                print(f"Final-fit compact cache {index}/{len(rows)}", flush=True)
        if counts.tolist() != list(EXPECTED_BASE_COUNTS):
            raise ValueError(f"All-224 original sample counts changed: {counts.tolist()}")
        write_json(cache / "cache.json", {"purpose": "final_fit", "fit_ids": fit_ids, "sources": sources,
                                          "sampler": "up to 1024/class/chip; seed 20260921+chip number; no extra background",
                                          "class_counts": counts.tolist(), "files": cache_sources})
        record.update(cache_sources=cache_sources, pixel_sample_counts=counts.tolist(), pixel_sample_pixels=int(counts.sum()))
        write_json(args.output / "training.json", record)
        cache_hashes = {item["chip_id"]: item["sha256"] for item in cache_sources}
        x_parts, target_parts, area_parts = [], [], []
        chip_parts, fold_parts, id_parts = [], [], []
        object_names = object_features.feature_names()
        oof_records, predicted_ids = [], []
        audit_bytes = 0
        for fold in range(3):
            fitting = [cid for cid in fit_ids if assignments[cid] != fold]
            predicted = [cid for cid in fit_ids if assignments[cid] == fold]
            if not fitting or not predicted or set(fitting) & set(predicted):
                raise ValueError("Invalid final-fit OOF partition")
            print(f"Final-fit OOF {fold + 1}/3: fit {len(fitting)} chips; infer {len(predicted)}", flush=True)
            model, fit_record = fit_pixel(cache, fitting, names, cache_hashes, pixel_params, args.output / "oof" / f"fold_{fold}")
            oof_records.append({"fold": fold, "predicted_ids": predicted, **fit_record})
            for index, cid in enumerate(predicted, 1):
                raw = feature_module.load(args.data, cid, labelled=True)
                x, current_names = feature_module.features(raw)
                if current_names != names:
                    raise ValueError("OOF full-chip feature schema changed")
                probability = model.predict_proba(x, thread_count=args.threads).astype(np.float32)
                del x
                labels, ids, features, current_names = object_features.extract_objects(
                    raw, probability, threshold=proposal["threshold"], minimum_pixels=proposal["minimum_component_pixels"])
                if current_names != object_names:
                    raise ValueError("OOF object feature schema changed")
                targets, areas = object_features.targets_from_labels(labels, ids, raw["mask"][0])
                predicted_ids.append(cid)
                if ids.size:
                    chips = np.full(ids.size, cid)
                    folds = np.full(ids.size, fold, dtype=np.int8)
                    audit_bytes += sum(array.nbytes for array in (features, targets, areas, chips, folds, ids))
                    if audit_bytes > MAX_OBJECT_AUDIT_BYTES:
                        raise MemoryError("OOF object rows exceed the 512 MiB audit/memory budget")
                    x_parts.append(features); target_parts.append(targets); area_parts.append(areas)
                    chip_parts.append(chips); fold_parts.append(folds); id_parts.append(ids)
                del raw, probability, labels
                if index % 25 == 0 or index == len(predicted):
                    print(f"Final-fit OOF {fold + 1}/3 inferred {index}/{len(predicted)}", flush=True)
            del model
            record["oof_models"] = oof_records
            write_json(args.output / "training.json", record)
        if sorted(predicted_ids) != fit_ids or len(predicted_ids) != len(set(predicted_ids)):
            raise ValueError("Each final-fit chip must receive exactly one out-of-fold prediction")
        if not x_parts:
            raise ValueError("No OOF objects were produced")
        x, targets, areas = np.concatenate(x_parts), np.concatenate(target_parts), np.concatenate(area_parts)
        chips, folds, object_ids = np.concatenate(chip_parts), np.concatenate(fold_parts), np.concatenate(id_parts)
        del x_parts, target_parts, area_parts, chip_parts, fold_parts, id_parts
        if not np.isfinite(targets).all() or np.any((targets < 0) | (targets > 1)) or np.any(areas <= 0):
            raise ValueError("Invalid OOF object targets or areas")
        audit_path = args.output / "object_oof_rows.npz"
        np.savez_compressed(audit_path, x=x, y=targets, area=areas, names=np.asarray(object_names), chip_id=chips, fold=folds, object_id=object_ids)
        record.update(object_rows=int(len(targets)), object_features=len(object_names), object_oof_audit_sha256=digest(audit_path),
                      object_oof_uncompressed_bytes=int(audit_bytes), object_target="true-burn fraction", object_sample_weight="sqrt(area)")
        print(f"Final-fit object regressor: {len(targets)} OOF objects", flush=True)
        pool = Pool(x, targets, weight=np.sqrt(areas).astype(np.float32), feature_names=object_names)
        del x, targets, areas, chips, folds, object_ids
        regressor = CatBoostRegressor(**object_params)
        regressor.fit(pool)
        del pool
        object_destination = args.output / "object"
        object_destination.mkdir()
        if regressor.feature_names_ != object_names:
            raise ValueError("Final object model feature names differ")
        regressor.save_model(str(object_destination / "model.cbm"))
        write_json(object_destination / "features.json", object_names)
        del regressor
        print("Final-fit pixel model: all 224 BS chips", flush=True)
        pixel_model, pixel_record = fit_pixel(cache, fit_ids, names, cache_hashes, pixel_params, args.output / "pixel")
        del pixel_model
        final_provenance = {
            "base_model_sha256": pixel_record["model_sha256"], "model_sha256": digest(object_destination / "model.cbm"),
            "pixel_features_sha256": pixel_record["features_sha256"], "object_features_sha256": digest(object_destination / "features.json"),
            "final_fit_manifest_sha256": record["final_fit_manifest_sha256"], **sources,
        }
        final_decision = {
            "kind": "object_filter", "purpose": "final_fit", "base_decision": proposal,
            "object_threshold": decision["object_threshold"], "object_score_clip": decision["object_score_clip"],
            "selected_on": "development_calibration", "refit_on": "all_224_labelled_BS_chips",
            "derivation": record["development"], "provenance": final_provenance,
            "warning": "Decision settings are inherited without retuning. Development holdout metrics do not independently evaluate these refitted models.",
        }
        write_json(args.output / "decisions.json", final_decision)
        record.update(status="complete", final_provenance=final_provenance, pixel_final=pixel_record,
                      decision_sha256=digest(args.output / "decisions.json"), completed_utc=datetime.now(timezone.utc).isoformat(),
                      elapsed_seconds=time.perf_counter() - started)
        write_json(args.output / "training.json", record)
        print(json.dumps({"status": "complete", "output": str(args.output.resolve()), "fit_chips": 224,
                          "pixel_samples": int(counts.sum()), "object_rows": record["object_rows"],
                          "elapsed_seconds": record["elapsed_seconds"]}, ensure_ascii=False), flush=True)
        return record
    except Exception as exc:
        record.update(status="failed", error=f"{type(exc).__name__}: {exc}", elapsed_seconds=time.perf_counter() - started)
        write_json(args.output / "training.json", record)
        raise


if __name__ == "__main__":
    main()
