"""Train an OOF-only object false-alarm filter and select its cutoff on calibration."""
import argparse
import csv
import importlib.util
import json
from pathlib import Path
import time

import numpy as np
from catboost import CatBoostClassifier, CatBoostRegressor, Pool

from evaluate_model import (DEFAULT_SOURCE, confusion, load_cached, metrics,
                            read_manifest, save_json, sha256)


SEED = 20260925
PROPOSAL = {"threshold": 0.85, "minimum_component_pixels": 25,
            "connectivity": 8, "severity_weights": [2.0, 1.5, 1.0]}
OBJECT_THRESHOLDS = [0.0, 0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9, 0.95]


def grouped_folds(rows, folds=3, seed=SEED):
    """Date groups remain intact; largest groups are assigned to the lightest fold."""
    groups = {}
    for row in rows:
        date = row["date_post"][:10]
        if not date or date.lower() == "nan":
            raise ValueError("Every fitting chip requires an actual date_post")
        groups.setdefault(date, []).append(row["chip_id"])
    if len(groups) < folds:
        raise ValueError("Too few distinct dates for grouped OOF")
    dates = sorted(groups)
    np.random.default_rng(seed).shuffle(dates)
    dates.sort(key=lambda date: -len(groups[date]))
    loads = np.zeros(folds, dtype=np.int64)
    assignments = {}
    for date in dates:
        fold = int(np.argmin(loads))
        for cid in groups[date]:
            assignments[cid] = fold
        loads[fold] += len(groups[date])
    return assignments


def object_prediction(labels, object_ids, scores, probabilities, threshold):
    """Only remove whole proposals; preserve baseline pixel severity decisions."""
    scores = np.clip(np.asarray(scores, dtype=np.float32), 0, 1)
    if scores.shape != (len(object_ids),):
        raise ValueError("Object score count does not match object IDs")
    accepted = np.zeros(int(labels.max()) + 1, dtype=np.bool_)
    accepted[object_ids[scores >= np.float32(threshold)]] = True
    keep = accepted[labels]
    severity = 1 + (probabilities[:, 1:] * np.asarray(PROPOSAL["severity_weights"], np.float32)).argmax(axis=1)
    return np.where(keep, severity.reshape(labels.shape), 0).astype(np.uint8)


def parse_args(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ["data", "manifest", "cache", "baseline-model", "calibration-predictions", "output"]:
        parser.add_argument("--" + name, type=Path, required=True)
    parser.add_argument("--threads", type=int, default=8)
    args = parser.parse_args(argv)
    if args.threads < 1:
        parser.error("--threads must be positive")
    return args


def calibration(args, calibration_ids, feature_module, objects, regressor, names, provenance):
    totals = np.zeros((len(OBJECT_THRESHOLDS), 4, 4), dtype=np.int64)
    chip_confusions = []
    object_counts = []
    for index, cid in enumerate(calibration_ids, 1):
        probability, _, truth = load_cached(args.calibration_predictions / (cid + ".npz"))
        raw = feature_module.load(args.data, cid, labelled=False)
        labels, object_ids, x, current_names = objects.extract_objects(
            raw, probability, threshold=PROPOSAL["threshold"],
            minimum_pixels=PROPOSAL["minimum_component_pixels"])
        if current_names != names:
            raise ValueError("Calibration object feature name/order mismatch")
        scores = (np.clip(regressor.predict(x, thread_count=args.threads), 0, 1).astype(np.float32)
                  if len(object_ids) else np.empty(0, np.float32))
        per_threshold = []
        kept = []
        for threshold_index, threshold in enumerate(OBJECT_THRESHOLDS):
            prediction = object_prediction(labels, object_ids, scores, probability, threshold)
            cm = confusion(truth, prediction)
            totals[threshold_index] += cm
            per_threshold.append(cm)
            kept.append(int((scores >= np.float32(threshold)).sum()))
        chip_confusions.append(per_threshold)
        object_counts.append({"chip_id": cid, "objects": len(object_ids), "kept_by_threshold": kept})
        print(f"Object calibration {index}/{len(calibration_ids)}: {cid}, objects={len(object_ids)}", flush=True)
    grid = [{"object_threshold": threshold, **metrics(cm)}
            for threshold, cm in zip(OBJECT_THRESHOLDS, totals)]
    best = max(range(len(grid)), key=lambda index: grid[index]["BS_score_contribution"])
    selected_metrics = metrics(totals[best])
    decision = {"kind": "object_filter", "base_decision": PROPOSAL,
                "object_threshold": OBJECT_THRESHOLDS[best], "object_score_clip": [0, 1],
                "selected_on": "calibration", "calibration_chip_ids": calibration_ids,
                "selection_metric": "0.35 IoU_burn + 0.30 mIoU_sev",
                "tie_break": "Equal scores select the lowest object threshold.",
                "provenance": provenance, "calibration_metrics": selected_metrics}
    destination = args.output / "calibration"
    save_json(destination / "decisions.json", decision)
    save_json(destination / "all_grid.json", grid)
    report = {"split": "calibration", "chips": len(calibration_ids), "decision": decision,
              "pooled": selected_metrics, "all_grid": grid, "all_objects_kept": grid[0],
              "per_chip": [{"chip_id": cid, **metrics(cms[best])}
                           for cid, cms in zip(calibration_ids, chip_confusions)],
              "object_counts": object_counts,
              "warning": "Calibration is used for threshold selection; no independent holdout evaluation."}
    save_json(destination / "metrics.json", report)
    return report


def main(argv=None):
    started = time.perf_counter()
    args = parse_args(argv)
    train_ids = read_manifest(args.manifest, "train")
    calibration_ids = read_manifest(args.manifest, "calibration")
    if args.output.exists() and (not args.output.is_dir() or any(args.output.iterdir())):
        raise FileExistsError("--output must be a fresh or empty directory")
    feature_path = DEFAULT_SOURCE / "wildfire" / "bs_features.py"
    feature_spec = importlib.util.spec_from_file_location("object_stage1_bs_features", feature_path)
    feature_module = importlib.util.module_from_spec(feature_spec)
    feature_spec.loader.exec_module(feature_module)
    import object_features as objects

    source_file = Path(objects.__file__).resolve()
    baseline_hash = sha256(args.baseline_model)
    manifest_hash = sha256(args.manifest)
    feature_hash = sha256(feature_path)
    cache_metadata = json.loads((args.cache / "cache.json").read_text(encoding="utf-8"))
    if cache_metadata["feature_source_sha256"] != feature_hash:
        raise ValueError("Object OOF requires the original 95-feature cache")
    baseline_training = json.loads((args.baseline_model.parent / "training.json").read_text(encoding="utf-8"))
    if (baseline_training.get("status") != "complete" or baseline_training.get("variant") != "baseline"
            or set(baseline_training.get("train_ids", [])) != set(train_ids)
            or baseline_training.get("model_sha256") != baseline_hash):
        raise ValueError("Supplied baseline must be a completed baseline trained only on these train IDs")
    baseline_sample_hashes = {record["chip_id"]: record["sha256"]
                             for record in baseline_training["cache_sources"]}
    if set(baseline_sample_hashes) != set(train_ids):
        raise ValueError("Baseline training cache does not cover the fitting split")
    calibration_meta = json.loads((args.calibration_predictions / "meta.json").read_text(encoding="utf-8"))
    if (calibration_meta.get("split") != "calibration" or calibration_meta.get("kind") != "multiclass"
            or set(calibration_meta.get("chip_ids", [])) != set(calibration_ids)
            or calibration_meta["provenance"]["model_sha256"] != baseline_hash
            or calibration_meta["provenance"]["manifest_sha256"] != manifest_hash
            or calibration_meta["provenance"]["feature_source_sha256"] != feature_hash):
        raise ValueError("Calibration probability cache does not match the supplied baseline and split")
    train_set = set(train_ids)
    with (args.data / "meta.csv").open(encoding="utf-8-sig", newline="") as stream:
        rows = [row for row in csv.DictReader(stream) if row["chip_id"] in train_set]
    if len(rows) != len(train_ids) or {row["chip_id"] for row in rows} != train_set:
        raise ValueError("Fitting metadata does not match manifest")
    assignments = grouped_folds(rows)
    event_folds = {}
    for row in rows:
        event = row["fire_event_id"]
        if not event or (event in event_folds and event_folds[event] != assignments[row["chip_id"]]):
            raise ValueError("Missing event or event crosses the date-grouped OOF split")
        event_folds[event] = assignments[row["chip_id"]]
    fold_rows = [{"chip_id": row["chip_id"], "date_post": row["date_post"],
                  "fold": assignments[row["chip_id"]]} for row in rows]
    stage1_config = dict(iterations=250, depth=6, learning_rate=0.08, l2_leaf_reg=5,
                         random_seed=20260921, loss_function="MultiClass", thread_count=args.threads,
                         nan_mode="Min", allow_writing_files=False, verbose=False)
    object_config = dict(iterations=300, depth=4, learning_rate=0.05, l2_leaf_reg=5,
                         random_seed=SEED, loss_function="RMSE", thread_count=args.threads,
                         nan_mode="Min", allow_writing_files=False, verbose=False)
    provenance = {"base_model_sha256": baseline_hash, "feature_source_sha256": feature_hash,
                  "object_feature_source_sha256": sha256(source_file), "manifest_sha256": manifest_hash,
                  "cache_metadata_sha256": sha256(args.cache / "cache.json"),
                  "orchestrator_source_sha256": sha256(Path(__file__))}
    record = {"status": "running", "kind": "object_filter", "train_ids": train_ids,
              "calibration_ids": calibration_ids, "proposal": PROPOSAL,
              "stage1_config": stage1_config, "object_config": object_config,
              "split_seed": SEED, "folds": fold_rows, "provenance": provenance,
              "target": "Fraction of object pixels with truth severity > 0",
              "sample_weight": "sqrt(object area in pixels)",
              "training_policy": "Object rows come only from date-grouped out-of-fold predictions of fitting chips."}
    args.output.mkdir(parents=True, exist_ok=True)
    save_json(args.output / "training.json", record)
    save_json(args.output / "oof_splits.json", fold_rows)
    try:
        samples = {}
        names = None
        for index, cid in enumerate(train_ids, 1):
            path = args.cache / (cid + ".npz")
            if sha256(path) != baseline_sample_hashes[cid]:
                raise ValueError(f"Cache changed since baseline training: {cid}")
            with np.load(path, allow_pickle=False) as cache:
                current_names = cache["names"].tolist()
                is_base = cache["is_base"]
                x, y = cache["x"][is_base], cache["y"][is_base]
            if names is None:
                names = current_names
            if current_names != names or x.shape != (len(y), 95):
                raise ValueError(f"Original feature cache mismatch: {cid}")
            samples[cid] = (x, y)
            if index % 25 == 0 or index == len(train_ids):
                print(f"Loaded baseline samples {index}/{len(train_ids)}", flush=True)
        all_x, all_targets, all_areas = [], [], []
        object_rows = []
        object_names = None
        stage1_records = []
        for fold in range(3):
            fitting = [cid for cid in train_ids if assignments[cid] != fold]
            validation = [cid for cid in train_ids if assignments[cid] == fold]
            x = np.concatenate([samples[cid][0] for cid in fitting])
            y = np.concatenate([samples[cid][1] for cid in fitting])
            stage1 = CatBoostClassifier(**stage1_config)
            print(f"Stage1 OOF {fold + 1}/3: fit {len(fitting)} chips, predict {len(validation)}", flush=True)
            stage1.fit(Pool(x, y, feature_names=names))
            del x, y
            destination = args.output / f"stage1_fold{fold}"
            destination.mkdir()
            model_path = destination / "model.cbm"
            stage1.save_model(str(model_path))
            stage1_records.append({"fold": fold, "train_ids": fitting, "predicted_ids": validation,
                                   "model_sha256": sha256(model_path)})
            save_json(destination / "training.json", stage1_records[-1])
            for index, cid in enumerate(validation, 1):
                raw = feature_module.load(args.data, cid, labelled=True)
                x, current_names = feature_module.features(raw)
                if current_names != names:
                    raise ValueError("Full-chip stage1 feature name/order mismatch")
                probability = stage1.predict_proba(x, thread_count=args.threads).astype(np.float32)
                del x
                labels, object_ids, features, current_object_names = objects.extract_objects(
                    raw, probability, threshold=PROPOSAL["threshold"],
                    minimum_pixels=PROPOSAL["minimum_component_pixels"])
                if object_names is None:
                    object_names = current_object_names
                if current_object_names != object_names:
                    raise ValueError("OOF object feature name/order mismatch")
                targets, areas = objects.targets_from_labels(labels, object_ids, raw["mask"][0])
                if len(object_ids):
                    all_x.append(features)
                    all_targets.append(targets)
                    all_areas.append(areas)
                    object_rows.extend({"chip_id": cid, "fold": fold, "object_id": int(oid),
                                        "area_pixels": int(area), "true_burn_fraction": float(target)}
                                       for oid, area, target in zip(object_ids, areas, targets))
                del raw, probability, labels
                if index % 10 == 0 or index == len(validation):
                    print(f"Stage1 OOF {fold + 1}/3 inferred {index}/{len(validation)} chips", flush=True)
            del stage1
        del samples
        if not all_x:
            raise ValueError("No OOF object proposals found")
        x = np.concatenate(all_x).astype(np.float32)
        targets = np.concatenate(all_targets).astype(np.float32)
        areas = np.concatenate(all_areas).astype(np.int64)
        del all_x, all_targets, all_areas
        if not np.isfinite(targets).all() or np.any(areas <= 0) or np.any((targets < 0) | (targets > 1)):
            raise ValueError("Invalid OOF object target or area")
        np.savez_compressed(args.output / "object_oof_rows.npz", x=x, y=targets, area=areas,
                            names=np.asarray(object_names),
                            chip_id=np.asarray([row["chip_id"] for row in object_rows]),
                            fold=np.asarray([row["fold"] for row in object_rows], np.int8),
                            object_id=np.asarray([row["object_id"] for row in object_rows], np.int32))
        save_json(args.output / "object_oof_rows.json", object_rows)
        save_json(args.output / "features.json", object_names)
        print(f"Fitting object regressor on {len(targets)} OOF objects, {x.shape[1]} features", flush=True)
        regressor = CatBoostRegressor(**object_config)
        regressor.fit(Pool(x, targets, weight=np.sqrt(areas).astype(np.float32), feature_names=object_names))
        model_path = args.output / "model.cbm"
        regressor.save_model(str(model_path))
        provenance["model_sha256"] = sha256(model_path)
        record.update(stage1_models=stage1_records, object_rows=len(targets),
                      object_features=x.shape[1], model_sha256=provenance["model_sha256"],
                      true_burn_fraction_mean=float(targets.mean()),
                      zero_burn_objects=int((targets == 0).sum()))
        del x, targets, areas
        report = calibration(args, calibration_ids, feature_module, objects, regressor, object_names, provenance)
        record.update(status="complete", elapsed_seconds=time.perf_counter() - started,
                      calibration_metrics=report["pooled"],
                      selected_object_threshold=report["decision"]["object_threshold"])
        save_json(args.output / "training.json", record)
        print(json.dumps({"status": "complete", "calibration": report["pooled"],
                          "object_threshold": record["selected_object_threshold"],
                          "elapsed_seconds": record["elapsed_seconds"]}), flush=True)
    except Exception as error:
        record.update(status="failed", error=f"{type(error).__name__}: {error}",
                      elapsed_seconds=time.perf_counter() - started)
        save_json(args.output / "training.json", record)
        raise


if __name__ == "__main__":
    main()
