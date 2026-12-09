"""Apply a frozen object filter once to holdout; no training or threshold search."""

from __future__ import annotations

import argparse
import importlib
import json
from pathlib import Path
import sys
import time

import numpy as np
from catboost import CatBoostClassifier, CatBoostRegressor

from evaluate_model import (
    DEFAULT_SOURCE, classify, confusion, load_cached, metrics, prepare_predictions,
    read_manifest, save_json, sha256, validate_decision,
)
import object_features


HERE = Path(__file__).resolve().parent


def validate_frozen_decision(decision, expected_provenance, calibration_ids):
    if decision.get("kind") != "object_filter" or decision.get("selected_on") != "calibration":
        raise ValueError("An object-filter decision frozen on calibration is required")
    if decision.get("calibration_chip_ids") != list(calibration_ids):
        raise ValueError("Frozen decision calibration IDs differ from this manifest")
    if decision.get("object_score_clip") != [0, 1]:
        raise ValueError("Expected the frozen object score clipping rule [0,1]")
    cutoff = decision.get("object_threshold")
    if not isinstance(cutoff, (int, float)) or not np.isfinite(cutoff) or not 0 <= cutoff <= 1:
        raise ValueError("Frozen object threshold must be finite and between 0 and 1")
    validate_decision(decision["base_decision"])
    actual = decision.get("provenance", {})
    for key, expected in expected_provenance.items():
        if actual.get(key) != expected:
            raise ValueError(f"Frozen object decision provenance mismatch: {key}")


def validate_cache_metadata(metadata, holdout_ids, baseline_provenance):
    if metadata.get("cache_version") != 1 or metadata.get("kind") != "multiclass":
        raise ValueError("Expected a version-1 multiclass baseline prediction cache")
    if metadata.get("split") != "holdout" or metadata.get("chip_ids") != list(holdout_ids):
        raise ValueError("Prediction cache must contain exactly the manifest holdout split")
    if metadata.get("provenance") != baseline_provenance:
        raise ValueError("Prediction cache model/source/manifest hashes do not match the frozen baseline")
    if not isinstance(metadata.get("input_signature"), str):
        raise ValueError("Prediction cache is missing its input signature")


def filter_objects(labels, object_ids, scores, probabilities, decision):
    """Remove whole objects while preserving the frozen baseline severity classes."""
    labels = np.asarray(labels)
    object_ids = np.asarray(object_ids)
    probability = np.asarray(probabilities, dtype=np.float32)
    raw_scores = np.asarray(scores)
    if labels.ndim != 2 or labels.dtype.kind not in "iu" or np.any(labels < 0):
        raise ValueError("Expected a nonnegative integer object-label raster")
    if object_ids.ndim != 1 or object_ids.dtype.kind not in "iu" or np.any(object_ids <= 0):
        raise ValueError("Expected a one-dimensional array of positive object IDs")
    if np.unique(object_ids).size != object_ids.size or np.any(object_ids > labels.max(initial=0)):
        raise ValueError("Invalid or duplicate object IDs")
    present = np.unique(labels)
    if not np.array_equal(np.sort(object_ids), present[present > 0]):
        raise ValueError("Object IDs do not match the retained labels")
    if raw_scores.shape != (object_ids.size,) or not np.isfinite(raw_scores).all():
        raise ValueError("Expected one finite score for each retained object")
    if probability.shape != (labels.size, 4) or not np.isfinite(probability).all():
        raise ValueError("Expected finite class probabilities[N,4]")
    # Keep the same clipping and float32 comparison order as calibration.
    clipped = np.clip(raw_scores, 0, 1).astype(np.float32)
    accepted = np.zeros(int(labels.max(initial=0)) + 1, dtype=np.bool_)
    accepted[object_ids[clipped >= np.float32(decision["object_threshold"])]] = True
    severity = 1 + (probability[:, 1:] * np.asarray(decision["base_decision"]["severity_weights"], np.float32)).argmax(axis=1)
    predicted = np.where(accepted[labels], severity.reshape(labels.shape), 0).astype(np.uint8)
    baseline = np.where(labels > 0, severity.reshape(labels.shape), 0).astype(np.uint8)
    return predicted, baseline, clipped


def parse_args(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("data", "manifest", "predictions", "object-model", "decision", "output"):
        parser.add_argument("--" + name, type=Path, required=True)
    parser.add_argument("--base-model", type=Path, default=HERE / "runs" / "cpu_baseline" / "model.cbm")
    parser.add_argument("--threads", type=int, default=8)
    args = parser.parse_args(argv)
    if args.threads < 1:
        parser.error("--threads must be positive")
    return args


def main(argv=None):
    started = time.perf_counter()
    args = parse_args(argv)
    # This validates partition IDs only. No raster or target is read until all
    # frozen-decision and model provenance checks below have passed.
    holdout_ids = read_manifest(args.manifest, "holdout")
    manifest = json.loads(args.manifest.read_text(encoding="utf-8-sig"))
    decision = json.loads(args.decision.read_text(encoding="utf-8-sig"))
    base_training_path = args.base_model.parent / "training.json"
    object_training_path = args.object_model.parent / "training.json"
    base_training = json.loads(base_training_path.read_text(encoding="utf-8"))
    object_training = json.loads(object_training_path.read_text(encoding="utf-8"))
    feature_path = (DEFAULT_SOURCE / "wildfire" / "bs_features.py").resolve()
    object_feature_path = Path(object_features.__file__).resolve()
    expected_provenance = {
        "base_model_sha256": sha256(args.base_model),
        "model_sha256": sha256(args.object_model),
        "feature_source_sha256": sha256(feature_path),
        "object_feature_source_sha256": sha256(object_feature_path),
        "manifest_sha256": sha256(args.manifest),
        "orchestrator_source_sha256": sha256(HERE / "object_experiment.py"),
    }
    validate_frozen_decision(decision, expected_provenance, manifest["calibration"])
    if (base_training.get("status") != "complete" or base_training.get("variant") != "baseline"
            or base_training.get("model_sha256") != expected_provenance["base_model_sha256"]
            or base_training.get("train_ids") != manifest["train"]
            or base_training.get("manifest", {}).get("sha256") != expected_provenance["manifest_sha256"]):
        raise ValueError("Baseline training record does not match the frozen fitting split/model")
    if (object_training.get("status") != "complete" or object_training.get("kind") != "object_filter"
            or object_training.get("model_sha256") != expected_provenance["model_sha256"]
            or object_training.get("train_ids") != manifest["train"]
            or object_training.get("calibration_ids") != manifest["calibration"]
            or object_training.get("proposal") != decision["base_decision"]
            or object_training.get("provenance") != decision["provenance"]):
        raise ValueError("Object training record does not match the frozen model/decision/splits")
    if object_training.get("selected_object_threshold") != decision["object_threshold"]:
        raise ValueError("Object threshold differs from the completed calibration record")
    baseline_provenance = {
        "model_sha256": expected_provenance["base_model_sha256"], "severity_model_sha256": None,
        "feature_source_sha256": expected_provenance["feature_source_sha256"],
        "manifest_sha256": expected_provenance["manifest_sha256"],
    }
    meta_path = args.predictions / "meta.json"
    if meta_path.exists():
        validate_cache_metadata(json.loads(meta_path.read_text(encoding="utf-8")), holdout_ids, baseline_provenance)
    elif args.predictions.exists() and any(args.predictions.iterdir()):
        raise ValueError("Prediction directory is nonempty but has no provenance metadata")
    unexpected = {path.stem for path in args.predictions.glob("*.npz")} - set(holdout_ids)
    if unexpected:
        raise ValueError("Prediction directory contains chips outside the holdout split")
    if args.output.exists() and (not args.output.is_dir() or any(args.output.iterdir())):
        raise FileExistsError("Output must be a new or empty directory")
    regressor = CatBoostRegressor()
    regressor.load_model(str(args.object_model))
    names_path = args.object_model.parent / "features.json"
    names = json.loads(names_path.read_text(encoding="utf-8"))
    if names != regressor.feature_names_ or names != object_features.feature_names():
        raise ValueError("Object model feature names do not match the current extraction schema")
    baseline_model = CatBoostClassifier()
    baseline_model.load_model(str(args.base_model))
    base_names = json.loads((args.base_model.parent / "features.json").read_text(encoding="utf-8"))
    if list(baseline_model.classes_) != [0, 1, 2, 3] or baseline_model.feature_names_ != base_names or len(base_names) != 95:
        raise ValueError("Expected the original 95-feature four-class baseline model")
    del baseline_model
    sys.path.insert(0, str(DEFAULT_SOURCE.resolve()))
    feature_module = importlib.import_module("wildfire.bs_features")
    if Path(feature_module.__file__).resolve() != feature_path:
        raise ValueError("Loaded an unexpected BS feature module")
    args.output.mkdir(parents=True, exist_ok=True)
    run = {
        "status": "running", "split": "holdout", "kind": "object_filter", "chips": len(holdout_ids),
        "decision": decision, "provenance": expected_provenance,
        "source_hashes": {
            "decision_sha256": sha256(args.decision), "base_training_sha256": sha256(base_training_path),
            "object_training_sha256": sha256(object_training_path), "object_features_names_sha256": sha256(names_path),
            "evaluator_sha256": sha256(Path(__file__)), "pixel_evaluator_sha256": sha256(HERE / "evaluate_model.py"),
        },
        "warning": "Frozen calibration decision; no holdout tuning. This is the reserved 2024 development comparison, not the organizer private test.",
    }
    with (args.output / "run.json").open("x", encoding="utf-8") as stream:
        json.dump(run, stream, ensure_ascii=False, indent=2)
        stream.write("\n")
    try:
        prediction_args = argparse.Namespace(
            data=args.data, predictions=args.predictions, model=args.base_model,
            severity_model=None, kind="multiclass", split="holdout", threads=args.threads,
        )
        # This is the first point that may read holdout rasters/labels. Missing
        # probabilities are inferred, while identified cached chips are reused.
        reused = prepare_predictions(prediction_args, holdout_ids, feature_module, baseline_provenance)
        validate_cache_metadata(json.loads(meta_path.read_text(encoding="utf-8")), holdout_ids, baseline_provenance)
        run["source_hashes"]["prediction_cache_metadata_sha256"] = sha256(meta_path)
        run["prediction_seconds"] = time.perf_counter() - started
        total = np.zeros((4, 4), np.int64)
        baseline_total = np.zeros((4, 4), np.int64)
        per_chip, baseline_per_chip, object_counts = [], [], []
        proposal = decision["base_decision"]
        for index, chip in enumerate(holdout_ids, 1):
            probability, burn, truth = load_cached(args.predictions / f"{chip}.npz")
            if not np.array_equal(burn, np.float32(1) - probability[:, 0]):
                raise ValueError(f"{chip}: cached burn probability is not the frozen baseline 1-p0")
            raw = feature_module.load(args.data, chip, labelled=False)
            labels, object_ids, x, current_names = object_features.extract_objects(
                raw, probability, threshold=proposal["threshold"], minimum_pixels=proposal["minimum_component_pixels"],
            )
            if current_names != names or labels.shape != truth.shape:
                raise ValueError(f"{chip}: unexpected object feature schema or dimensions")
            scores = regressor.predict(x, thread_count=args.threads) if len(object_ids) else np.empty(0, np.float32)
            prediction, baseline, clipped = filter_objects(labels, object_ids, scores, probability, decision)
            if not np.array_equal(baseline, classify(probability, burn, truth.shape, proposal)):
                raise ValueError(f"{chip}: object proposals differ from the frozen baseline decision")
            cm, baseline_cm = confusion(truth, prediction), confusion(truth, baseline)
            total += cm
            baseline_total += baseline_cm
            per_chip.append({"chip_id": chip, **metrics(cm)})
            baseline_per_chip.append({"chip_id": chip, **metrics(baseline_cm)})
            object_counts.append({
                "chip_id": chip, "objects": len(object_ids),
                "kept": int((clipped >= np.float32(decision["object_threshold"])).sum()),
                "removed_pixels": int(np.count_nonzero(baseline) - np.count_nonzero(prediction)),
            })
            del raw, x, labels, object_ids, probability, burn, truth, prediction, baseline
            print(f"Frozen object holdout {index}/{len(holdout_ids)}: {chip}", flush=True)
        pooled, baseline_pooled = metrics(total), metrics(baseline_total)
        report = {
            **run, "status": "complete", "pooled": pooled, "per_chip": per_chip,
            "baseline_pooled": baseline_pooled, "baseline_per_chip": baseline_per_chip,
            "object_counts": object_counts, "cache_reused_chips": reused,
            "delta_BS_score_contribution": pooled["BS_score_contribution"] - baseline_pooled["BS_score_contribution"],
            "elapsed_seconds": time.perf_counter() - started,
        }
        save_json(args.output / "metrics.json", report)
        save_json(args.output / "per_chip.json", per_chip)
        save_json(args.output / "decisions.json", decision)
        run.update(status="complete", elapsed_seconds=report["elapsed_seconds"])
        save_json(args.output / "run.json", run)
        print(json.dumps({"split": "holdout", "pooled": pooled, "baseline_pooled": baseline_pooled,
                          "delta_BS_score_contribution": report["delta_BS_score_contribution"]}, ensure_ascii=False), flush=True)
        return report
    except Exception as exc:
        run.update(status="failed", error=f"{type(exc).__name__}: {exc}", elapsed_seconds=time.perf_counter() - started)
        save_json(args.output / "run.json", run)
        raise


if __name__ == "__main__":
    main()
