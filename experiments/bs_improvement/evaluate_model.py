"""Full-chip BS calibration or frozen-decision evaluation; never trains a model."""
import argparse
import hashlib
import importlib
import json
from pathlib import Path
import re
import sys
import time

import numpy as np
from catboost import CatBoostClassifier
from scipy.ndimage import label


DEFAULT_SOURCE = Path(__file__).resolve().parents[2] / "wildfire-07546" / "src"
ORIGINAL = {"threshold": 0.85, "minimum_component_pixels": 125,
            "connectivity": 8, "severity_weights": [2.0, 1.5, 1.0]}
THRESHOLDS = [0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.85, 0.9, 0.95, 0.98]
STRUCTURE = np.ones((3, 3), dtype=np.uint8)


def sha256(path):
    digest = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def save_json(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(value, ensure_ascii=False, indent=2,
                                    allow_nan=False), encoding="utf-8")
    temporary.replace(path)


def confusion(truth, prediction):
    return np.bincount((truth.astype(np.int64).ravel() * 4
                       + prediction.astype(np.int64).ravel()), minlength=16).reshape(4, 4)


def metrics(cm):
    cm = np.asarray(cm, dtype=np.int64)
    tp = int(cm[1:, 1:].sum())
    fp = int(cm[0, 1:].sum())
    fn = int(cm[1:, 0].sum())
    tn = int(cm[0, 0])
    union = tp + fp + fn
    burn_iou = tp / union if union else 1.0
    class_ious = []
    for cls in range(4):
        denominator = int(cm[cls, :].sum() + cm[:, cls].sum() - cm[cls, cls])
        class_ious.append(float(cm[cls, cls] / denominator) if denominator else 1.0)
    severity = float(np.mean(class_ious[1:]))
    contribution = 0.35 * burn_iou + 0.30 * severity
    return {"IoU_burn": burn_iou, "IoU_severity": class_ious[1:],
            "IoU_by_class": class_ious, "mIoU_sev": severity,
            "BS_score_contribution": contribution,
            "normalized_BS_quality": contribution / 0.65,
            "burn_precision": tp / (tp + fp) if tp + fp else None,
            "burn_recall": tp / (tp + fn) if tp + fn else None,
            "burn_tp": tp, "burn_fp": fp, "burn_fn": fn, "burn_tn": tn,
            "pixels": int(cm.sum()), "confusion_matrix": cm.tolist()}


def validate_decision(decision):
    if not 0 <= float(decision["threshold"]) <= 1:
        raise ValueError("Decision threshold must be between 0 and 1")
    minimum = decision["minimum_component_pixels"]
    if not isinstance(minimum, int) or minimum < 0:
        raise ValueError("minimum_component_pixels must be a non-negative integer")
    if decision.get("connectivity") != 8:
        raise ValueError("Only 8-connected component filtering is supported")
    weights = np.asarray(decision["severity_weights"], dtype=np.float32)
    if weights.shape != (3,) or not np.isfinite(weights).all() or np.any(weights <= 0):
        raise ValueError("Expected three positive, finite severity weights")


def classify(probabilities, burn_probability, shape, decision):
    mask = (burn_probability >= np.float32(decision["threshold"])).reshape(shape)
    minimum = decision["minimum_component_pixels"]
    if minimum:
        components, _ = label(mask, structure=STRUCTURE)
        sizes = np.bincount(components.ravel())
        mask &= sizes[components] >= minimum
    weighted = probabilities[:, 1:] * np.asarray(decision["severity_weights"], np.float32)
    severity = (1 + weighted.argmax(axis=1)).reshape(shape)
    return np.where(mask, severity, 0).astype(np.uint8)


def parse_args(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, required=True)
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--split", choices=["calibration", "holdout"], required=True)
    parser.add_argument("--model", type=Path, required=True)
    parser.add_argument("--kind", choices=["multiclass", "binary"], required=True)
    parser.add_argument("--severity-model", type=Path)
    parser.add_argument("--predictions", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--source", type=Path, default=DEFAULT_SOURCE)
    parser.add_argument("--threads", type=int, default=8)
    action = parser.add_mutually_exclusive_group(required=True)
    action.add_argument("--calibrate", action="store_true")
    action.add_argument("--decision", type=Path)
    args = parser.parse_args(argv)
    if args.calibrate and args.split != "calibration":
        parser.error("--calibrate is permitted only with --split calibration")
    if args.kind == "binary" and args.severity_model is None:
        parser.error("--severity-model is required for a binary burn model")
    if args.kind == "multiclass" and args.severity_model is not None:
        parser.error("--severity-model is only supported for --kind binary")
    if args.threads < 1:
        parser.error("--threads must be positive")
    return args


def read_manifest(path, split):
    manifest = json.loads(path.read_text(encoding="utf-8-sig"))
    parts = {}
    for name in ["train", "calibration", "holdout"]:
        ids = manifest[name]
        if not isinstance(ids, list) or not ids or len(set(ids)) != len(ids):
            raise ValueError(f"Invalid or empty {name} ID list")
        if any(not isinstance(cid, str) or not re.fullmatch(r"[A-Za-z0-9_-]+", cid)
               for cid in ids):
            raise ValueError(f"Unsafe chip ID in {name}")
        parts[name] = set(ids)
    if any(parts[a] & parts[b] for a, b in
           [("train", "calibration"), ("train", "holdout"), ("calibration", "holdout")]):
        raise ValueError("Manifest partitions must be disjoint")
    return manifest[split]


def load_cached(path):
    with np.load(path, allow_pickle=False) as archive:
        probability = archive["probabilities"]
        truth = archive["y"]
        burn = archive["burn_probability"]
    if (truth.dtype != np.uint8 or truth.shape != (512, 512)
            or probability.dtype != np.float32 or probability.shape != (truth.size, 4)
            or burn.dtype != np.float32 or burn.shape != (truth.size,)
            or not np.isfinite(probability).all() or not np.isfinite(burn).all()
            or not np.isin(truth, [0, 1, 2, 3]).all()
            or np.any(probability < 0) or np.any(probability > 1)
            or np.any(burn < 0) or np.any(burn > 1)):
        raise ValueError(f"Invalid probability cache: {path}")
    return probability, burn, truth


def prepare_predictions(args, ids, feature_module, provenance):
    input_metadata = []
    for cid in ids:
        for folder, suffix in feature_module.PATHS.values():
            path = args.data / folder / (cid + suffix)
            stat = path.stat()
            input_metadata.append((str(path.resolve()), stat.st_size, stat.st_mtime_ns))
    data_signature = hashlib.sha256(json.dumps(input_metadata).encode("utf-8")).hexdigest()
    identity = {"cache_version": 1, "provenance": provenance, "split": args.split,
                "chip_ids": ids, "kind": args.kind, "input_signature": data_signature}
    args.predictions.mkdir(parents=True, exist_ok=True)
    meta_path = args.predictions / "meta.json"
    if meta_path.exists():
        if json.loads(meta_path.read_text(encoding="utf-8")) != identity:
            raise ValueError("Probability cache identity changed; use a new --predictions directory")
    else:
        if any(args.predictions.glob("*.npz")):
            raise ValueError("Unidentified probability cache; use a new --predictions directory")
        save_json(meta_path, identity)
    model = CatBoostClassifier()
    model.load_model(str(args.model))
    expected_classes = [0, 1] if args.kind == "binary" else [0, 1, 2, 3]
    if not np.array_equal(model.classes_, expected_classes):
        raise ValueError(f"Unexpected model classes: {model.classes_}")
    severity_model = None
    if args.kind == "binary":
        severity_model = CatBoostClassifier()
        severity_model.load_model(str(args.severity_model))
        if not np.array_equal(severity_model.classes_, [0, 1, 2, 3]):
            raise ValueError("Severity model must provide probabilities for classes 0, 1, 2, 3")
    reused = 0
    for index, cid in enumerate(ids):
        destination = args.predictions / (cid + ".npz")
        if destination.exists():
            load_cached(destination)
            reused += 1
            continue
        data = feature_module.load(args.data, cid, labelled=True)
        truth = data["mask"][0].astype(np.uint8)
        if truth.shape != (512, 512):
            raise ValueError(f"Unexpected mask dimensions for {cid}: {truth.shape}")
        x, names = feature_module.features(data)
        if x.shape != (truth.size, len(model.feature_names_)) or list(model.feature_names_) != names:
            raise ValueError(f"Model / feature mismatch for {cid}")
        model_probability = model.predict_proba(x, thread_count=args.threads).astype(np.float32)
        if severity_model is None:
            probability = model_probability
            burn = np.float32(1) - probability[:, 0]
        else:
            if list(severity_model.feature_names_) != names:
                raise ValueError("Severity model / feature mismatch")
            burn = model_probability[:, 1]
            probability = severity_model.predict_proba(x, thread_count=args.threads).astype(np.float32)
        temporary = destination.with_suffix(".npz.tmp")
        with temporary.open("wb") as stream:
            np.savez_compressed(stream, probabilities=probability, burn_probability=burn, y=truth)
        temporary.replace(destination)
        load_cached(destination)
        del data, x, probability, model_probability, burn, truth
        print(f"Predicted {index + 1}/{len(ids)}: {cid}", flush=True)
    return reused


def calibration_grid(ids, predictions):
    configs = [{"threshold": threshold, "minimum_component_pixels": minimum,
                "connectivity": 8, "severity_weights": weights}
               for threshold in THRESHOLDS for minimum in [0, 25, 125]
               for weights in [[1.0, 1.0, 1.0], [2.0, 1.5, 1.0]]]
    totals = np.zeros((len(configs), 4, 4), dtype=np.int64)
    for index, cid in enumerate(ids):
        probability, burn, truth = load_cached(predictions / (cid + ".npz"))
        severities = [(1 + (probability[:, 1:] * np.asarray(weights, np.float32)).argmax(axis=1))
                      .reshape(truth.shape) for weights in [[1, 1, 1], [2, 1.5, 1]]]
        config_index = 0
        for threshold in THRESHOLDS:
            burning = (burn >= np.float32(threshold)).reshape(truth.shape)
            components, _ = label(burning, structure=STRUCTURE)
            sizes = np.bincount(components.ravel())
            for minimum in [0, 25, 125]:
                mask = burning if minimum == 0 else burning & (sizes[components] >= minimum)
                for severity in severities:
                    totals[config_index] += confusion(truth, np.where(mask, severity, 0))
                    config_index += 1
        print(f"Calibration grid {index + 1}/{len(ids)}: {cid}", flush=True)
    results = [{"decision": config, **metrics(cm)} for config, cm in zip(configs, totals)]

    def preference(index):
        config = configs[index]
        return (-results[index]["BS_score_contribution"],
                abs(config["threshold"] - ORIGINAL["threshold"]),
                abs(config["minimum_component_pixels"] - ORIGINAL["minimum_component_pixels"]),
                sum(abs(a - b) for a, b in zip(config["severity_weights"], ORIGINAL["severity_weights"])),
                index)

    best_index = min(range(len(results)), key=preference)
    original_index = next(i for i, config in enumerate(configs) if config == ORIGINAL)
    return configs[best_index], results, results[original_index]


def evaluate_decision(ids, predictions, decision):
    total = np.zeros((4, 4), dtype=np.int64)
    per_chip = []
    for cid in ids:
        probability, burn, truth = load_cached(predictions / (cid + ".npz"))
        prediction = classify(probability, burn, truth.shape, decision)
        cm = confusion(truth, prediction)
        total += cm
        per_chip.append({"chip_id": cid, **metrics(cm)})
    return metrics(total), per_chip


def main(argv=None):
    start = time.perf_counter()
    args = parse_args(argv)
    ids = read_manifest(args.manifest, args.split)
    source = args.source.resolve()
    sys.path.insert(0, str(source))
    feature_module = importlib.import_module("wildfire.bs_features")
    expected_source = (source / "wildfire" / "bs_features.py").resolve()
    if Path(feature_module.__file__).resolve() != expected_source:
        raise ValueError("Imported feature module does not match --source")
    provenance = {"model_sha256": sha256(args.model),
                  "severity_model_sha256": sha256(args.severity_model) if args.severity_model else None,
                  "feature_source_sha256": sha256(expected_source),
                  "manifest_sha256": sha256(args.manifest)}
    if hasattr(feature_module, "BASE_SOURCE_FILE"):
        provenance["base_feature_source_sha256"] = sha256(feature_module.BASE_SOURCE_FILE)
    decision = None
    if args.decision:
        decision = json.loads(args.decision.read_text(encoding="utf-8-sig"))
        validate_decision(decision)
        if decision.get("selected_on") != "calibration" or decision.get("kind") != args.kind:
            raise ValueError("Decision must be frozen on calibration for the matching model kind")
        if decision.get("provenance") != provenance:
            raise ValueError("Frozen decision provenance does not match models, features or manifest")
    reused = prepare_predictions(args, ids, feature_module, provenance)
    inference_seconds = time.perf_counter() - start
    original = None
    if args.calibrate:
        config, grid, original = calibration_grid(ids, args.predictions)
        decision = {**config, "kind": args.kind, "selected_on": "calibration",
                    "selection_metric": "0.35 IoU_burn + 0.30 mIoU_sev",
                    "provenance": provenance, "calibration_chip_ids": ids,
                    "tie_break": "Equal score: nearest original threshold, then minimum size, then weights; then grid order."}
        save_json(args.output / "all_grid.json", grid)
    pooled, per_chip = evaluate_decision(ids, args.predictions, decision)
    if args.calibrate:
        decision["calibration_metrics"] = pooled
        save_json(args.output / "decisions.json", decision)
    elapsed = time.perf_counter() - start
    report = {"split": args.split, "kind": args.kind, "chips": len(ids),
              "decision": decision, "pooled": pooled, "per_chip": per_chip,
              "original_fixed_configuration": original,
              "cache_reused_chips": reused, "prediction_seconds": inference_seconds,
              "evaluation_seconds": elapsed - inference_seconds, "elapsed_seconds": elapsed,
              "provenance": provenance,
              "warning": "Calibration scores are selection scores, not independent test scores."
              if args.calibrate else "Frozen calibration decision applied without tuning on this split."}
    save_json(args.output / "metrics.json", report)
    print(json.dumps({"split": args.split, "chips": len(ids), "pooled": pooled,
                      "elapsed_seconds": elapsed}, ensure_ascii=False), flush=True)


if __name__ == "__main__":
    main()
