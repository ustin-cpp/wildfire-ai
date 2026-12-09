"""Create an isolated submission with new BS predictions and preserved AF rows.

Decision settings must be chosen on labelled development data before this script
is run. This script performs no training, tuning, uploads, or test-label reads.
"""

from __future__ import annotations

import argparse
import csv
from datetime import datetime, timezone
import hashlib
import importlib.util
import json
from pathlib import Path
import shutil
import sys
import tempfile
import time


ROOT = Path(__file__).resolve().parents[2]
PACKAGE = ROOT / "wildfire-07546"


def sha256_file(path):
    digest = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def file_record(path):
    path = Path(path).resolve()
    return {"path": str(path), "sha256": sha256_file(path)}


def load_feature_module(source):
    """Load selected BS features without replacing the original wildfire package."""
    path = Path(source).resolve() / "wildfire" / "bs_features.py"
    spec = importlib.util.spec_from_file_location("candidate_bs_features", path)
    if spec is None or spec.loader is None:
        raise ImportError(f"Cannot load BS feature source: {path}")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def normalize_decision(document, kind):
    """Validate the calibration evaluator's flat decisions.json schema."""
    import math

    if not isinstance(document, dict):
        raise ValueError("Decision JSON must be an object")
    if document.get("kind", kind) != kind:
        raise ValueError("Decision kind differs from --kind")
    threshold = document.get("threshold")
    minimum = document.get("minimum_component_pixels", document.get("min_component_pixels"))
    if not isinstance(threshold, (int, float)) or isinstance(threshold, bool):
        raise ValueError("Decision threshold must be a finite number in [0, 1]")
    if not math.isfinite(threshold) or not 0 <= threshold <= 1:
        raise ValueError("Decision threshold must be a finite number in [0, 1]")
    if not isinstance(minimum, int) or isinstance(minimum, bool):
        raise ValueError("Decision minimum_component_pixels must be an integer")
    if ("minimum_component_pixels" in document and "min_component_pixels" in document
            and document["minimum_component_pixels"] != document["min_component_pixels"]):
        raise ValueError("Conflicting minimum component settings")
    if document.get("connectivity", 8) != 8:
        raise ValueError("Only the calibrated 8-connected component rule is supported")
    weights = document.get("severity_weights")
    if not isinstance(weights, list) or len(weights) != 3 or any(
        not isinstance(value, (int, float)) or isinstance(value, bool)
        or not math.isfinite(value) or value <= 0 for value in weights
    ):
        raise ValueError("Decision severity_weights must contain three finite positive numbers")
    return {
        "kind": kind, "threshold": float(threshold),
        "minimum_component_pixels": minimum, "connectivity": 8,
        "severity_weights": [float(value) for value in weights],
    }


def classify_decision(probabilities, shape, decision, burn_probability=None):
    """Apply the evaluator's float32 threshold, component and severity rules.

    probabilities always contains severity-model probabilities for classes 0..3.
    For a binary burn model, pass its positive-class probability separately.
    """
    import numpy as np
    from scipy.ndimage import label

    probabilities = np.asarray(probabilities, dtype=np.float32)
    pixels = int(np.prod(shape))
    if probabilities.shape != (pixels, 4):
        raise ValueError("Severity probabilities must have shape [height * width, 4]")
    if not np.isfinite(probabilities).all() or np.any((probabilities < 0) | (probabilities > 1)):
        raise ValueError("Invalid severity probabilities")
    if burn_probability is None:
        burned = np.float32(1) - probabilities[:, 0]
    else:
        burned = np.asarray(burn_probability, dtype=np.float32)
        if burned.shape != (pixels,) or not np.isfinite(burned).all() or np.any((burned < 0) | (burned > 1)):
            raise ValueError("Burn probabilities must be a finite [height * width] vector in [0, 1]")
    burning = (burned >= np.float32(decision["threshold"])).reshape(shape)
    minimum = decision["minimum_component_pixels"]
    if minimum > 0:
        components, _ = label(burning, structure=np.ones((3, 3)))
        sizes = np.bincount(components.ravel())
        burning &= sizes[components] >= minimum
    weights = np.asarray(decision["severity_weights"], dtype=np.float32)
    severity = (1 + (probabilities[:, 1:] * weights).argmax(axis=1)).reshape(shape)
    return np.where(burning, severity, 0).astype(np.uint8)


def parse_args(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", required=True, type=Path, help="Unlabelled test root with meta.csv, sample_submission.csv, bs/")
    parser.add_argument("--source", type=Path, default=PACKAGE / "src", help="Source directory containing wildfire/bs_features.py")
    parser.add_argument("--model", required=True, type=Path)
    parser.add_argument("--kind", required=True, choices=("multiclass", "binary"))
    parser.add_argument("--severity-model", type=Path, help="Four-class severity model; required only for binary")
    parser.add_argument("--decision", required=True, type=Path)
    parser.add_argument("--af-source", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path, help="New candidate CSV; existing paths are never overwritten")
    parser.add_argument("--threads", type=int, default=8)
    args = parser.parse_args(argv)
    if args.threads < 1:
        parser.error("--threads must be positive")
    if (args.kind == "binary") != (args.severity_model is not None):
        parser.error("--severity-model must be supplied for binary and omitted for multiclass")
    if args.output.suffix.lower() != ".csv":
        parser.error("--output must have a .csv suffix")
    return args


def main(argv=None):
    args = parse_args(argv)
    import catboost
    from catboost import CatBoostClassifier
    import numpy as np

    sys.path.insert(0, str(PACKAGE / "src"))
    from wildfire.rle import decode, encode
    from wildfire.submission import read_csv, read_manifests, validate

    started = time.perf_counter()
    started_utc = datetime.now(timezone.utc).isoformat()
    data = args.data.resolve()
    source_dir = args.source.resolve()
    model_path = args.model.resolve()
    severity_path = args.severity_model.resolve() if args.severity_model is not None else None
    decision_path = args.decision.resolve()
    af_source = args.af_source.resolve()
    output = args.output.resolve()
    report_path = output.with_suffix(".validation.json")
    areas_path = output.with_suffix(".bs_areas.csv")
    protected = {model_path, decision_path, af_source, data / "meta.csv", data / "sample_submission.csv"}
    if severity_path is not None:
        protected.add(severity_path)
    for path in (output, report_path, areas_path):
        if path in protected or path.is_relative_to(data) or path.is_relative_to(PACKAGE) or path.is_relative_to(source_dir):
            raise ValueError(f"Cannot write into inputs or the original release: {path}")
        if path.exists():
            raise FileExistsError(f"Output must be new: {path}")

    decision_record = file_record(decision_path)
    manifest_records = [file_record(data / "meta.csv"), file_record(data / "sample_submission.csv")]
    decision_document = json.loads(decision_path.read_text(encoding="utf-8-sig"))
    decision = normalize_decision(decision_document, args.kind)
    feature_source = file_record(source_dir / "wildfire/bs_features.py")
    expected_features_hash = decision_document.get("provenance", {}).get("feature_source_sha256")
    if expected_features_hash is not None and expected_features_hash != feature_source["sha256"]:
        raise ValueError("Feature code differs from the calibrated decision provenance")
    bs_features = load_feature_module(source_dir)
    base_source_file = getattr(bs_features, "BASE_SOURCE_FILE", None)
    base_feature_source = file_record(base_source_file) if base_source_file is not None else None
    expected_base_hash = decision_document.get("provenance", {}).get("base_feature_source_sha256")
    if expected_base_hash is not None and (base_feature_source is None or expected_base_hash != base_feature_source["sha256"]):
        raise ValueError("Base feature code differs from the calibrated decision provenance")

    # Metadata is used only for IDs, kind, dimensions, and pixel size. No test
    # geography, dates, or labels influence features or any decision setting.
    metadata, keys = read_manifests(data)
    af_checks = validate(af_source, metadata, keys)
    af_source_record = {"path": str(af_source), "sha256": af_checks["submission_sha256"]}
    predictions = {}
    for row in read_csv(af_source):
        cid = row["chip_id"]
        if metadata[cid]["kind"] == "af":
            predictions[cid, int(row["class_id"])] = row["rle"]
    expected_af = {(cid, cls) for cid, cls in keys if metadata[cid]["kind"] == "af"}
    if set(predictions) != expected_af:
        raise ValueError("AF source does not exactly cover the current test's AF keys")
    if sha256_file(af_source) != af_source_record["sha256"]:
        raise ValueError("AF source changed during validation")
    original_af_predictions = dict(predictions)
    print(f"Validated and preserved {len(expected_af)} AF rows", flush=True)

    model_record = file_record(model_path)
    model = CatBoostClassifier()
    model.load_model(str(model_path))
    expected_classes = [0, 1] if args.kind == "binary" else [0, 1, 2, 3]
    if list(model.classes_) != expected_classes:
        raise ValueError(f"Burn model must predict classes {expected_classes} in that order")
    model_features_record = file_record(model_path.parent / "features.json")
    model_feature_names = json.loads(Path(model_features_record["path"]).read_text(encoding="utf-8-sig"))
    if model.feature_names_ != model_feature_names:
        raise ValueError("Burn model feature names differ from its features.json")
    severity_model = model
    severity_record = None
    severity_features_record = None
    if severity_path is not None:
        severity_record = file_record(severity_path)
        severity_model = CatBoostClassifier()
        severity_model.load_model(str(severity_path))
        if list(severity_model.classes_) != [0, 1, 2, 3]:
            raise ValueError("Severity model must predict classes [0, 1, 2, 3] in that order")
        severity_features_record = file_record(severity_path.parent / "features.json")
        severity_feature_names = json.loads(Path(severity_features_record["path"]).read_text(encoding="utf-8-sig"))
        if severity_model.feature_names_ != severity_feature_names:
            raise ValueError("Severity model feature names differ from its features.json")
    if model.feature_names_ != severity_model.feature_names_:
        raise ValueError("Burn and severity models have different feature names/order")

    data_sources = []
    areas = []
    bs_ids = list(dict.fromkeys(cid for cid, _ in keys if metadata[cid]["kind"] == "bs"))
    if not bs_ids:
        raise ValueError("No BS chips found in the test manifest")
    for index, cid in enumerate(bs_ids, 1):
        meta = metadata[cid]
        shape = (int(meta["height"]), int(meta["width"]))
        chip_sources = {}
        for name, (folder, suffix) in bs_features.PATHS.items():
            if name != "mask":
                chip_sources[name] = file_record(data / "bs" / folder / (cid + suffix))
        layers = bs_features.load(data / "bs", cid, labelled=False)
        if any(layer.shape[1:] != shape for layer in layers.values()):
            raise ValueError(f"Raster dimensions differ from metadata: {cid}")
        features, names = bs_features.features(layers)
        if names != model.feature_names_:
            raise ValueError(f"Computed features differ from model names/order: {cid}")
        probabilities = np.asarray(model.predict_proba(features, thread_count=args.threads), dtype=np.float32)
        burn_probability = None
        if args.kind == "binary":
            if probabilities.shape != (features.shape[0], 2):
                raise ValueError(f"Invalid binary model output shape: {cid}")
            burn_probability = probabilities[:, 1]
            probabilities = np.asarray(severity_model.predict_proba(features, thread_count=args.threads), dtype=np.float32)
        result = classify_decision(probabilities, shape, decision, burn_probability)
        counts = []
        for cls in (1, 2, 3):
            binary = (result == cls).astype(np.uint8)
            rle = encode(binary)
            if not np.array_equal(binary, decode(rle, shape)):
                raise RuntimeError(f"RLE round-trip failed: {cid}, class {cls}")
            predictions[cid, cls] = rle
            counts.append(int(binary.sum()))
        hectares = [count * float(meta["gsd"]) ** 2 / 10000 for count in counts]
        areas.append([cid, *hectares, sum(hectares)])
        data_sources.append({"chip_id": cid, "rasters": chip_sources})
        del layers, features, probabilities, burn_probability, result, binary
        if index % 10 == 0 or index == len(bs_ids):
            print(f"Processed {index}/{len(bs_ids)} BS chips", flush=True)
    if set(predictions) != set(keys):
        raise ValueError("Candidate keys differ from the exact template keys")
    if any(predictions[key] != value for key, value in original_af_predictions.items()):
        raise RuntimeError("AF preservation check failed")

    # Check model identity again so recorded hashes describe the loaded inputs.
    for record in (model_record, severity_record, model_features_record,
                   severity_features_record, af_source_record, decision_record,
                   feature_source, base_feature_source, *manifest_records):
        if record is not None and sha256_file(record["path"]) != record["sha256"]:
            raise ValueError(f"Input changed during inference: {record['path']}")
    output.parent.mkdir(parents=True, exist_ok=True)
    temporary = None
    try:
        with tempfile.NamedTemporaryFile(mode="w", encoding="utf-8", newline="", dir=output.parent, suffix=".csv", delete=False) as stream:
            temporary = Path(stream.name)
            writer = csv.writer(stream, quoting=csv.QUOTE_NONNUMERIC)
            writer.writerow(["chip_id", "class_id", "rle"])
            writer.writerows((cid, cls, predictions[cid, cls]) for cid, cls in keys)
        checks = validate(temporary, metadata, keys)
        checks.update({
            "version": "bs-improvement-candidate-v1",
            "status": "validated_candidate_not_uploaded",
            "started_utc": started_utc,
            "completed_utc": datetime.now(timezone.utc).isoformat(),
            "runtime_seconds": time.perf_counter() - started,
            "output": str(output), "kind": args.kind, "threads": args.threads,
            "features": len(model.feature_names_), "feature_source": feature_source,
            "base_feature_source": base_feature_source,
            "mask_roundtrip": True, "template_order_preserved": True,
            "af_exactly_preserved": True, "af_source": af_source_record,
            "af_source_validation": af_checks,
            "model": model_record, "severity_model": severity_record,
            "model_features": model_features_record, "severity_model_features": severity_features_record,
            "decision": decision, "decision_document": decision_document,
            "decision_source": decision_record,
            "decision_origin_model_sha256": decision_document.get("provenance", {}).get("model_sha256"),
            "decision_origin_severity_model_sha256": decision_document.get("provenance", {}).get("severity_model_sha256"),
            "source_files": [file_record(Path(__file__)), feature_source,
                             *([base_feature_source] if base_feature_source is not None else []),
                             file_record(PACKAGE / "src/wildfire/rle.py"),
                             file_record(PACKAGE / "src/wildfire/submission.py")],
            "manifests": manifest_records,
            "bs_data_sources": data_sources,
            "versions": {"python": sys.version, "numpy": np.__version__, "catboost": catboost.__version__},
            "note": "Fresh BS inference with frozen development decisions. Actual inference models may be all-training-data refits and differ from the decision-origin development models; the frozen settings are not claimed to be optimized for the refitted models. AF rows copied from independently validated source. No competition score is measured here.",
        })
        # Exclusive creation prevents accidental overwrite even if a file is
        # created by another process after the initial path checks.
        with output.open("xb") as destination, temporary.open("rb") as source:
            shutil.copyfileobj(source, destination)
        with areas_path.open("x", encoding="utf-8", newline="") as stream:
            writer = csv.writer(stream)
            writer.writerow(["chip_id", "class_1_ha", "class_2_ha", "class_3_ha", "burn_total_ha"])
            writer.writerows(areas)
        checks["bs_areas_sha256"] = sha256_file(areas_path)
        if sha256_file(output) != checks["submission_sha256"]:
            raise RuntimeError("Published candidate differs from the validated temporary CSV")
        with report_path.open("x", encoding="utf-8") as stream:
            json.dump(checks, stream, ensure_ascii=False, indent=2)
            stream.write("\n")
        print(f"Validated candidate: {output} ({checks['runtime_seconds']:.1f} s)", flush=True)
        return 0
    finally:
        if temporary is not None:
            temporary.unlink(missing_ok=True)


if __name__ == "__main__":
    raise SystemExit(main())
