"""Portable offline inference from the two frozen CatBoost models."""
import csv
import json
import os
import tempfile
from pathlib import Path
import numpy as np
from catboost import CatBoostClassifier, CatBoostRegressor
from . import af_features, bs_features
from .postprocess import classify
from .rle import encode, decode
from .submission import read_manifests, sha256, validate


def run(data, output, package_root, threads=8, overwrite=False, reference=None,
        bs_model_root=None, bs_object_model_root=None, bs_decision=None,
        model_version=None):
    data, output, package_root = Path(data).resolve(), Path(output).resolve(), Path(package_root).resolve()
    if threads < 1:
        raise ValueError("threads must be positive")
    report_path = output.with_suffix(".validation.json")
    areas_path = output.with_suffix(".bs_areas.csv")
    protected = [data / "meta.csv", data / "sample_submission.csv", package_root / "reference/submission.csv"]
    if reference is not None:
        protected.append(Path(reference).resolve())
    for path in (output, report_path, areas_path):
        if path in protected:
            raise ValueError(f"Cannot overwrite an input/reference file: {path}")
        if path.exists() and not overwrite:
            raise FileExistsError(f"Output exists: {path}. Use --overwrite or another output path.")
    metadata, keys = read_manifests(data)
    manifest = json.loads((package_root / "model_manifest.json").read_text(encoding="utf-8"))
    for relative, expected in manifest.items():
        if sha256(package_root / relative) != expected:
            raise ValueError(f"Model/config integrity check failed: {relative}")
    config = json.loads((package_root / "config.json").read_text(encoding="utf-8"))
    if config["bs"]["connectivity"] != 8:
        raise ValueError("This release supports the frozen 8-connected rule only")
    models = {}
    for kind in ("af", "bs"):
        model = CatBoostClassifier()
        model_root = Path(bs_model_root).resolve() if kind == "bs" and bs_model_root else package_root / "models" / kind
        model.load_model(str(model_root / "model.cbm"))
        expected = json.loads((model_root / "features.json").read_text(encoding="utf-8"))
        if model.feature_names_ != expected or len(expected) != config[kind]["features"]:
            raise ValueError(f"Feature manifest mismatch for {kind}")
        models[kind] = model
    object_model = None
    object_features = None
    object_config = None
    if bs_object_model_root:
        object_root = Path(bs_object_model_root).resolve()
        object_model = CatBoostRegressor()
        object_model.load_model(str(object_root / "model.cbm"))
        object_expected = json.loads((object_root / "features.json").read_text(encoding="utf-8"))
        from . import object_features as object_features_module
        if object_model.feature_names_ != object_expected:
            raise ValueError("Feature manifest mismatch for BS object model")
        object_features = object_features_module
        object_config = bs_decision or {}
    predictions, areas = {}, []
    chip_ids = list(dict.fromkeys(cid for cid, _ in keys))
    for index, cid in enumerate(chip_ids, 1):
        meta = metadata[cid]
        kind = meta["kind"]
        shape = (int(meta["height"]), int(meta["width"]))
        if kind == "af":
            a, b, _ = af_features.read_chip(data / "af", cid, labelled=False)
            if a.shape[1:] != shape:
                raise ValueError(f"Raster dimensions differ from metadata: {cid}")
            x, names = af_features.features(a, b)
        else:
            layers = bs_features.load(data / "bs", cid, labelled=False)
            if any(layer.shape[1:] != shape for layer in layers.values()):
                raise ValueError(f"Raster dimensions differ from metadata: {cid}")
            x, names = bs_features.features(layers)
        if names != models[kind].feature_names_:
            raise ValueError(f"Computed feature order differs from model: {cid}")
        probabilities = models[kind].predict_proba(x, thread_count=threads).astype(np.float32)
        if kind == "af":
            result = (probabilities[:, 1] >= config["af"]["threshold"]).astype(np.uint8).reshape(shape)
        else:
            decision = dict(config["bs"])
            if object_config:
                decision.update(object_config.get("base_decision", {}))
            result = classify(probabilities, shape, decision)
            if object_model is not None:
                labels, object_ids, object_x, object_names = object_features.extract_objects(
                    layers,
                    probabilities,
                    threshold=float(decision["threshold"]),
                    minimum_pixels=int(decision["minimum_component_pixels"]),
                )
                if object_names != object_model.feature_names_:
                    raise ValueError(f"Computed object feature order differs from model: {cid}")
                if object_ids.size:
                    object_scores = np.asarray(object_model.predict(object_x, thread_count=threads)).reshape(-1)
                    object_threshold = float(object_config.get("object_threshold", 0.4))
                    for object_id, score in zip(object_ids, object_scores):
                        if float(score) < object_threshold:
                            result[labels == object_id] = 0
        for cls in ([1] if kind == "af" else [1, 2, 3]):
            binary = (result == cls).astype(np.uint8)
            text = encode(binary)
            if not np.array_equal(binary, decode(text, shape)):
                raise RuntimeError(f"RLE round-trip failed: {cid}, class {cls}")
            predictions[cid, cls] = text
        if kind == "bs":
            hectares = [int((result == cls).sum()) * float(meta["gsd"]) ** 2 / 10000 for cls in (1, 2, 3)]
            areas.append([cid, *hectares, sum(hectares)])
        if index % 10 == 0 or index == len(chip_ids):
            print(f"Processed {index}/{len(chip_ids)} chips", flush=True)
    output.parent.mkdir(parents=True, exist_ok=True)
    temporary = None
    try:
        # Validate the complete temporary CSV before replacing the requested output.
        with tempfile.NamedTemporaryFile(mode="w", encoding="utf-8", newline="", dir=output.parent, suffix=".csv", delete=False) as stream:
            temporary = Path(stream.name)
            writer = csv.writer(stream, quoting=csv.QUOTE_NONNUMERIC)
            writer.writerow(["chip_id", "class_id", "rle"])
            writer.writerows((cid, cls, predictions[cid, cls]) for cid, cls in keys)
        checks = validate(temporary, metadata, keys)
        checks.update(version=model_version or config["version"], model_config_hashes=manifest, mask_roundtrip=True)
        if bs_model_root:
            checks["bs_model_variant"] = "improved"
            checks["bs_model_hashes"] = {
                "pixel_model": sha256(Path(bs_model_root) / "model.cbm"),
                "pixel_features": sha256(Path(bs_model_root) / "features.json"),
            }
        if bs_object_model_root:
            checks["bs_object_model_hashes"] = {
                "model": sha256(Path(bs_object_model_root) / "model.cbm"),
                "features": sha256(Path(bs_object_model_root) / "features.json"),
            }
        if reference is not None:
            checks["reference_exact_match"] = sha256(temporary) == sha256(reference)
            if not checks["reference_exact_match"]:
                raise ValueError("Generated CSV differs from --reference; output was not replaced")
        os.replace(temporary, output)
        temporary = None
        with areas_path.open("w", encoding="utf-8", newline="") as stream:
            writer = csv.writer(stream)
            writer.writerow(["chip_id", "class_1_ha", "class_2_ha", "class_3_ha", "burn_total_ha"])
            writer.writerows(areas)
        report_path.write_text(json.dumps(checks, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
        return checks
    finally:
        if temporary is not None:
            temporary.unlink(missing_ok=True)
