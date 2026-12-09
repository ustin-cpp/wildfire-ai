"""Evaluate official BAM-CD v2 on calibration scenes only, using CPU or Intel XPU.

No training, checkpoint downloads, or holdout inference are performed here.
Output folders are fresh; per-chip BAM probabilities survive later failures.
"""
import argparse
import gc
import hashlib
import json
from pathlib import Path
import sys
import time
import zipfile

import numpy as np


ROOT = Path(__file__).resolve().parents[2]
VENDOR = Path(__file__).resolve().parent / "vendor"
EXPECTED_COMMIT = "0efa4b37ca665259a69273b33b0d9f9e91421d3f"
INPUT_BANDS = ("B2", "B3", "B4", "B5", "B6", "B7", "B8A", "B11", "B12", "SCL")
PERMUTATION = [0, 1, 2, 3, 4, 5, 7, 8, 6]
ALPHAS = [0.0, 0.25, 0.5, 0.75, 1.0]
THRESHOLDS = [0.2, 0.35, 0.5, 0.65, 0.8, 0.85, 0.95]
WEIGHTS = [2.0, 1.5, 1.0]
ORIGINAL = {"alpha_bam": 0.0, "threshold": 0.85, "minimum_component_pixels": 125,
            "connectivity": 8, "severity_weights": WEIGHTS}


def digest(path):
    value = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for part in iter(lambda: stream.read(1024 * 1024), b""):
            value.update(part)
    return value.hexdigest()


def save_json(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(value, ensure_ascii=False, indent=2,
                                    allow_nan=False), encoding="utf-8")
    temporary.replace(path)


def parse_args(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ["data", "manifest", "weights", "baseline-predictions", "output"]:
        parser.add_argument("--" + name, type=Path, required=True)
    parser.add_argument("--device", choices=["cpu", "xpu"], default="xpu")
    parser.add_argument("--threads", type=int, default=4)
    parser.add_argument("--limit", type=int)
    parser.add_argument("--benchmark-only", action="store_true")
    args = parser.parse_args(argv)
    if args.threads < 1:
        parser.error("--threads must be positive")
    if args.limit is not None and not 1 <= args.limit <= 18:
        parser.error("--limit must be between 1 and 18")
    return args


def calibration_ids(path, limit=None):
    manifest = json.loads(path.read_text(encoding="utf-8-sig"))
    parts = [manifest.get(name) for name in ("train", "calibration", "holdout")]
    if any(not isinstance(part, list) or len(part) != len(set(part)) for part in parts):
        raise ValueError("Invalid split manifest")
    if any(set(parts[a]) & set(parts[b]) for a, b in [(0, 1), (0, 2), (1, 2)]):
        raise ValueError("Manifest splits overlap")
    ids = parts[1]
    if len(ids) != 18 or any(not isinstance(cid, str) or not cid.startswith("BS_tr_")
                             or not cid.removeprefix("BS_tr_").isdigit() for cid in ids):
        raise ValueError("Expected the frozen 18-scene BS calibration split")
    return ids[:limit] if limit is not None else ids


def preprocess(optical):
    """Match official upper-clamp scaling; negative finite DN is not modified."""
    selected = np.asarray(optical[PERMUTATION], dtype=np.float32)
    selected = np.nan_to_num(selected, nan=0.0, posinf=0.0, neginf=0.0)
    return np.ascontiguousarray(np.minimum(selected, np.float32(10000)) / np.float32(10000))


def load_optical(data, cid):
    import rasterio

    output = []
    diagnostics = {}
    for period in ("pre", "post"):
        path = data / f"sentinel2_{period}" / f"{cid}_Sentinel-2_{period}.tif"
        with rasterio.open(path) as raster:
            if raster.descriptions != INPUT_BANDS or raster.shape != (512, 512):
                raise ValueError(f"Wrong band order or shape: {path}")
            optical = raster.read()
        diagnostics[period] = {"nonfinite_values": int((~np.isfinite(optical[:9])).sum()),
                               "negative_values": int((optical[:9] < 0).sum()),
                               "above_10000_values": int((optical[:9] > 10000).sum())}
        output.append(preprocess(optical))
    return output[0], output[1], diagnostics


def verify_vendor():
    manifest_path = VENDOR / "manifest.json"
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    if manifest["commit"] != EXPECTED_COMMIT:
        raise ValueError("Unexpected vendor commit")
    for item in manifest["files"]:
        source = (VENDOR / item["path"]).resolve()
        if not source.is_relative_to(VENDOR.resolve()) or digest(source) != item["sha256"]:
            raise ValueError(f"Vendor source changed: {item['path']}")
    return {"commit": manifest["commit"], "manifest_sha256": digest(manifest_path),
            "files": manifest["files"]}


def synchronize(torch, device):
    if device == "xpu":
        torch.xpu.synchronize()


def predict_patch(torch, model, pre, post, device):
    pre_tensor = torch.from_numpy(np.ascontiguousarray(pre[None])).to(device)
    post_tensor = torch.from_numpy(np.ascontiguousarray(post[None])).to(device)
    with torch.inference_mode():
        logits = model(pre_tensor, post_tensor)
        if tuple(logits.shape) != (1, 2, 256, 256):
            raise ValueError(f"Unexpected BAM output shape: {tuple(logits.shape)}")
        probability = torch.softmax(logits.float(), dim=1)[0, 1].cpu().numpy().astype(np.float32)
    if not np.isfinite(probability).all() or np.any((probability < 0) | (probability > 1)):
        raise ValueError("Invalid BAM probabilities")
    return probability


def grid_configs():
    result = [{"alpha_bam": alpha, "threshold": threshold,
               "minimum_component_pixels": minimum, "connectivity": 8,
               "severity_weights": WEIGHTS}
              for alpha in ALPHAS for threshold in THRESHOLDS for minimum in [25, 125]]
    # Keep the original baseline as an explicit reference, also present in the grid.
    return [*result, dict(ORIGINAL)]


def evaluate_blends(args, ids, provenance, evaluator):
    configs = grid_configs()
    totals = np.zeros((len(configs), 4, 4), dtype=np.int64)
    chip_confusions = []
    for index, cid in enumerate(ids, 1):
        probability, base_burn, truth = evaluator.load_cached(args.baseline_predictions / (cid + ".npz"))
        with np.load(args.output / "predictions" / (cid + ".npz"), allow_pickle=False) as cached:
            bam_burn = cached["burn_probability"]
        if bam_burn.shape != (truth.size,) or bam_burn.dtype != np.float32:
            raise ValueError(f"Invalid BAM prediction cache: {cid}")
        per_config = []
        blends = {alpha: (np.float32(1 - alpha) * base_burn + np.float32(alpha) * bam_burn)
                  for alpha in ALPHAS}
        for number, config in enumerate(configs):
            prediction = evaluator.classify(probability, blends[config["alpha_bam"]], truth.shape, config)
            cm = evaluator.confusion(truth, prediction)
            totals[number] += cm
            per_config.append(cm)
        chip_confusions.append(per_config)
        print(f"Blend calibration {index}/{len(ids)}: {cid}", flush=True)
    grid = [{"decision": config, **evaluator.metrics(cm)} for config, cm in zip(configs, totals)]
    def preference(index):
        config = configs[index]
        return (-grid[index]["BS_score_contribution"], config["alpha_bam"],
                abs(config["threshold"] - ORIGINAL["threshold"]),
                abs(config["minimum_component_pixels"] - ORIGINAL["minimum_component_pixels"]), index)
    best = min(range(len(grid)), key=preference)
    frozen_base = next(item for item in grid if item['decision']['alpha_bam'] == 0.0
                       and item['decision']['threshold'] == 0.85
                       and item['decision']['minimum_component_pixels'] == 25)
    decision = {**configs[best], "kind": "bam_cd_blend", "selected_on": "calibration",
                "calibration_chip_ids": ids, "partial_calibration": len(ids) != 18,
                "provenance": provenance,
                "tie_break": "Equal score: less BAM, nearest original threshold and component size, grid order."}
    report = {"split": "calibration", "chips": len(ids), "partial_calibration": len(ids) != 18,
              "decision": decision, "pooled": evaluator.metrics(totals[best]),
              "original_baseline": grid[-1], "frozen_calibration_baseline": frozen_base,
              "delta_BS_score_contribution": grid[best]['BS_score_contribution'] - frozen_base['BS_score_contribution'],
              "all_grid": grid,
              "per_chip": [{"chip_id": cid, **evaluator.metrics(cms[best])}
                           for cid, cms in zip(ids, chip_confusions)],
              "warning": "Threshold and blend selection use calibration. These are not independent test scores."}
    save_json(args.output / "all_grid.json", grid)
    save_json(args.output / "decisions.json", decision)
    save_json(args.output / "metrics.json", report)
    return report


def main(argv=None):
    args = parse_args(argv)
    started = time.perf_counter()
    ids = calibration_ids(args.manifest, args.limit)
    if args.output.exists() and (not args.output.is_dir() or any(args.output.iterdir())):
        raise FileExistsError("Use a fresh or empty --output directory")
    args.output.mkdir(parents=True, exist_ok=True)
    record = {"status": "starting", "device_requested": args.device, "threads": args.threads,
              "split": "calibration", "chip_ids": ids, "benchmark_only": args.benchmark_only,
              "input_contract": {"bands": [INPUT_BANDS[index] for index in PERMUTATION],
                                 "permutation": PERMUTATION, "resolution_m": 20,
                                 "scaling": "nonfinite to 0; minimum(DN,10000)/10000; finite negatives unchanged",
                                 "patch_size": 256, "stride": 256, "resize": False,
                                 "image_size": 512, "dtype": "float32", "batch_size": 1}}
    save_json(args.output / "run.json", record)
    model = None
    torch = None
    try:
        import torch
        import torchvision
        import rasterio
        sys.path.insert(0, str(ROOT / "experiments" / "bs_improvement"))
        import evaluate_model as evaluator
        vendor_record = verify_vendor()
        sys.path.insert(0, str(VENDOR))
        from models.bam_cd.model import BAM_CD

        torch.set_num_threads(args.threads)
        torch.set_num_interop_threads(1)
        if args.device == "xpu" and not torch.xpu.is_available():
            raise RuntimeError("Intel XPU is unavailable; this run does not silently switch to CPU")
        device_name = torch.xpu.get_device_name(0) if args.device == "xpu" else "CPU"
        record["device_actual"] = args.device
        record["device_name"] = device_name
        record["versions"] = {"torch": str(torch.__version__), "torchvision": torchvision.__version__,
                              "numpy": np.__version__, "rasterio": rasterio.__version__}
        print(f"BAM-CD v2 device={args.device} ({device_name}), threads={args.threads}, batch=1", flush=True)
        baseline_meta_path = args.baseline_predictions / "meta.json"
        baseline_meta = json.loads(baseline_meta_path.read_text(encoding="utf-8"))
        if (baseline_meta.get("split") != "calibration" or baseline_meta.get("kind") != "multiclass"
                or not set(ids).issubset(baseline_meta.get("chip_ids", []))
                or baseline_meta["provenance"]["manifest_sha256"] != digest(args.manifest)):
            raise ValueError("Baseline probability cache must be calibration for the identical manifest")
        provenance = {"weights_sha256": digest(args.weights), "weights_bytes": args.weights.stat().st_size,
                      "vendor": vendor_record, "baseline_metadata_sha256": digest(baseline_meta_path),
                      "baseline_model_sha256": baseline_meta["provenance"]["model_sha256"],
                      "manifest_sha256": digest(args.manifest), "runner_sha256": digest(Path(__file__)),
                      "preprocessing": record["input_contract"], "device": args.device,
                      "versions": record["versions"]}
        record["provenance"] = provenance
        record["status"] = "checking_checkpoint"
        save_json(args.output / "run.json", record)
        unsafe = torch.serialization.get_unsafe_globals_in_checkpoint(args.weights)
        record["unsafe_checkpoint_globals"] = unsafe
        if unsafe:
            raise ValueError(f"Checkpoint contains globals outside weights_only defaults: {unsafe}")
        print("Checkpoint globals checked; loading tensors with weights_only=True", flush=True)
        checkpoint = torch.load(args.weights, map_location="cpu", weights_only=True,
                                mmap=zipfile.is_zipfile(args.weights))
        if not isinstance(checkpoint, dict) or not isinstance(checkpoint.get("model_state_dict"), dict):
            raise ValueError("Expected the official checkpoint dictionary with model_state_dict")
        state = checkpoint["model_state_dict"]
        del checkpoint
        if state and all(key.startswith("module.") for key in state):
            state = {key.removeprefix("module."): value for key, value in state.items()}
        if (not state or not all(isinstance(value, torch.Tensor) for value in state.values())
                or not any(key.startswith("encoder1.") for key in state)
                or not any(key.startswith("encoder2.") for key in state)):
            raise ValueError("Expected BAM-CD v2 pseudo-siamese tensor state with two encoders")
        model = BAM_CD(encoder_name="resnet101", encoder_depth=5, encoder_weights=None,
                       in_channels=9, classes=2, fusion_mode="conc", activation=None,
                       siamese=False, decoder_attention_type="scse", decoder_use_batchnorm=True)
        model.load_state_dict(state, strict=True, assign=True)
        del state
        gc.collect()
        if any(p.device.type != 'cpu' or p.dtype != torch.float32 for p in model.parameters()):
            raise ValueError('Expected CPU float32 model parameters before device transfer')
        model.eval().to(args.device)
        record["parameter_count"] = sum(parameter.numel() for parameter in model.parameters())
        record["setup_seconds"] = time.perf_counter() - started
        record["status"] = "benchmarking"
        save_json(args.output / "run.json", record)
        pre, post, first_diagnostics = load_optical(args.data, ids[0])
        benchmark_pre, benchmark_post = pre[:, :256, :256], post[:, :256, :256]
        synchronize(torch, args.device)
        warmup_started = time.perf_counter()
        predict_patch(torch, model, benchmark_pre, benchmark_post, args.device)
        synchronize(torch, args.device)
        warmup_seconds = time.perf_counter() - warmup_started
        benchmark_started = time.perf_counter()
        first_probability = predict_patch(torch, model, benchmark_pre, benchmark_post, args.device)
        synchronize(torch, args.device)
        patch_seconds = time.perf_counter() - benchmark_started
        benchmark = {"device": args.device, "device_name": device_name, "chip_id": ids[0],
                     "patch": [0, 0, 256, 256], "warmup_seconds": warmup_seconds,
                     "measured_patch_seconds": patch_seconds,
                     "timing_includes": "host-to-device input, model, softmax, device-to-host output, synchronization",
                     "rough_18_chip_inference_seconds": patch_seconds * 18 * 4,
                     "estimate_warning": "Projection from one warmed-up patch, not a full-run timing.",
                     "setup_seconds": record["setup_seconds"], "provenance": provenance}
        save_json(args.output / "benchmark.json", benchmark)
        record["benchmark"] = benchmark
        print(json.dumps({"warmup_seconds": warmup_seconds, "patch_seconds": patch_seconds,
                          "rough_18_chip_seconds": patch_seconds * 72}), flush=True)
        if args.benchmark_only:
            record.update(status="benchmark_complete", elapsed_seconds=time.perf_counter() - started)
            save_json(args.output / "run.json", record)
            return
        predictions = args.output / "predictions"
        predictions.mkdir()
        save_json(predictions / "meta.json", {"split": "calibration", "chip_ids": ids,
                                              "provenance": provenance})
        scene_times = []
        input_diagnostics = []
        inference_started = time.perf_counter()
        record["status"] = "predicting_calibration"
        save_json(args.output / "run.json", record)
        for index, cid in enumerate(ids, 1):
            scene_started = time.perf_counter()
            if index == 1:
                diagnostics = first_diagnostics
            else:
                pre, post, diagnostics = load_optical(args.data, cid)
            output = np.empty((512, 512), dtype=np.float32)
            for row in (0, 256):
                for column in (0, 256):
                    if index == 1 and row == 0 and column == 0:
                        patch = first_probability
                    else:
                        patch = predict_patch(torch, model,
                                              pre[:, row:row + 256, column:column + 256],
                                              post[:, row:row + 256, column:column + 256], args.device)
                    output[row:row + 256, column:column + 256] = patch
            synchronize(torch, args.device)
            destination = predictions / (cid + ".npz")
            temporary = destination.with_suffix(".npz.tmp")
            with temporary.open("wb") as stream:
                np.savez_compressed(stream, burn_probability=output.ravel(), chip_id=np.asarray(cid))
            temporary.replace(destination)
            elapsed = time.perf_counter() - scene_started
            scene_times.append({"chip_id": cid, "seconds": elapsed,
                                "first_patch_reused_from_benchmark": index == 1})
            input_diagnostics.append({"chip_id": cid, **diagnostics})
            print(f"BAM predicted {index}/{len(ids)}: {cid}, {elapsed:.2f}s", flush=True)
        record["inference_seconds"] = time.perf_counter() - inference_started
        record["per_chip_seconds"] = scene_times
        record["input_diagnostics"] = input_diagnostics
        del model
        model = None
        gc.collect()
        if args.device == "xpu":
            torch.xpu.empty_cache()
        record["status"] = "calibrating_blends"
        save_json(args.output / "run.json", record)
        calibration_started = time.perf_counter()
        report = evaluate_blends(args, ids, provenance, evaluator)
        record.update(status="complete", calibration_seconds=time.perf_counter() - calibration_started,
                      elapsed_seconds=time.perf_counter() - started,
                      best_calibration_metrics=report["pooled"],
                      original_baseline_metrics=report["original_baseline"],
                      frozen_calibration_baseline=report['frozen_calibration_baseline'],
                      delta_BS_score_contribution=report['delta_BS_score_contribution'])
        save_json(args.output / "run.json", record)
        print(json.dumps({"status": "complete", "pooled": report["pooled"],
                          "decision": report["decision"], "elapsed_seconds": record["elapsed_seconds"]}), flush=True)
    except BaseException as error:
        record.update(status="failed", error=f"{type(error).__name__}: {error}",
                      elapsed_seconds=time.perf_counter() - started)
        save_json(args.output / "run.json", record)
        raise
    finally:
        if model is not None:
            del model
        gc.collect()
        if torch is not None and args.device == "xpu" and torch.xpu.is_available():
            torch.xpu.empty_cache()


if __name__ == "__main__":
    main()
