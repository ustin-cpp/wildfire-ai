"""Probe the full official BAM-CD v2 on one calibration patch via OpenVINO.

Loads no labels. Computes a PyTorch CPU reference, converts two static float32
inputs, then runs only the explicitly selected device. No AUTO/HETERO fallback,
training, checkpoint download, calibration sweep, or test prediction is done.
"""

from __future__ import annotations

import argparse
from datetime import datetime, timezone
import gc
import hashlib
import importlib.metadata
import json
from pathlib import Path
import platform
import sys
import time
import zipfile


SHAPE = (1, 9, 256, 256)
OUTPUT_SHAPE = (1, 2, 256, 256)


def parse_args(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("weights", "data", "manifest", "output"):
        parser.add_argument("--" + name, required=True, type=Path)
    parser.add_argument("--device", required=True, choices=("GPU.0", "NPU", "CPU"))
    parser.add_argument("--threads", type=int, default=4,
                        help="Torch conversion threads and OpenVINO CPU threads; CPU reference uses at most 2")
    args = parser.parse_args(argv)
    if args.threads < 1:
        parser.error("--threads must be positive")
    return args


def property_or_error(target, *args):
    try:
        value = target.get_property(*args)
        if isinstance(value, (str, int, float, bool, list, dict)) or value is None:
            return value
        return str(value)
    except Exception as error:
        return {"unavailable": f"{type(error).__name__}: {error}"}


def softmax_numpy(logits, np):
    shifted = np.asarray(logits, dtype=np.float32) - np.max(logits, axis=1, keepdims=True)
    exponent = np.exp(shifted)
    return (exponent / exponent.sum(axis=1, keepdims=True)).astype(np.float32)


def compare_arrays(reference, prediction, np, atol, rtol):
    difference = np.abs(prediction.astype(np.float64) - reference.astype(np.float64))
    return {
        "shape": list(prediction.shape),
        "max_absolute_error": float(difference.max()),
        "mean_absolute_error": float(difference.mean()),
        "root_mean_squared_error": float(np.sqrt(np.mean(difference ** 2))),
        "reference_min": float(reference.min()), "reference_max": float(reference.max()),
        "prediction_min": float(prediction.min()), "prediction_max": float(prediction.max()),
        "allclose": bool(np.allclose(reference, prediction, atol=atol, rtol=rtol)),
        "absolute_tolerance": atol, "relative_tolerance": rtol,
    }


def main(argv=None):
    args = parse_args(argv)
    weights, data, manifest, output = (getattr(args, key).resolve() for key in ("weights", "data", "manifest", "output"))
    if output.exists():
        raise FileExistsError(f"--output must be a fresh directory: {output}")
    if output.is_relative_to(data) or output.is_relative_to(Path(__file__).with_name("vendor").resolve()):
        raise ValueError("Output must be outside data and vendor directories")
    if not weights.is_file() or not manifest.is_file() or not data.is_dir():
        raise FileNotFoundError("Weights, manifest and BS data root must exist")
    output.mkdir(parents=True, exist_ok=False)
    report_path = output / "run.json"
    started = time.perf_counter()
    report = {
        "status": "starting", "started_utc": datetime.now(timezone.utc).isoformat(),
        "device_requested": args.device, "threads": args.threads,
        "torch_reference_threads": min(2, args.threads),
        "python": sys.version, "platform": platform.platform(),
        "labels_read": False, "full_calibration_completed": False, "test_inference": False,
        "explicit_device_execution_verified": False,
        "model": "Official BAM-CD v2, resnet101, pseudo-siamese, conc, scSE, two classes",
        "input_shapes": [list(SHAPE), list(SHAPE)], "input_dtype": "float32",
        "output_shape": list(OUTPUT_SHAPE), "patch": [0, 0, 256, 256],
        "warmup_iterations": 1, "measured_iterations": 3,
        "limitations": [
            "This is one real calibration patch, not a full calibration or competition score.",
            "CPU comparison checks numerical transfer, not segmentation accuracy against labels.",
            "Short timings may be affected by concurrent work and cannot establish full-run speed.",
            "GPU.0 uses shared RAM; NPU may use reduced internal precision despite float32 inputs.",
            "No AUTO or HETERO fallback is enabled.",
        ],
        "conversion_documentation": "https://docs.openvino.ai/2026/api/ie_python_api/_autosummary/openvino.convert_model.html",
    }

    def save():
        temporary = report_path.with_suffix(".json.tmp")
        temporary.write_text(json.dumps(report, ensure_ascii=False, indent=2, allow_nan=False) + "\n", encoding="utf-8")
        temporary.replace(report_path)

    def stage(name):
        report["status"] = name
        report["elapsed_seconds"] = time.perf_counter() - started
        save()
        print(f"BAM OpenVINO: {name}", flush=True)

    save()
    model = converted = compiled = request = None
    try:
        import numpy as np
        import torch
        import openvino as ov
        import run_calibration as original

        if Path(original.__file__).resolve() != Path(__file__).with_name("run_calibration.py").resolve():
            raise ImportError("run_calibration must resolve to the adjacent verified project source")
        report["versions"] = {
            name: importlib.metadata.version(name)
            for name in ("torch", "torchvision", "numpy", "rasterio", "openvino", "einops", "pretrainedmodels")
        }
        report["openvino_runtime_version"] = ov.get_version()
        ids = original.calibration_ids(manifest)
        cid = ids[0]
        report["chip_id"] = cid
        report["split"] = "calibration"
        vendor = original.verify_vendor()
        sys.path.insert(0, str(original.VENDOR))
        from models.bam_cd.model import BAM_CD

        model_source = Path(sys.modules[BAM_CD.__module__].__file__).resolve()
        if not model_source.is_relative_to(original.VENDOR.resolve()):
            raise ImportError("BAM_CD must resolve inside the verified vendor directory")
        source_files = [Path(__file__), Path(original.__file__)]
        weights_stat = weights.stat()
        stage("checking_checkpoint")
        report["provenance"] = {
            "weights": {"path": str(weights), "bytes": weights_stat.st_size,
                        "mtime_ns": weights_stat.st_mtime_ns, "sha256": original.digest(weights)},
            "manifest": {"path": str(manifest), "sha256": original.digest(manifest)},
            "vendor": vendor,
            "source_files": [{"path": str(path.resolve()), "sha256": original.digest(path)} for path in source_files],
            "rasters": [
                {"path": str(data / f"sentinel2_{period}" / f"{cid}_Sentinel-2_{period}.tif"),
                 "sha256": original.digest(data / f"sentinel2_{period}" / f"{cid}_Sentinel-2_{period}.tif")}
                for period in ("pre", "post")
            ],
        }
        report["input_contract"] = {
            "bands": [original.INPUT_BANDS[index] for index in original.PERMUTATION],
            "permutation": original.PERMUTATION, "resolution_m": 20,
            "scaling": "nonfinite to 0; minimum(DN,10000)/10000; finite negatives unchanged",
            "resize": False, "pixel_crop": [0, 0, 256, 256],
        }
        unsafe = torch.serialization.get_unsafe_globals_in_checkpoint(weights)
        report["unsafe_checkpoint_globals"] = unsafe
        if unsafe:
            raise ValueError(f"Checkpoint has globals outside weights_only defaults: {unsafe}")
        mmap = zipfile.is_zipfile(weights)
        report["checkpoint_load"] = {"weights_only": True, "mmap": mmap, "map_location": "cpu"}
        stage("loading_checkpoint")
        load_started = time.perf_counter()
        checkpoint = torch.load(weights, map_location="cpu", weights_only=True, mmap=mmap)
        if not isinstance(checkpoint, dict) or not isinstance(checkpoint.get("model_state_dict"), dict):
            raise ValueError("Expected official checkpoint dictionary with model_state_dict")
        state = checkpoint["model_state_dict"]
        # Release references to optimizer and scheduler state immediately.
        del checkpoint
        if state and all(key.startswith("module.") for key in state):
            state = {key.removeprefix("module."): value for key, value in state.items()}
        if (not state or not all(isinstance(value, torch.Tensor) for value in state.values())
                or not any(key.startswith("encoder1.") for key in state)
                or not any(key.startswith("encoder2.") for key in state)):
            raise ValueError("Expected tensor-only BAM-CD v2 state with two encoders")
        torch.set_num_threads(min(2, args.threads))
        torch.set_num_interop_threads(1)
        model = BAM_CD(encoder_name="resnet101", encoder_depth=5, encoder_weights=None,
                       in_channels=9, classes=2, fusion_mode="conc", activation=None,
                       siamese=False, decoder_attention_type="scse", decoder_use_batchnorm=True)
        model.load_state_dict(state, strict=True, assign=True)
        del state
        gc.collect()
        model.eval()
        for parameter in model.parameters():
            parameter.requires_grad_(False)
        if any(parameter.device.type != "cpu" or parameter.dtype != torch.float32 for parameter in model.parameters()):
            raise ValueError("Expected CPU float32 parameters for conversion/reference")
        report["parameter_count"] = sum(parameter.numel() for parameter in model.parameters())
        report["checkpoint_setup_seconds"] = time.perf_counter() - load_started

        pre, post, diagnostics = original.load_optical(data, cid)
        sample_pre = np.ascontiguousarray(pre[None, :, :256, :256], dtype=np.float32)
        sample_post = np.ascontiguousarray(post[None, :, :256, :256], dtype=np.float32)
        del pre, post
        report["input_diagnostics"] = diagnostics
        report["patch_input_sha256"] = {
            "pre": hashlib.sha256(sample_pre.tobytes()).hexdigest(),
            "post": hashlib.sha256(sample_post.tobytes()).hexdigest(),
        }
        if sample_pre.shape != SHAPE or sample_post.shape != SHAPE:
            raise ValueError("Unexpected patch input shape")
        pre_tensor, post_tensor = torch.from_numpy(sample_pre), torch.from_numpy(sample_post)
        stage("torch_cpu_reference")
        reference_started = time.perf_counter()
        with torch.inference_mode():
            logits_tensor = model(pre_tensor, post_tensor)
            if tuple(logits_tensor.shape) != OUTPUT_SHAPE:
                raise ValueError(f"Unexpected PyTorch output: {tuple(logits_tensor.shape)}")
            reference_logits = logits_tensor.float().cpu().numpy().copy()
            reference_probabilities = torch.softmax(logits_tensor.float(), dim=1).cpu().numpy().copy()
        del logits_tensor
        if not np.isfinite(reference_logits).all() or not np.isfinite(reference_probabilities).all():
            raise ValueError("PyTorch reference contains nonfinite values")
        report["torch_cpu_reference_seconds"] = time.perf_counter() - reference_started
        np.savez_compressed(output / "torch_cpu_reference.npz", logits=reference_logits,
                            probabilities=reference_probabilities, chip_id=np.asarray(cid))
        core = ov.Core()
        report["available_devices"] = list(core.available_devices)
        report["target_device_name"] = property_or_error(core, args.device, "FULL_DEVICE_NAME")
        report["target_device_type"] = property_or_error(core, args.device, "DEVICE_TYPE")
        requested_family = args.device.split(".")[0]
        if not any(device.split(".")[0] == requested_family for device in report["available_devices"]):
            raise RuntimeError(f"Explicitly requested {args.device} is not available")

        stage("converting_static_model")
        torch.set_num_threads(args.threads)
        conversion_started = time.perf_counter()
        # share_weights avoids copying all checkpoint tensors during conversion.
        # Keep model alive until the requested device has completed inference.
        with torch.no_grad():
            converted = ov.convert_model(
                model, input=[(list(SHAPE), ov.Type.f32), (list(SHAPE), ov.Type.f32)],
                example_input=(pre_tensor, post_tensor), share_weights=True, dynamo=False,
            )
        report["conversion_seconds"] = time.perf_counter() - conversion_started
        if len(converted.inputs) != 2 or len(converted.outputs) != 1:
            raise ValueError("Converted model must have exactly two inputs and one output")
        if any(tuple(port.shape) != SHAPE or port.element_type != ov.Type.f32 for port in converted.inputs):
            raise ValueError("Converted model inputs differ from static float32 contract")
        if tuple(converted.output(0).shape) != OUTPUT_SHAPE:
            raise ValueError("Converted model output shape differs from PyTorch")
        report["converted_inputs"] = [
            {"names": sorted(port.names), "shape": list(port.shape), "type": str(port.element_type)}
            for port in converted.inputs
        ]
        config = {"PERFORMANCE_HINT": "LATENCY"}
        if args.device in ("CPU", "GPU.0"):
            config["INFERENCE_PRECISION_HINT"] = "f32"
        if args.device == "CPU":
            config["INFERENCE_NUM_THREADS"] = args.threads
        report["compile_config"] = config
        stage("compiling_explicit_device")
        compile_started = time.perf_counter()
        compiled = core.compile_model(converted, args.device, config)
        report["compile_seconds"] = time.perf_counter() - compile_started
        actual = property_or_error(compiled, "EXECUTION_DEVICES")
        if isinstance(actual, str):
            actual = [actual]
        report["execution_devices"] = actual
        expected = {"GPU.0": {"GPU.0", "GPU"}, "NPU": {"NPU", "NPU.0"}, "CPU": {"CPU"}}[args.device]
        if not isinstance(actual, list) or not actual or any(device not in expected for device in actual):
            raise RuntimeError(f"Execution devices differ from requested target: {actual}")
        report["inference_precision_hint"] = property_or_error(compiled, "INFERENCE_PRECISION_HINT")
        if args.device == "NPU":
            report["npu_compiler_type"] = property_or_error(compiled, "NPU_COMPILER_TYPE")
        request = compiled.create_infer_request()
        inference_inputs = {compiled.input(0): sample_pre, compiled.input(1): sample_post}
        stage("warming_up_explicit_device")
        warmup_started = time.perf_counter()
        request.infer(inference_inputs)
        report["warmup_seconds"] = time.perf_counter() - warmup_started
        stage("measuring_explicit_device")
        latencies = []
        for iteration in range(3):
            inference_started = time.perf_counter()
            request.infer(inference_inputs)
            latencies.append(time.perf_counter() - inference_started)
            print(f"BAM {args.device} inference {iteration + 1}/3: {latencies[-1]:.3f}s", flush=True)
        result_logits = np.array(request.get_output_tensor(0).data, dtype=np.float32, copy=True)
        if result_logits.shape != OUTPUT_SHAPE or not np.isfinite(result_logits).all():
            raise ValueError("Explicit-device logits have incorrect shape or nonfinite values")
        result_probabilities = softmax_numpy(result_logits, np)
        if not np.isfinite(result_probabilities).all():
            raise ValueError("Explicit-device probabilities contain nonfinite values")
        reference_mask = reference_probabilities[0, 1] >= np.float32(0.5)
        result_mask = result_probabilities[0, 1] >= np.float32(0.5)
        report["comparison"] = {
            "logits": compare_arrays(reference_logits, result_logits, np, atol=0.05, rtol=0.01),
            "probabilities": compare_arrays(reference_probabilities, result_probabilities, np, atol=0.005, rtol=0.01),
            "mask_threshold": 0.5, "mask_agreement_fraction": float(np.mean(reference_mask == result_mask)),
            "mask_disagreement_pixels": int(np.count_nonzero(reference_mask != result_mask)),
            "reference_burn_pixels": int(reference_mask.sum()), "device_burn_pixels": int(result_mask.sum()),
            "note": "Numerical agreement on one patch is not accuracy against labels.",
        }
        report["timing"] = {
            "individual_seconds": latencies, "median_seconds": float(np.median(latencies)),
            "minimum_seconds": min(latencies), "maximum_seconds": max(latencies),
            "includes": "Synchronous OpenVINO inference request with host input; excludes final NumPy softmax and output copy.",
            "cpu_reference_timing_includes": "One unwarmed PyTorch CPU forward, softmax and output copy; not directly comparable.",
        }
        arrays_path = output / "comparison_outputs.npz"
        np.savez_compressed(arrays_path, reference_logits=reference_logits,
                            reference_probabilities=reference_probabilities, device_logits=result_logits,
                            device_probabilities=result_probabilities, chip_id=np.asarray(cid))
        report["comparison_outputs_sha256"] = original.digest(arrays_path)
        current_weights_stat = weights.stat()
        if (current_weights_stat.st_size, current_weights_stat.st_mtime_ns) != (weights_stat.st_size, weights_stat.st_mtime_ns):
            raise RuntimeError("Checkpoint changed while being probed")
        report["explicit_device_execution_verified"] = True
        report["numerical_allclose"] = report["comparison"]["logits"]["allclose"] and report["comparison"]["probabilities"]["allclose"]
        report["status"] = "complete"
        print(json.dumps({"status": report["status"], "device": actual,
                          "median_seconds": report["timing"]["median_seconds"],
                          "comparison": report["comparison"]}, ensure_ascii=False), flush=True)
        return 0
    except BaseException as error:
        report["failed_stage"] = report["status"]
        report["status"] = "failed"
        report["error"] = f"{type(error).__name__}: {error}"
        print(report["error"], flush=True)
        return 1
    finally:
        report["completed_utc"] = datetime.now(timezone.utc).isoformat()
        report["elapsed_seconds"] = time.perf_counter() - started
        save()
        request = compiled = converted = model = None
        gc.collect()
        print(f"Report: {report_path}", flush=True)


if __name__ == "__main__":
    raise SystemExit(main())
