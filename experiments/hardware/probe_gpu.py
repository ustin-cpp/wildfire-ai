"""Verify explicit Intel GPU inference using the same graph as probe_npu.py."""

from __future__ import annotations

import argparse
from datetime import datetime, timezone
import hashlib
import importlib.metadata
import json
from pathlib import Path
import platform
import sys
import time

from probe_npu import make_graph, measure_inference, safe_property


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=Path(__file__).with_name("gpu_probe_verified.json"))
    parser.add_argument("--iterations", type=int, default=10)
    parser.add_argument("--device", default="GPU.0", help="Explicit GPU device; AUTO and HETERO are prohibited")
    args = parser.parse_args(argv)
    if not 1 <= args.iterations <= 100:
        parser.error("--iterations must be in 1..100")
    if args.device != "GPU" and not (args.device.startswith("GPU.") and args.device[4:].isdigit()):
        parser.error("--device must be GPU or GPU.<integer>")
    destination = args.output.resolve()
    if destination.exists():
        raise FileExistsError(f"Use a new report path: {destination}")
    destination.parent.mkdir(parents=True, exist_ok=True)
    started = time.perf_counter()
    report = {
        "status": "running", "started_utc": datetime.now(timezone.utc).isoformat(),
        "python": sys.version, "platform": platform.platform(),
        "source_hashes": {
            name: hashlib.sha256(Path(__file__).with_name(name).read_bytes()).hexdigest()
            for name in ("probe_gpu.py", "probe_npu.py")
        },
        "driver_or_system_changes": False, "full_bamcd_model_tested": False,
        "training_tested": False, "gpu_execution_verified": False, "target_device": args.device,
        "limitations": [
            "Only a small static batch-1 convolution graph is tested.",
            "Successful inference does not prove BAM-CD conversion, operator coverage, accuracy or speed.",
            "This OpenVINO test performs inference, not model training.",
            "GPU is selected explicitly; AUTO and HETERO fallback are not enabled.",
            "The integrated GPU uses shared system RAM; this test does not measure available memory for BAM-CD.",
        ],
    }

    def save():
        destination.write_text(json.dumps(report, ensure_ascii=False, indent=2, allow_nan=False) + "\n", encoding="utf-8")

    with destination.open("x", encoding="utf-8") as stream:
        json.dump(report, stream, ensure_ascii=False, indent=2)
    try:
        import numpy as np
        import openvino as ov

        report["versions"] = {name: importlib.metadata.version(name) for name in ("openvino", "numpy", "openvino-telemetry")}
        report["openvino_runtime_version"] = ov.get_version()
        core = ov.Core()
        devices = list(core.available_devices)
        report["available_devices"] = devices
        report["cpu_name"] = safe_property(core, "CPU", "FULL_DEVICE_NAME")
        gpu_present = any(device.split(".")[0] == "GPU" for device in devices)
        report["gpu_enumerated"] = gpu_present
        report["gpu_properties"] = {
            key: safe_property(core, args.device, key)
            for key in ("FULL_DEVICE_NAME", "DEVICE_TYPE", "GPU_DEVICE_TOTAL_MEM_SIZE", "AVAILABLE_DEVICES")
        }
        print(f"OpenVINO {report['versions']['openvino']}; devices: {devices}; target: {args.device}", flush=True)
        save()
        model, sample, report["graph"] = make_graph(ov, np)
        print("Compiling CPU reference with FP32 precision", flush=True)
        reference_start = time.perf_counter()
        cpu = core.compile_model(model, "CPU", {"INFERENCE_PRECISION_HINT": "f32", "INFERENCE_NUM_THREADS": 2})
        report["cpu_compile_seconds"] = time.perf_counter() - reference_start
        reference, report["cpu_timing"] = measure_inference(cpu, sample, np, args.iterations)
        report["cpu_execution_devices"] = safe_property(cpu, "EXECUTION_DEVICES")
        save()
        if not gpu_present:
            report["status"] = "gpu_not_available_in_openvino"
            return 2
        print(f"Compiling explicitly for {args.device}; no CPU fallback", flush=True)
        report["stage"] = "gpu_compile"
        save()
        gpu_start = time.perf_counter()
        gpu = core.compile_model(model, args.device, {"PERFORMANCE_HINT": "LATENCY", "INFERENCE_PRECISION_HINT": "f32"})
        report["gpu_compile_seconds"] = time.perf_counter() - gpu_start
        actual_devices = safe_property(gpu, "EXECUTION_DEVICES")
        if isinstance(actual_devices, str):
            actual_devices = [actual_devices]
        report["gpu_execution_devices"] = actual_devices
        report["stage"] = "gpu_inference"
        save()
        prediction, report["gpu_timing"] = measure_inference(gpu, sample, np, args.iterations)
        explicit_gpu = isinstance(actual_devices, list) and bool(actual_devices) and all(
            device.split(".")[0] == "GPU" for device in actual_devices
        )
        finite = bool(np.isfinite(prediction).all())
        difference = np.abs(prediction - reference)
        report["comparison"] = {
            "shape_matches": prediction.shape == reference.shape, "finite_output": finite,
            "absolute_tolerance": 0.002, "relative_tolerance": 0.01,
            "within_tolerance": bool(np.allclose(prediction, reference, atol=0.002, rtol=0.01)),
            "max_absolute_difference": float(difference.max()) if finite else None,
            "mean_absolute_difference": float(difference.mean()) if finite else None,
            "output_standard_deviation": float(prediction.std()) if finite else None,
            "cpu_output_sha256": hashlib.sha256(reference.tobytes()).hexdigest(),
            "gpu_output_sha256": hashlib.sha256(prediction.tobytes()).hexdigest(),
        }
        report["gpu_execution_verified"] = explicit_gpu and finite and bool(prediction.std() > 0)
        report["status"] = "passed" if report["gpu_execution_verified"] and report["comparison"]["within_tolerance"] else "verification_failed"
        report["stage"] = "complete"
        print(json.dumps({key: report[key] for key in ("status", "gpu_execution_devices", "comparison")}, ensure_ascii=False), flush=True)
        return 0 if report["status"] == "passed" else 3
    except Exception as error:
        report["status"] = "probe_failed"
        report["error"] = f"{type(error).__name__}: {error}"
        print(report["error"], flush=True)
        return 1
    finally:
        report["completed_utc"] = datetime.now(timezone.utc).isoformat()
        report["total_seconds"] = time.perf_counter() - started
        save()
        print(f"Report: {destination}", flush=True)


if __name__ == "__main__":
    raise SystemExit(main())
