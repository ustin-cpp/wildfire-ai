"""Check Intel NPU enumeration and actual static convolution inference.

Uses a small, deterministic synthetic segmentation-shaped graph, not BAM-CD.
No training, model downloads, driver changes, or AUTO/HETERO fallback are used.
"""

from __future__ import annotations

import argparse
from datetime import datetime, timezone
import hashlib
import importlib.metadata
import json
from pathlib import Path
import platform
import subprocess
import sys
import time


def windows_npu_hardware():
    """Query only Intel NPU device/driver fields, without general device inventory."""
    if sys.platform != "win32":
        return {"status": "not_windows"}
    command = """
$ErrorActionPreference = 'Stop'
$npuDevices = @(Get-CimInstance Win32_PnPEntity -Filter "Service = 'npu' OR Name LIKE '%AI Boost%'" | Select-Object Name,Manufacturer,Service,Status,ConfigManagerErrorCode)
$npuDrivers = @(Get-CimInstance Win32_PnPSignedDriver -Filter "DeviceName LIKE '%AI Boost%' OR DeviceName LIKE '%Neural Processing%'" | Select-Object DeviceName,DriverVersion,DriverDate,Manufacturer,InfName,IsSigned)
@{devices=$npuDevices; drivers=$npuDrivers} | ConvertTo-Json -Depth 5 -Compress
"""
    try:
        result = subprocess.run(
            ["powershell.exe", "-NoProfile", "-NonInteractive", "-Command", command],
            check=True, capture_output=True, text=True, encoding="utf-8", errors="replace", timeout=30,
            creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0),
        )
        return json.loads(result.stdout)
    except Exception as error:
        return {"status": "query_failed", "error": f"{type(error).__name__}: {error}"}


def safe_property(target, *args):
    try:
        value = target.get_property(*args)
        if isinstance(value, (str, int, float, bool, list, dict)) or value is None:
            return value
        return str(value)
    except Exception as error:
        return {"unavailable": f"{type(error).__name__}: {error}"}


def make_graph(ov, np):
    from openvino import opset13 as ops

    rng = np.random.default_rng(20260919)
    sample = rng.normal(0, 0.4, (1, 18, 64, 64)).astype(np.float32)
    first_weights = rng.normal(0, 0.03, (16, 18, 3, 3)).astype(np.float32)
    second_weights = rng.normal(0, 0.05, (4, 16, 1, 1)).astype(np.float32)
    inputs = ops.parameter(sample.shape, ov.Type.f32, name="pre_post_optical")
    conv = ops.convolution(inputs, ops.constant(first_weights), [1, 1], [1, 1], [1, 1], [1, 1], name="spatial_conv")
    active = ops.relu(conv, name="relu")
    logits = ops.convolution(active, ops.constant(second_weights), [1, 1], [0, 0], [0, 0], [1, 1], name="pixel_logits")
    model = ov.Model([logits], [inputs], "npu_static_segmentation_probe")
    definition = {
        "name": model.get_friendly_name(), "batch": 1, "input_shape": list(sample.shape),
        "output_shape": [1, 4, 64, 64], "input_dtype": "float32",
        "operations": ["Conv2D 18->16 kernel3", "ReLU", "Conv2D 16->4 kernel1"],
        "seed": 20260919, "sample_sha256": hashlib.sha256(sample.tobytes()).hexdigest(),
        "weights_sha256": hashlib.sha256(first_weights.tobytes() + second_weights.tobytes()).hexdigest(),
    }
    return model, sample, definition


def measure_inference(compiled, sample, np, iterations):
    request = compiled.create_infer_request()
    for _ in range(3):
        request.infer({0: sample})
    elapsed = []
    for _ in range(iterations):
        start = time.perf_counter()
        request.infer({0: sample})
        elapsed.append((time.perf_counter() - start) * 1000)
    output = np.array(request.get_output_tensor(0).data, dtype=np.float32, copy=True)
    return output, {
        "warmup_iterations": 3, "measured_iterations": iterations,
        "median_ms": float(np.median(elapsed)), "minimum_ms": float(min(elapsed)),
        "maximum_ms": float(max(elapsed)), "individual_ms": elapsed,
        "scope": "This small synthetic graph only; not a wildfire-model speed estimate.",
    }


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=Path(__file__).with_name("npu_probe.json"))
    parser.add_argument("--iterations", type=int, default=10)
    args = parser.parse_args(argv)
    if not 1 <= args.iterations <= 100:
        parser.error("--iterations must be in 1..100")
    destination = args.output.resolve()
    if destination.exists():
        raise FileExistsError(f"Use a new report path: {destination}")
    destination.parent.mkdir(parents=True, exist_ok=True)
    started = time.perf_counter()
    report = {
        "status": "running", "started_utc": datetime.now(timezone.utc).isoformat(),
        "python": sys.version, "platform": platform.platform(),
        "script_sha256": hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
        "driver_or_system_changes": False, "full_bamcd_model_tested": False,
        "training_tested": False, "npu_execution_verified": False,
        "limitations": [
            "Only a small static batch-1 convolution graph is tested.",
            "Successful inference does not prove BAM-CD conversion, operator coverage, accuracy or speed.",
            "This OpenVINO test performs inference, not model training.",
            "NPU is selected explicitly; AUTO and HETERO fallback are not enabled.",
        ],
        "sources": [
            "https://www.intel.com/content/www/us/en/products/sku/237330/intel-core-ultra-5-processor-125u-12m-cache-up-to-4-30-ghz/specifications.html",
            "https://docs.openvino.ai/2026/openvino-workflow/running-inference/inference-devices-and-modes/npu-device.html",
            "https://github.com/openvinotoolkit/openvino/blob/master/src/plugins/intel_npu/README.md",
        ],
    }

    def save():
        destination.write_text(json.dumps(report, ensure_ascii=False, indent=2, allow_nan=False) + "\n", encoding="utf-8")

    with destination.open("x", encoding="utf-8") as stream:
        json.dump(report, stream, ensure_ascii=False, indent=2)
    try:
        report["hardware"] = windows_npu_hardware()
        import numpy as np
        import openvino as ov

        report["versions"] = {name: importlib.metadata.version(name) for name in ("openvino", "numpy", "openvino-telemetry")}
        report["openvino_runtime_version"] = ov.get_version()
        core = ov.Core()
        devices = list(core.available_devices)
        report["available_devices"] = devices
        report["cpu_name"] = safe_property(core, "CPU", "FULL_DEVICE_NAME")
        npu_present = any(device.split(".")[0] == "NPU" for device in devices)
        report["npu_enumerated"] = npu_present
        report["npu_properties"] = {
            key: safe_property(core, "NPU", key)
            for key in ("FULL_DEVICE_NAME", "NPU_DRIVER_VERSION", "NPU_DEVICE_ARCHITECTURE")
        }
        print(f"OpenVINO {report['versions']['openvino']}; available devices: {devices}", flush=True)
        save()
        model, sample, graph = make_graph(ov, np)
        report["graph"] = graph
        print("Compiling CPU reference with FP32 precision", flush=True)
        reference_start = time.perf_counter()
        cpu = core.compile_model(model, "CPU", {"INFERENCE_PRECISION_HINT": "f32", "INFERENCE_NUM_THREADS": 2})
        report["cpu_compile_seconds"] = time.perf_counter() - reference_start
        reference, report["cpu_timing"] = measure_inference(cpu, sample, np, args.iterations)
        report["cpu_execution_devices"] = safe_property(cpu, "EXECUTION_DEVICES")
        save()
        if not npu_present:
            report["status"] = "npu_not_available_in_openvino"
            return 2
        print("Compiling explicitly for NPU; no CPU fallback", flush=True)
        report["stage"] = "npu_compile"
        save()
        npu_start = time.perf_counter()
        npu = core.compile_model(model, "NPU", {"PERFORMANCE_HINT": "LATENCY"})
        report["npu_compile_seconds"] = time.perf_counter() - npu_start
        report["npu_execution_devices"] = safe_property(npu, "EXECUTION_DEVICES")
        report["npu_compiler_type"] = safe_property(npu, "NPU_COMPILER_TYPE")
        report["stage"] = "npu_inference"
        save()
        prediction, report["npu_timing"] = measure_inference(npu, sample, np, args.iterations)
        actual_devices = report["npu_execution_devices"]
        # The NPU plugin may expose one execution device as a string, while
        # other plugins return a list for the same property.
        if isinstance(actual_devices, str):
            actual_devices = [actual_devices]
            report["npu_execution_devices"] = actual_devices
        explicit_npu = isinstance(actual_devices, list) and bool(actual_devices) and all(
            device.split(".")[0] == "NPU" for device in actual_devices
        )
        finite = bool(np.isfinite(prediction).all())
        difference = np.abs(prediction - reference)
        report["comparison"] = {
            "shape_matches": prediction.shape == reference.shape,
            "finite_output": finite,
            "absolute_tolerance": 0.002, "relative_tolerance": 0.01,
            "within_tolerance": bool(np.allclose(prediction, reference, atol=0.002, rtol=0.01)),
            "max_absolute_difference": float(difference.max()) if finite else None,
            "mean_absolute_difference": float(difference.mean()) if finite else None,
            "output_standard_deviation": float(prediction.std()) if finite else None,
            "cpu_output_sha256": hashlib.sha256(reference.tobytes()).hexdigest(),
            "npu_output_sha256": hashlib.sha256(prediction.tobytes()).hexdigest(),
        }
        report["npu_execution_verified"] = explicit_npu and finite and bool(prediction.std() > 0)
        report["status"] = "passed" if report["npu_execution_verified"] and report["comparison"]["within_tolerance"] else "verification_failed"
        report["stage"] = "complete"
        print(json.dumps({key: report[key] for key in ("status", "npu_execution_devices", "comparison")}, ensure_ascii=False), flush=True)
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
