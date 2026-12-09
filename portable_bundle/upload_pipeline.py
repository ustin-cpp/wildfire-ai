"""Prepare uploaded GeoTIFFs, run the frozen model, and build web assets."""
from __future__ import annotations

import csv
import hashlib
import json
import os
import shutil
import stat
import sys
import zipfile
from datetime import date
from pathlib import Path, PurePosixPath

import numpy as np
import rasterio
from PIL import Image
from pyproj import Transformer
from rasterio.features import shapes
from rasterio.transform import xy
from rasterio.warp import transform as transform_points
from rasterio.warp import transform_geom
from shapely.geometry import shape, mapping
from shapely.ops import transform as project_geometry

ROOT = Path(__file__).resolve().parent
PACKAGE = ROOT / "wildfire-07546"
sys.path.insert(0, str(PACKAGE / "src"))
from wildfire import af_features, bs_features
from wildfire.pipeline import run
from wildfire.rle import decode
from wildfire.submission import read_csv

LAYERS = {
    "_VIIRS_I1-I5.tif": ("af", "viirs", af_features.VIIRS_NAMES),
    "_Sentinel-2_pre.tif": ("bs", "sentinel2_pre", bs_features.BANDS),
    "_Sentinel-2_post.tif": ("bs", "sentinel2_post", bs_features.BANDS),
    "_Sentinel-1_pre.tif": ("bs", "sentinel1_pre", ("VV", "VH")),
    "_Sentinel-1_post.tif": ("bs", "sentinel1_post", ("VV", "VH")),
}
AF_AUX = af_features.AUX_NAMES
BS_AUX = ("dem", "slope", "landcover")
TO_AREA = Transformer.from_crs("EPSG:4326", "EPSG:6933", always_xy=True)
COLORS = np.array([[0, 0, 0, 0], [244, 187, 58, 185], [240, 108, 46, 190], [205, 48, 52, 205]], dtype=np.uint8)


def verify_model() -> None:
    manifest = json.loads((PACKAGE / "model_manifest.json").read_text(encoding="utf-8"))
    for relative, expected in manifest.items():
        actual = hashlib.sha256((PACKAGE / relative).read_bytes()).hexdigest()
        if actual != expected:
            raise RuntimeError(f"Нарушена целостность модели: {relative}")


def run_service_model(dataset: Path, submission: Path, threads: int):
    """Use the configured service variant while preserving the frozen AF path."""
    variant = os.getenv("BS_MODEL_VARIANT", "original").lower()
    if variant == "original":
        return run(dataset, submission, PACKAGE, threads=threads, overwrite=True, model_version="0.7546")
    if variant != "improved":
        raise ValueError("BS_MODEL_VARIANT must be original or improved")
    model_root = ROOT / "service_models" / "bs_improved"
    decision_path = model_root / "decisions.json"
    decision = json.loads(decision_path.read_text(encoding="utf-8"))
    return run(
        dataset,
        submission,
        PACKAGE,
        threads=threads,
        overwrite=True,
        bs_model_root=model_root / "pixel",
        bs_object_model_root=model_root / "object",
        bs_decision=decision,
        model_version="0.7546-service-improved",
    )


def safe_extract(archive_path: Path, destination: Path, max_bytes: int = 3 * 1024**3) -> None:
    try:
        with zipfile.ZipFile(archive_path) as archive:
            members = archive.infolist()
            if len(members) > 5000 or sum(member.file_size for member in members) > max_bytes:
                raise ValueError("Архив превышает лимит 3 ГБ распакованных данных или 5000 файлов.")
            seen: set[str] = set()
            for member in members:
                name = member.filename.replace("\\", "/")
                parts = PurePosixPath(name)
                mode = stat.S_IFMT(member.external_attr >> 16)
                if parts.is_absolute() or ".." in parts.parts or ":" in name or mode not in (0, stat.S_IFREG, stat.S_IFDIR):
                    raise ValueError("ZIP содержит небезопасный путь или ссылку.")
                normalized = str(parts).casefold()
                if normalized in seen:
                    raise ValueError("ZIP содержит повторяющиеся имена файлов.")
                seen.add(normalized)
            written = 0
            for member in members:
                if member.is_dir():
                    continue
                destination_file = destination.joinpath(*PurePosixPath(member.filename.replace("\\", "/")).parts)
                destination_file.parent.mkdir(parents=True, exist_ok=True)
                with archive.open(member) as source, destination_file.open("xb") as target:
                    while chunk := source.read(1024 * 1024):
                        written += len(chunk)
                        if written > max_bytes:
                            raise ValueError("Превышен лимит распакованных данных.")
                        target.write(chunk)
    except zipfile.BadZipFile as exc:
        raise ValueError("Файл не является корректным ZIP-архивом.") from exc


def _source_tree(archive: Path, parent: Path) -> Path:
    source = parent / "source"
    source.mkdir(parents=True, exist_ok=True)
    safe_extract(archive, source)
    return source


def _date_from_row(row: dict[str, str], kind: str, supplied: str | None) -> str | None:
    value = supplied or row.get("acq_datetime" if kind == "af" else "date_post", "")
    if not value or value.lower() == "nan":
        return None
    parsed = value[:10]
    date.fromisoformat(parsed)
    return parsed


def prepare_dataset(archive: Path, dataset: Path, requested_kind: str, supplied_date: str | None) -> list[dict]:
    source = _source_tree(archive, dataset.parent)
    metadata: dict[str, dict[str, str]] = {}
    template_rows: list[dict[str, str]] | None = None
    for path in source.rglob("*.csv"):
        if path.name == "meta.csv":
            for row in read_csv(path):
                chip_id = row.get("chip_id", "")
                if chip_id in metadata:
                    raise ValueError(f"Повторный chip_id в meta.csv: {chip_id}")
                metadata[chip_id] = row
        elif path.name == "sample_submission.csv":
            if template_rows is not None:
                raise ValueError("В ZIP найдено несколько sample_submission.csv.")
            template_rows = read_csv(path)

    chips: dict[str, dict] = {}
    aux: dict[str, Path] = {}
    for path in source.rglob("*"):
        if not path.is_file() or path.suffix.lower() not in {".tif", ".tiff"} or path.name.endswith("_MASK.tif"):
            continue
        if path.name.endswith("_AUX.tif"):
            aux[path.name[:-8]] = path
            continue
        matched = False
        for suffix, (kind, folder, descriptions) in LAYERS.items():
            if path.name.endswith(suffix):
                chip_id = path.name[:-len(suffix)]
                if not chip_id or not all(c.isalnum() or c in "_-" for c in chip_id):
                    raise ValueError(f"Некорректный идентификатор снимка: {chip_id!r}")
                chip = chips.setdefault(chip_id, {"kind": kind, "layers": {}})
                if chip["kind"] != kind or folder in chip["layers"]:
                    raise ValueError(f"Повторный или несовместимый слой для {chip_id}: {path.name}")
                chip["layers"][folder] = (path, descriptions)
                matched = True
                break
        if not matched:
            raise ValueError(f"Неизвестный GeoTIFF: {path.name}")

    if not chips or len(chips) > 50:
        raise ValueError("ZIP должен содержать от 1 до 50 комплектов спутниковых снимков.")
    kinds = {chip["kind"] for chip in chips.values()}
    if requested_kind != "auto" and requested_kind not in kinds:
        raise ValueError(f"В ZIP нет заявленного типа {requested_kind.upper()}.")
    if metadata and set(metadata) != set(chips):
        raise ValueError("Список chip_id в meta.csv не совпадает с загруженными слоями.")

    scenes = []
    for chip_id, chip in sorted(chips.items()):
        kind = chip["kind"]
        expected = {"viirs", "aux"} if kind == "af" else {"sentinel2_pre", "sentinel2_post", "sentinel1_pre", "sentinel1_post", "aux"}
        chip["layers"]["aux"] = (aux.get(chip_id), AF_AUX if kind == "af" else BS_AUX)
        missing = expected - set(chip["layers"])
        if missing or chip["layers"]["aux"][0] is None:
            missing = set(missing) | {"aux"} if chip["layers"]["aux"][0] is None else set(missing)
            raise ValueError(f"Для {chip_id} не хватает слоёв: {', '.join(sorted(missing))}.")
        size, gsd = (256, 375) if kind == "af" else (512, 20)
        grid = None
        crs_name = None
        for folder, (path, descriptions) in chip["layers"].items():
            with rasterio.open(path) as source_raster:
                if (source_raster.width, source_raster.height) != (size, size):
                    raise ValueError(f"{path.name}: ожидается растровая сетка {size}x{size}.")
                if source_raster.descriptions != tuple(descriptions):
                    raise ValueError(f"{path.name}: порядок или названия каналов не соответствуют ТЗ.")
                current_grid = (source_raster.crs, source_raster.transform)
                if grid is not None and grid != current_grid:
                    raise ValueError(f"Слои {chip_id} не совмещены на одной геосетке.")
                grid = current_grid
                if source_raster.crs:
                    crs_name = source_raster.crs.to_string()
                    if source_raster.crs.is_projected:
                        unit_factor = source_raster.crs.linear_units_factor[1]
                        if not np.allclose(np.asarray(source_raster.res) * unit_factor, gsd, rtol=0.01):
                            raise ValueError(f"{path.name}: размер пикселя должен быть {gsd} м.")
            destination = dataset / kind / folder / path.name
            destination.parent.mkdir(parents=True, exist_ok=True)
            shutil.copyfile(path, destination)
        row = metadata.get(chip_id, {})
        if row and (row.get("kind") != kind or int(row["width"]) != size or int(row["height"]) != size or float(row["gsd"]) != gsd):
            raise ValueError(f"meta.csv содержит неверную сетку для {chip_id}.")
        observed = _date_from_row(row, kind, supplied_date)
        scenes.append({"chip_id": chip_id, "kind": kind, "width": size, "height": size, "gsd": gsd,
                       "date": observed, "georeferenced": grid[0] is not None, "crs": crs_name})

    dataset.mkdir(parents=True, exist_ok=True)
    with (dataset / "meta.csv").open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=["chip_id", "kind", "height", "width", "gsd"], extrasaction="ignore")
        writer.writeheader()
        writer.writerows(scenes)
    expected_keys = {(scene["chip_id"], cls) for scene in scenes for cls in ([1] if scene["kind"] == "af" else [1, 2, 3])}
    keys = [(row["chip_id"], int(row["class_id"])) for row in template_rows] if template_rows else sorted(expected_keys)
    if len(keys) != len(set(keys)) or set(keys) != expected_keys:
        raise ValueError("sample_submission.csv не соответствует загруженным сценам.")
    with (dataset / "sample_submission.csv").open("w", encoding="utf-8", newline="") as stream:
        writer = csv.writer(stream)
        writer.writerow(["chip_id", "class_id", "rle"])
        writer.writerows((chip_id, cls, "") for chip_id, cls in keys)
    return scenes


def _stretch(images: list[np.ndarray]) -> list[np.ndarray]:
    output = [np.zeros_like(image, dtype=np.uint8) for image in images]
    for channel in range(images[0].shape[-1]):
        values = np.concatenate([image[..., channel].ravel() for image in images])
        values = values[np.isfinite(values) & (values > 0)]
        if not values.size:
            continue
        low, high = np.percentile(values, [2, 98])
        if high <= low:
            low, high = 0, max(float(high), 1)
        for source, target in zip(images, output):
            target[..., channel] = (np.clip(np.nan_to_num((source[..., channel] - low) / (high - low), nan=0), 0, 1) * 255).astype(np.uint8)
    return output


def _save_rgb(dataset: Path, output: Path, scene: dict, stage: str) -> str:
    path = dataset / "bs" / f"sentinel2_{stage}" / f"{scene['chip_id']}_Sentinel-2_{stage}.tif"
    with rasterio.open(path) as source:
        rgb = np.moveaxis(source.read([3, 2, 1]).astype(np.float32), 0, -1)
    name = f"{scene['chip_id']}.{stage}.png"
    Image.fromarray(_stretch([rgb])[0]).save(output / name)
    return name


def _write_mask_assets(dataset: Path, output: Path, scene: dict, mask: np.ndarray) -> tuple[str, str | None]:
    mask_name = f"{scene['chip_id']}.mask.png"
    Image.fromarray(COLORS[mask]).save(output / mask_name)
    if scene["kind"] == "af":
        path = dataset / "af" / "viirs" / f"{scene['chip_id']}_VIIRS_I1-I5.tif"
        with rasterio.open(path) as source:
            i4 = source.read(4).astype(np.float32)[..., None]
        thermal_name = f"{scene['chip_id']}.thermal.png"
        Image.fromarray(_stretch([np.repeat(i4, 3, axis=2)])[0]).save(output / thermal_name)
        return mask_name, thermal_name
    return mask_name, None


def _geo_assets(dataset: Path, output: Path, scene: dict, mask: np.ndarray, contours: list, hotspots: list) -> None:
    if not scene["georeferenced"]:
        return
    if scene["kind"] == "bs":
        reference = dataset / "bs" / "sentinel2_post" / f"{scene['chip_id']}_Sentinel-2_post.tif"
        classes = [1, 2, 3]
    else:
        reference = dataset / "af" / "viirs" / f"{scene['chip_id']}_VIIRS_I1-I5.tif"
        classes = [1]
    with rasterio.open(reference) as source:
        for cls in classes:
            binary = mask == cls
            for part, (geometry, _) in enumerate(shapes(binary.astype(np.uint8), mask=binary, transform=source.transform, connectivity=8)):
                wgs84 = transform_geom(source.crs, "EPSG:4326", geometry, precision=7)
                projected = project_geometry(TO_AREA.transform, shape(wgs84))
                contours.append({"type": "Feature", "geometry": wgs84, "properties": {
                    "contour_id": f"{scene['chip_id']}-{cls}-{part + 1}", "chip_id": scene["chip_id"],
                    "severity": cls, "area_ha": round(projected.area / 10000, 6), "date": scene["date"], "kind": scene["kind"],
                }})
        if scene["kind"] == "af":
            rows, cols = np.where(mask == 1)
            if len(rows):
                xs, ys = xy(source.transform, rows, cols)
                longs, lats = transform_points(source.crs, "EPSG:4326", xs, ys)
                hotspots.extend({"type": "Feature", "geometry": {"type": "Point", "coordinates": [lon, lat]},
                                 "properties": {"hotspot_id": f"{scene['chip_id']}-{row}-{col}", "chip_id": scene["chip_id"], "date": scene["date"], "kind": "af"}}
                                for row, col, lon, lat in zip(rows, cols, longs, lats))


def analyze_upload(archive: Path, dataset: Path, output: Path, requested_kind: str, supplied_date: str | None, threads: int) -> dict:
    verify_model()
    scenes = prepare_dataset(archive, dataset, requested_kind, supplied_date)
    output.mkdir(parents=True, exist_ok=True)
    run_service_model(dataset, output / "submission.csv", threads)
    prediction_rows = read_csv(output / "submission.csv")
    predictions = {(row["chip_id"], int(row["class_id"])): row["rle"] for row in prediction_rows}
    contours: list[dict] = []
    hotspots: list[dict] = []
    public_scenes = []
    total_fire_pixels = 0
    class_areas = [0.0, 0.0, 0.0]
    for scene in scenes:
        classes = [1] if scene["kind"] == "af" else [1, 2, 3]
        mask = np.zeros((scene["height"], scene["width"]), dtype=np.uint8)
        for cls in classes:
            binary = decode(predictions[scene["chip_id"], cls], mask.shape).astype(bool)
            if np.any(mask[binary]):
                raise RuntimeError(f"Пересекающиеся классы в прогнозе {scene['chip_id']}")
            mask[binary] = cls
        before = after = thermal = None
        if scene["kind"] == "bs":
            before = _save_rgb(dataset, output, scene, "pre")
            after = _save_rgb(dataset, output, scene, "post")
        else:
            _, thermal = _write_mask_assets(dataset, output, scene, mask)
        mask_name, _ = _write_mask_assets(dataset, output, scene, mask)
        _geo_assets(dataset, output, scene, mask, contours, hotspots)
        pixels = [int((mask == cls).sum()) for cls in (1, 2, 3)]
        if scene["kind"] == "af":
            total_fire_pixels += pixels[0]
        else:
            for index, count in enumerate(pixels):
                class_areas[index] += count * scene["gsd"] ** 2 / 10000
        public_scenes.append({**scene, "before": before, "after": after, "thermal": thermal, "mask": mask_name,
                              "class_areas_ha": [round(count * scene["gsd"] ** 2 / 10000, 6) for count in pixels] if scene["kind"] == "bs" else None})

    model_variant = os.getenv("BS_MODEL_VARIANT", "original").lower()
    result = {"job_id": "", "model_version": "0.7546-service-improved" if model_variant == "improved" else "0.7546", "model_variant": model_variant, "scenes": public_scenes, "georeferenced": any(scene["georeferenced"] for scene in scenes),
              "summary": {"fire_pixels": total_fire_pixels, "burn_total_ha": round(sum(class_areas), 6),
                          "class_1_ha": round(class_areas[0], 6), "class_2_ha": round(class_areas[1], 6), "class_3_ha": round(class_areas[2], 6),
                          "contour_count": len(contours), "hotspot_count": len(hotspots)},
              "contours": {"type": "FeatureCollection", "features": contours},
              "hotspots": {"type": "FeatureCollection", "features": hotspots},
              "notes": ["Площадь рассчитывается по числу пикселей и разрешению снимка; геометрии дополнительно переводятся в равновеликую EPSG:6933.",
                        "AF-пиксели показывают активное горение в момент съёмки и не являются площадью гари."]}
    (output / "result.json").write_text(json.dumps(result, ensure_ascii=False, allow_nan=False, indent=2), encoding="utf-8")
    (output / "contours.geojson").write_text(json.dumps(result["contours"], ensure_ascii=False, allow_nan=False), encoding="utf-8")
    (output / "hotspots.geojson").write_text(json.dumps(result["hotspots"], ensure_ascii=False, allow_nan=False), encoding="utf-8")
    with zipfile.ZipFile(output / "results.zip", "w", zipfile.ZIP_DEFLATED) as archive:
        for path in output.iterdir():
            if path.is_file() and path.name != "results.zip":
                archive.write(path, path.name)
    return result
