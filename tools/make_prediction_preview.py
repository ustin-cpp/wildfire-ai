"""Plot two predicted burn-severity examples without reading test metadata or labels."""

from __future__ import annotations

import argparse
import csv
from pathlib import Path
import re
import sys

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import BoundaryNorm, ListedColormap
from matplotlib.patches import Patch
import numpy as np
import rasterio


PACKAGE_ROOT = Path(__file__).resolve().parents[1] / "wildfire-07546"
sys.path.insert(0, str(PACKAGE_ROOT / "src"))
from wildfire.rle import decode


def select_examples(areas_path: Path) -> list[tuple[str, float, str]]:
    """Select the nearest-to-median positive area and a distinct maximum."""
    areas: dict[str, float] = {}
    with areas_path.open(encoding="utf-8-sig", newline="") as stream:
        for row in csv.DictReader(stream):
            chip = row["chip_id"]
            if not re.fullmatch(r"BS_[A-Za-z0-9_]+", chip):
                raise ValueError(f"Unexpected BS chip identifier: {chip!r}")
            if chip in areas:
                raise ValueError(f"Duplicate chip in area table: {chip}")
            area = float(row["burn_total_ha"])
            if not np.isfinite(area) or area < 0:
                raise ValueError(f"Invalid predicted area for {chip}")
            areas[chip] = area
    positive = [(chip, area) for chip, area in areas.items() if area > 0]
    if len(positive) < 2:
        raise ValueError("The preview requires two distinct BS chips with positive predicted area")
    median = float(np.median([area for _, area in positive]))
    largest = min(positive, key=lambda item: (-item[1], item[0]))
    # Exclude the maximum only to guarantee two different examples in a tie.
    representative = min(
        (item for item in positive if item[0] != largest[0]),
        key=lambda item: (abs(item[1] - median), item[0]),
    )
    return [
        (*representative, "Пример около медианы положительных площадей"),
        (*largest, "Максимальная предсказанная площадь"),
    ]


def read_predictions(submission_path: Path, chips: set[str]) -> dict[tuple[str, int], str]:
    predictions: dict[tuple[str, int], str] = {}
    with submission_path.open(encoding="utf-8-sig", newline="") as stream:
        for row in csv.DictReader(stream):
            if row["chip_id"] not in chips:
                continue
            key = (row["chip_id"], int(row["class_id"]))
            if key[1] not in (1, 2, 3) or key in predictions:
                raise ValueError(f"Unexpected or duplicate prediction pair: {key}")
            predictions[key] = row["rle"]
    expected = {(chip, severity) for chip in chips for severity in (1, 2, 3)}
    if set(predictions) != expected:
        raise ValueError("Missing BS class predictions for the selected examples")
    return predictions


def read_rgb(data_path: Path, chip: str, stage: str) -> np.ndarray:
    path = data_path / "bs" / f"sentinel2_{stage}" / f"{chip}_Sentinel-2_{stage}.tif"
    with rasterio.open(path) as source:
        if (source.height, source.width) != (512, 512):
            raise ValueError(f"Expected a 512 x 512 BS raster: {path.name}")
        if tuple(source.descriptions[index] for index in (2, 1, 0)) != ("B4", "B3", "B2"):
            raise ValueError(f"Unexpected RGB band descriptions: {path.name}")
        # Rasterio uses one-based band numbers; B4/B3/B2 are array indices 2/1/0.
        return np.moveaxis(source.read([3, 2, 1]).astype(np.float32), 0, -1)


def stretch_pair(before: np.ndarray, after: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Use the same positive-value 2/98-percentile limits before and after, per channel."""
    rendered = [np.zeros_like(before), np.zeros_like(after)]
    for channel in range(3):
        pooled = np.concatenate((before[..., channel].ravel(), after[..., channel].ravel()))
        positive = pooled[np.isfinite(pooled) & (pooled > 0)]
        if positive.size == 0:
            continue
        low, high = np.percentile(positive, [2, 98])
        if high <= low:
            low, high = 0.0, max(float(high), 1.0)
        for image, output in zip((before, after), rendered):
            source = image[..., channel]
            valid = np.isfinite(source) & (source > 0)
            output[..., channel][valid] = np.clip((source[valid] - low) / (high - low), 0, 1)
    return rendered[0], rendered[1]


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=Path("data/test"))
    parser.add_argument("--submission", type=Path, default=Path("results/submission.csv"))
    parser.add_argument("--areas", type=Path, default=Path("results/submission.bs_areas.csv"))
    parser.add_argument("--output", type=Path, default=Path("results/prediction_preview.png"))
    args = parser.parse_args()
    if args.output.resolve() in (args.submission.resolve(), args.areas.resolve()):
        raise ValueError("The output image must not overwrite an input table")
    examples = select_examples(args.areas)
    predictions = read_predictions(args.submission, {chip for chip, _, _ in examples})
    plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 10})
    colors = ["#19212b", "#f5d744", "#f58a32", "#d93535"]
    cmap = ListedColormap(colors)
    norm = BoundaryNorm([-0.5, 0.5, 1.5, 2.5, 3.5], cmap.N)
    figure, axes = plt.subplots(2, 3, figsize=(15, 9), dpi=150)
    for row, (chip, area, selection) in enumerate(examples):
        before, after = stretch_pair(read_rgb(args.data, chip, "pre"), read_rgb(args.data, chip, "post"))
        mask = np.zeros((512, 512), dtype=np.uint8)
        for severity in (1, 2, 3):
            binary = decode(predictions[(chip, severity)], mask.shape).astype(bool)
            if np.any(mask[binary]):
                raise ValueError(f"Overlapping BS severity predictions: {chip}")
            mask[binary] = severity
        if not np.isclose(np.count_nonzero(mask) * 0.04, area, rtol=0, atol=0.01):
            raise ValueError(f"Area table and predicted mask disagree for {chip}")
        axes[row, 0].imshow(before, interpolation="nearest")
        axes[row, 1].imshow(after, interpolation="nearest")
        axes[row, 2].imshow(mask, cmap=cmap, norm=norm, interpolation="nearest")
        axes[row, 0].set_title(f"{chip} · Sentinel-2: до\n{selection}", fontsize=9)
        axes[row, 1].set_title("Sentinel-2: после")
        area_label = f"{area:,.1f}".replace(",", " ").replace(".", ",")
        axes[row, 2].set_title(f"Прогноз степени повреждения\nПлощадь гари: {area_label} га")
        for axis in axes[row]:
            axis.set_axis_off()
    figure.suptitle("Предсказания модели. Правильные ответы теста недоступны.", fontsize=16, y=0.98)
    figure.legend(
        handles=[Patch(facecolor=color, label=label) for color, label in zip(colors, ["0 — фон", "1 — слабая", "2 — средняя", "3 — сильная"])],
        loc="lower center", ncol=4, bbox_to_anchor=(0.5, 0.015), frameon=False,
    )
    figure.text(0.5, 0.065, "RGB: общая шкала яркости до/после; 2–98-й процентили положительных значений каждого канала.", ha="center", fontsize=9, color="#555555")
    figure.subplots_adjust(left=0.025, right=0.975, top=0.88, bottom=0.11, wspace=0.07, hspace=0.22)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    figure.savefig(args.output, dpi=150, facecolor="white")
    plt.close(figure)
    print(f"Saved preview: {args.output.resolve()}")


if __name__ == "__main__":
    main()
