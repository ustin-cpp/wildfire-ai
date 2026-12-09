"""Input manifest checks and independent submission validation."""
import csv
import hashlib
import re
from pathlib import Path
import numpy as np
from .rle import decode


def read_csv(path):
    with Path(path).open(encoding="utf-8-sig", newline="") as stream:
        return list(csv.DictReader(stream))


def sha256(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def read_manifests(data):
    data = Path(data)
    metadata = read_csv(data / "meta.csv")
    template = read_csv(data / "sample_submission.csv")
    by_id = {}
    expected = set()
    for row in metadata:
        cid = row.get("chip_id", "")
        if not re.fullmatch(r"[A-Za-z0-9_-]+", cid) or cid in by_id:
            raise ValueError(f"Invalid or duplicate chip_id: {cid!r}")
        kind = row.get("kind")
        if kind not in ("af", "bs"):
            raise ValueError(f"Unknown kind for {cid}: {kind}")
        shape = (int(row["height"]), int(row["width"]))
        expected_shape = (256, 256) if kind == "af" else (512, 512)
        expected_gsd = 375 if kind == "af" else 20
        if shape != expected_shape or float(row["gsd"]) != expected_gsd:
            raise ValueError(f"Unexpected grid for {cid}: {shape}, gsd={row['gsd']}")
        by_id[cid] = row
        expected.update((cid, k) for k in ([1] if kind == "af" else [1, 2, 3]))
    keys = [(row["chip_id"], int(row["class_id"])) for row in template]
    if not keys or len(keys) != len(set(keys)) or set(keys) != expected:
        raise ValueError("Template keys must exactly match all chips/classes in meta.csv")
    return by_id, keys


def validate(path, metadata, template_keys):
    rows = read_csv(path)
    if any(set(row) != {"chip_id", "class_id", "rle"} for row in rows):
        raise ValueError("Submission must contain exactly chip_id,class_id,rle columns")
    keys = [(row["chip_id"], int(row["class_id"])) for row in rows]
    if len(keys) != len(set(keys)) or set(keys) != set(template_keys):
        raise ValueError("Submission keys do not exactly match the template")
    grouped = {}
    for row in rows:
        cid = row["chip_id"]
        grouped.setdefault(cid, []).append(row)
    counts = {"af": 0, "bs": 0}
    class_pixels = {"af": [0], "bs": [0, 0, 0]}
    for cid, items in grouped.items():
        meta = metadata[cid]
        shape = (int(meta["height"]), int(meta["width"]))
        occupied = np.zeros(shape, dtype=bool)
        for row in items:
            binary = decode(row["rle"], shape).astype(bool)
            if (occupied & binary).any():
                raise ValueError(f"Classes overlap in {cid}")
            occupied |= binary
            class_pixels[meta["kind"]][int(row["class_id"]) - 1] += int(binary.sum())
        counts[meta["kind"]] += 1
    return {"rows": len(rows), "chips": len(grouped), "af_chips": counts["af"], "bs_chips": counts["bs"],
            "exact_template_keys": True, "rle_valid": True, "nonoverlapping_classes": True,
            "empty_rle_rows": sum(row["rle"] == "" for row in rows), "class_pixels": class_pixels,
            "submission_sha256": sha256(path)}
