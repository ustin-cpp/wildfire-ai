"""Spatial filtering and area aggregation for one completed model result."""
from __future__ import annotations

from datetime import date

from pyproj import Transformer
from shapely.geometry import GeometryCollection, MultiPolygon, Polygon, box, mapping, shape
from shapely.ops import transform, unary_union

TO_AREA = Transformer.from_crs("EPSG:4326", "EPSG:6933", always_xy=True)
TO_WGS = Transformer.from_crs("EPSG:6933", "EPSG:4326", always_xy=True)


def _polygons(geometry):
    if isinstance(geometry, Polygon):
        if not geometry.is_empty and geometry.area > 0:
            yield geometry
    elif isinstance(geometry, (MultiPolygon, GeometryCollection)):
        for child in geometry.geoms:
            yield from _polygons(child)


def query_result(result, bbox, date_from, date_to):
    """Return WGS84 GeoJSON clipped to an optional bbox and date interval."""
    query_area = transform(TO_AREA.transform, box(*bbox)) if bbox else None
    query_box = box(*bbox) if bbox else None
    totals = [0.0, 0.0, 0.0]
    contours = []
    covered = GeometryCollection()

    def selected(feature):
        stamp = feature["properties"].get("date")
        if date_from or date_to:
            if not stamp:
                return False
            current = date.fromisoformat(stamp)
            return (not date_from or current >= date_from) and (not date_to or current <= date_to)
        return True

    candidates = sorted(
        (f for f in result["contours"]["features"] if selected(f)),
        key=lambda f: (f["properties"].get("date") or "", f["properties"]["contour_id"]),
        reverse=True,
    )
    for feature in candidates:
        geometry = transform(TO_AREA.transform, shape(feature["geometry"]))
        if query_area is not None:
            geometry = geometry.intersection(query_area)
        geometry = geometry.difference(covered)
        if geometry.is_empty:
            continue
        covered = unary_union([covered, geometry])
        for part in _polygons(geometry):
            area_ha = part.area / 10000
            properties = dict(feature["properties"])
            properties["area_ha"] = round(area_ha, 6)
            properties["contour_id"] = f"{properties['contour_id']}-{len(contours) + 1}"
            severity = int(properties["severity"])
            totals[severity - 1] += area_ha
            contours.append({
                "type": "Feature",
                "geometry": mapping(transform(TO_WGS.transform, part)),
                "properties": properties,
            })

    hotspots = [
        f for f in result["hotspots"]["features"]
        if selected(f) and (query_box is None or query_box.covers(shape(f["geometry"])))
    ]
    summary = {
        "burn_total_ha": round(sum(totals), 6),
        "class_1_ha": round(totals[0], 6),
        "class_2_ha": round(totals[1], 6),
        "class_3_ha": round(totals[2], 6),
        "hotspot_count": len(hotspots),
        "contour_count": len(contours),
        "date_from": date_from.isoformat() if date_from else None,
        "date_to": date_to.isoformat() if date_to else None,
        "area_method": "Equal-area EPSG:6933; overlapping contours counted once",
    }
    return {
        "type": "FeatureCollection",
        "features": contours,
        "hotspots": {"type": "FeatureCollection", "features": hotspots},
        "summary": summary,
    }
