"""
dxf_import.py — Extract a site boundary polygon and obstacle polygons from a
DXF (CAD interchange) file, in metres.

Real-world DXF exports are messy: boundaries are often drawn as disconnected
LINE/ARC segments rather than a single closed polyline, units vary (mm/cm/m/
inches/feet or unset), and small "existing structure" shapes can be nested
inside the boundary outline. This module handles all three.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import List, Optional, Tuple
import io

import ezdxf
from ezdxf.entities import Arc, Circle
from shapely.geometry import Polygon, LineString
from shapely.ops import polygonize, unary_union


# DXF $INSUNITS codes -> metres-per-unit
_UNIT_TO_METRES = {
    0: 1.0,      # unitless -> assume metres (most common for site plans)
    1: 0.0254,   # inches
    2: 0.3048,   # feet
    3: 1609.34,  # miles
    4: 0.001,    # millimetres
    5: 0.01,     # centimetres
    6: 1.0,      # metres
    8: 0.000001, # microns
    9: 0.0000254,# mils
    10: 0.9144,  # yards
}

BOUNDARY_LAYER_HINTS = ("boundary", "site", "property", "plot", "land", "parcel")
OBSTACLE_LAYER_HINTS = ("obstacle", "existing", "structure", "building", "no-build", "nobuild", "exclusion")


@dataclass
class DxfImportResult:
    boundary: Polygon
    obstacles: List[Polygon]
    detected_unit: str
    unit_scale: float           # metres per DXF drawing unit, as applied
    warnings: List[str]


class DxfImportError(ValueError):
    pass


def _arc_to_points(arc: Arc, segments_per_360: int = 64) -> List[Tuple[float, float]]:
    import math
    cx, cy = arc.dxf.center.x, arc.dxf.center.y
    r = arc.dxf.radius
    a0 = math.radians(arc.dxf.start_angle)
    a1 = math.radians(arc.dxf.end_angle)
    if a1 <= a0:
        a1 += 2 * math.pi
    n = max(2, int(segments_per_360 * (a1 - a0) / (2 * math.pi)) + 1)
    return [(cx + r * math.cos(a0 + (a1 - a0) * i / n), cy + r * math.sin(a0 + (a1 - a0) * i / n)) for i in range(n + 1)]


def _circle_to_polygon(circle: Circle, segments: int = 64) -> Polygon:
    import math
    cx, cy = circle.dxf.center.x, circle.dxf.center.y
    r = circle.dxf.radius
    pts = [(cx + r * math.cos(2 * math.pi * i / segments), cy + r * math.sin(2 * math.pi * i / segments)) for i in range(segments)]
    return Polygon(pts)


def _collect_linework(msp) -> Tuple[List[LineString], List[Polygon], List[Tuple[str, object]]]:
    """Walk modelspace entities, returning (open/closed line segments as
    LineStrings for polygonize, standalone closed polygons from CIRCLE,
    and a list of (layer, shapely_geom) for every individually closed
    polyline/circle so layer-name hints can be matched directly).
    """
    segments: List[LineString] = []
    circle_polys: List[Polygon] = []
    closed_by_layer: List[Tuple[str, object]] = []

    for e in msp:
        etype = e.dxftype()
        layer = (e.dxf.layer or "").lower()

        if etype == "LWPOLYLINE":
            pts = [(p[0], p[1]) for p in e.get_points()]
            if len(pts) < 2:
                continue
            if e.closed and len(pts) >= 3:
                poly = Polygon(pts)
                if poly.is_valid and poly.area > 0:
                    closed_by_layer.append((layer, poly))
                    segments.append(LineString(pts + [pts[0]]))
                    continue
            segments.append(LineString(pts))

        elif etype == "POLYLINE":
            pts = [(v.dxf.location.x, v.dxf.location.y) for v in e.vertices]
            if len(pts) < 2:
                continue
            is_closed = bool(e.is_closed)
            if is_closed and len(pts) >= 3:
                poly = Polygon(pts)
                if poly.is_valid and poly.area > 0:
                    closed_by_layer.append((layer, poly))
                    segments.append(LineString(pts + [pts[0]]))
                    continue
            segments.append(LineString(pts))

        elif etype == "LINE":
            p0 = (e.dxf.start.x, e.dxf.start.y)
            p1 = (e.dxf.end.x, e.dxf.end.y)
            if p0 != p1:
                segments.append(LineString([p0, p1]))

        elif etype == "ARC":
            pts = _arc_to_points(e)
            if len(pts) >= 2:
                segments.append(LineString(pts))

        elif etype == "CIRCLE":
            poly = _circle_to_polygon(e)
            circle_polys.append(poly)
            closed_by_layer.append((layer, poly))
            segments.append(LineString(list(poly.exterior.coords)))

        # SPLINE / ELLIPSE / HATCH boundaries are intentionally out of scope
        # for v1 — most site-plan boundaries are polylines, lines, or arcs.

    return segments, circle_polys, closed_by_layer


def _detect_unit(doc) -> Tuple[str, float]:
    code = doc.header.get("$INSUNITS", 0)
    names = {0: "unitless (assumed metres)", 1: "inches", 2: "feet", 3: "miles", 4: "millimetres",
             5: "centimetres", 6: "metres", 8: "microns", 9: "mils", 10: "yards"}
    scale = _UNIT_TO_METRES.get(code, 1.0)
    return names.get(code, f"unknown (code {code}, assumed metres)"), scale


def import_dxf(
    file_bytes: bytes,
    boundary_layer: Optional[str] = None,
    manual_unit_scale: Optional[float] = None,
) -> DxfImportResult:
    """Parse a DXF file's bytes into a boundary polygon + obstacle polygons,
    in metres.

    boundary_layer: optional exact/substring layer name to force as the
        boundary (case-insensitive). If None, auto-detects via common layer
        name hints, falling back to "largest closed shape wins".
    manual_unit_scale: if provided, overrides DXF header unit detection
        (metres per drawing unit).
    """
    warnings: List[str] = []

    try:
        doc = ezdxf.read(io.StringIO(file_bytes.decode("utf-8", errors="replace")))
    except Exception:
        try:
            import tempfile, os
            with tempfile.NamedTemporaryFile(suffix=".dxf", delete=False) as tf:
                tf.write(file_bytes)
                tmp_path = tf.name
            try:
                doc = ezdxf.readfile(tmp_path)
            finally:
                os.unlink(tmp_path)
        except Exception as e:
            raise DxfImportError(f"Couldn't parse this file as DXF: {e}")

    msp = doc.modelspace()
    segments, circle_polys, closed_by_layer = _collect_linework(msp)

    if not segments and not closed_by_layer:
        raise DxfImportError(
            "No usable geometry found (no LWPOLYLINE, POLYLINE, LINE, ARC, or CIRCLE entities "
            "in modelspace). Check the file was exported with geometry on visible layers."
        )

    detected_unit, auto_scale = _detect_unit(doc)
    unit_scale = manual_unit_scale if manual_unit_scale is not None else auto_scale

    # Build the planar face arrangement from all linework (handles
    # disconnected-segment boundaries commonly seen in real exports). Faces
    # from polygonize() are the sole geometry source of truth — a fully
    # nested closed shape naturally becomes an interior ring (hole) of its
    # enclosing face, which is exactly the "boundary minus obstacle"
    # semantics we want. We deliberately do NOT also add each closed
    # entity's own solid polygon as a separate candidate: that would
    # duplicate/compete with the (more correct) hole-aware face and was the
    # source of a real bug (a nested obstacle's enclosing face and the
    # "naive solid" version of the same outline both appearing as oversized
    # phantom obstacles).
    candidate_faces: List[Polygon] = []
    if segments:
        try:
            faces = list(polygonize(unary_union(segments)))
            for f in faces:
                if f.is_valid and f.area > 0:
                    candidate_faces.append(f)
        except Exception as e:
            warnings.append(f"Polygon assembly from line segments partially failed: {e}")

    if not candidate_faces:
        raise DxfImportError(
            "Found drawing entities, but none form a closed shape. The boundary "
            "must be a closed polyline, or a set of lines/arcs that fully connect into a loop."
        )

    def _face_layer(face: Polygon) -> Optional[str]:
        """Best-effort: does this face's exterior ring match a closed
        entity's own ring (ignoring that entity's holes, since the entity
        itself never has holes — only the face derived from it can)? Used
        purely to let layer-name hints steer boundary selection.
        """
        face_ext = Polygon(face.exterior.coords)
        for layer, entity_poly in closed_by_layer:
            if face_ext.equals(entity_poly) or face_ext.symmetric_difference(entity_poly).area < 1e-6 * max(face_ext.area, 1):
                return layer
        return None

    # Choose the boundary: explicit layer hint > layer-name heuristic > largest area.
    boundary_poly = None
    boundary_source = None

    def _match_by_layer(predicate) -> Optional[Polygon]:
        matches = [f for f in candidate_faces if (lyr := _face_layer(f)) and predicate(lyr)]
        return max(matches, key=lambda p: p.area) if matches else None

    if boundary_layer:
        boundary_poly = _match_by_layer(lambda lyr: boundary_layer.lower() in lyr)
        if boundary_poly is not None:
            boundary_source = f"layer match '{boundary_layer}'"

    if boundary_poly is None:
        for hint in BOUNDARY_LAYER_HINTS:
            boundary_poly = _match_by_layer(lambda lyr, h=hint: h in lyr)
            if boundary_poly is not None:
                boundary_source = f"layer name hint '{hint}'"
                break

    if boundary_poly is None:
        boundary_poly = max(candidate_faces, key=lambda p: p.area)
        boundary_source = "largest closed shape (no boundary layer detected)"

    warnings.append(f"Boundary selected via: {boundary_source}.")

    # Obstacles: every interior ring of the chosen boundary face (already
    # correctly captures nested shapes, whether they touch the outer ring or
    # are fully disjoint-but-enclosed) PLUS any other candidate face that
    # sits inside the boundary's footprint but wasn't already absorbed as a
    # hole (e.g. a small closed loop that happens to share no topology with
    # the boundary ring at all, drawn as a fully separate sub-region).
    obstacles: List[Polygon] = []
    boundary_exterior = Polygon(boundary_poly.exterior.coords)

    for interior in boundary_poly.interiors:
        obstacles.append(Polygon(interior.coords))

    for f in candidate_faces:
        if f.equals(boundary_poly):
            continue
        if f.area <= 0 or f.area >= boundary_exterior.area * 0.98:
            continue
        if boundary_exterior.contains(f.representative_point()):
            already = any(abs(f.area - o.area) < 1e-6 and f.centroid.distance(o.centroid) < 1e-6 for o in obstacles)
            if not already:
                obstacles.append(f)

    boundary_m = _scale_polygon(boundary_exterior, unit_scale)
    obstacles_m = [_scale_polygon(o, unit_scale) for o in obstacles]

    if not boundary_m.is_valid or boundary_m.area <= 0:
        raise DxfImportError("The detected boundary polygon is invalid or has zero area.")

    return DxfImportResult(
        boundary=boundary_m,
        obstacles=obstacles_m,
        detected_unit=detected_unit,
        unit_scale=unit_scale,
        warnings=warnings,
    )


def _scale_polygon(poly: Polygon, scale: float) -> Polygon:
    from shapely.affinity import scale as shapely_scale
    return shapely_scale(poly, xfact=scale, yfact=scale, origin=(0, 0))
