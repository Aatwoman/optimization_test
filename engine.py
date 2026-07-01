"""
engine.py — Site rasterization + CP-SAT space-optimization engine.

Pipeline:
  1. rasterize(): boundary polygon (with holes/obstacles) -> boolean buildable grid,
     at a chosen cell resolution, after applying a clearance/setback buffer.
  2. decompose_blocked(): the *unbuildable* cells (outside boundary, inside obstacles,
     inside setback) are merged into a small set of axis-aligned rectangles.
  3. pack(): building footprints (with required inter-building/obstacle spacing) are
     placed via CP-SAT's NoOverlap2D, treating the blocked rectangles as fixed,
     always-present intervals and each building as an optional interval (so the
     solver can legally drop ones that don't fit) maximizing placed area.

All internal geometry is done in *grid cells*; callers convert to/from real-world
metres via `cell_size`.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import List, Tuple, Optional

import numpy as np
from shapely.geometry import Polygon, MultiPolygon, box as shapely_box
from shapely.ops import unary_union
from shapely.prepared import prep
from ortools.sat.python import cp_model


# ──────────────────────────────────────────────────────────────────────────
# Rasterization
# ──────────────────────────────────────────────────────────────────────────

@dataclass
class Grid:
    mask: np.ndarray          # bool[h, w], True = buildable
    cell_size: float          # metres per cell
    origin_x: float           # world-space x of grid cell (0,0)'s min corner
    origin_y: float
    width: int                # cols
    height: int                # rows


def rasterize(
    boundary: Polygon,
    obstacles: List[Polygon],
    cell_size: float,
    setback: float,
) -> Grid:
    """Conservative rasterization: a cell is buildable only if it is FULLY
    inside (boundary shrunk by setback) AND FULLY outside every (obstacle
    grown by setback). Using shapely `covers`/`intersects` directly on each
    cell box (rather than corner/center sampling) avoids the classic
    boundary-straddling false positive.
    """
    shrunk = boundary.buffer(-setback, join_style=2) if setback > 0 else boundary
    if shrunk.is_empty:
        raise ValueError("Setback/clearance is too large — no buildable area remains.")

    grown_obstacles = [o.buffer(setback, join_style=2) for o in obstacles if not o.is_empty]
    blocked_union = unary_union(grown_obstacles) if grown_obstacles else None

    minx, miny, maxx, maxy = boundary.bounds
    width = max(1, int(np.ceil((maxx - minx) / cell_size)))
    height = max(1, int(np.ceil((maxy - miny) / cell_size)))

    prepared_shrunk = prep(shrunk)
    prepared_blocked = prep(blocked_union) if blocked_union is not None and not blocked_union.is_empty else None

    mask = np.zeros((height, width), dtype=bool)
    for row in range(height):
        cy0 = miny + row * cell_size
        cy1 = cy0 + cell_size
        for col in range(width):
            cx0 = minx + col * cell_size
            cx1 = cx0 + cell_size
            cell = shapely_box(cx0, cy0, cx1, cy1)
            if not prepared_shrunk.covers(cell):
                continue
            if prepared_blocked is not None and prepared_blocked.intersects(cell):
                continue
            mask[row, col] = True

    return Grid(mask=mask, cell_size=cell_size, origin_x=minx, origin_y=miny, width=width, height=height)


# ──────────────────────────────────────────────────────────────────────────
# Blocked-area rectangle decomposition
# ──────────────────────────────────────────────────────────────────────────

@dataclass
class Rect:
    x: int
    y: int
    w: int
    h: int


def decompose_blocked(mask: np.ndarray) -> List[Rect]:
    """Greedy row-merge decomposition of the *blocked* (False) cells of `mask`
    into a small set of non-overlapping rectangles. Doesn't need to be minimal,
    just correct and small enough for CP-SAT (typically tens of rects, not
    one-per-cell).

    Algorithm: for each row, find maximal runs of blocked cells (row spans).
    Then merge vertically adjacent rows that share an identical span into a
    single rectangle (classic histogram-merge).
    """
    h, w = mask.shape
    blocked = ~mask

    # row spans per row: list of (col_start, col_end_exclusive)
    row_spans: List[List[Tuple[int, int]]] = []
    for r in range(h):
        spans = []
        c = 0
        while c < w:
            if blocked[r, c]:
                c0 = c
                while c < w and blocked[r, c]:
                    c += 1
                spans.append((c0, c))
            else:
                c += 1
        row_spans.append(spans)

    rects: List[Rect] = []
    active: dict[Tuple[int, int], int] = {}  # span -> start_row

    def flush(span, start_row, end_row):
        c0, c1 = span
        rects.append(Rect(x=c0, y=start_row, w=c1 - c0, h=end_row - start_row))

    for r in range(h):
        current_spans = set(row_spans[r])
        # close out spans no longer present
        for span in list(active.keys()):
            if span not in current_spans:
                flush(span, active[span], r)
                del active[span]
        # open new spans
        for span in current_spans:
            if span not in active:
                active[span] = r
    for span, start_row in active.items():
        flush(span, start_row, h)

    return rects


# ──────────────────────────────────────────────────────────────────────────
# CP-SAT packing
# ──────────────────────────────────────────────────────────────────────────

@dataclass
class BuildingSpec:
    id: str
    name: str
    width: float       # metres
    height: float       # metres
    count: int = 1
    allow_rotate: bool = True
    color: str = "#4A90D9"


@dataclass
class Placement:
    spec_id: str
    instance: int
    name: str
    color: str
    x: float            # metres, world space (already includes grid origin)
    y: float
    w: float             # placed width (post-rotation)
    h: float             # placed height


@dataclass
class PackResult:
    placements: List[Placement]
    unplaced: List[Tuple[str, int]]   # (spec_id, count_unplaced)
    status: str
    grid: Grid


def pack(
    grid: Grid,
    specs: List[BuildingSpec],
    spacing: float,
    time_limit_s: float = 15.0,
    locked: Optional[List[Placement]] = None,
) -> PackResult:
    """Pack building instances into `grid`'s buildable area using CP-SAT.

    `spacing` (metres) is the minimum clearance required between any two
    placed buildings. It's enforced via the standard trailing-edge inflation
    trick: each movable building's collision interval is extended by
    `spacing` past its true edge, so two such intervals not overlapping
    guarantees >= spacing real gap between the true footprints. Fixed
    blocked-area rectangles (boundary/obstacle exclusion) are left
    un-inflated since that clearance is already baked into the buildable
    mask via `setback` in rasterize().
    """
    cell = grid.cell_size
    spacing_cells = max(0, int(round(spacing / cell)))

    blocked_rects = decompose_blocked(grid.mask)

    model = cp_model.CpModel()

    # Bounding box buildings may be placed within (grid extents).
    W, H = grid.width, grid.height

    x_intervals = []
    y_intervals = []

    # Fixed blocked-area intervals (always present, NOT inflated). They are
    # mutually non-overlapping by construction (decompose_blocked guarantees
    # this), and they exactly tile the non-buildable region. Boundary/obstacle
    # clearance is already baked into the buildable mask via `setback` in
    # rasterize(), so no extra inflation is needed (or safe) here — inflating
    # adjacent blocked rects would make two *mandatory* intervals overlap each
    # other, which is unsatisfiable by definition.
    for br in blocked_rects:
        xi = model.NewIntervalVar(br.x, br.w, br.x + br.w, f"blockedX_{br.x}_{br.y}")
        yi = model.NewIntervalVar(br.y, br.h, br.y + br.h, f"blockedY_{br.x}_{br.y}")
        x_intervals.append(xi)
        y_intervals.append(yi)

    # Locked (pre-existing, must-keep) buildings -> fixed, true footprint.
    for lp in (locked or []):
        lx0 = int(round((lp.x - grid.origin_x) / cell))
        ly0 = int(round((lp.y - grid.origin_y) / cell))
        lw = max(1, int(round(lp.w / cell)))
        lh = max(1, int(round(lp.h / cell)))
        xi = model.NewIntervalVar(lx0, lw, lx0 + lw, f"lockedX_{lp.spec_id}_{lp.instance}")
        yi = model.NewIntervalVar(ly0, lh, ly0 + lh, f"lockedY_{lp.spec_id}_{lp.instance}")
        x_intervals.append(xi)
        y_intervals.append(yi)

    # Movable building instances.
    presence_vars = []
    placement_meta = []  # (spec, instance, presence, x_start, y_start, w_cells, h_cells, rot_bool_or_None)

    instance_idx = 0
    for spec in specs:
        w_cells = max(1, int(round(spec.width / cell)))
        h_cells = max(1, int(round(spec.height / cell)))
        for inst in range(spec.count):
            instance_idx += 1
            presence = model.NewBoolVar(f"present_{spec.id}_{inst}")

            if spec.allow_rotate and w_cells != h_cells:
                rotated = model.NewBoolVar(f"rot_{spec.id}_{inst}")
                # effective extents depend on rotation; model both via a
                # single pair of dims chosen via two mutually-exclusive cases.
                bw = model.NewIntVar(min(w_cells, h_cells), max(w_cells, h_cells), f"bw_{spec.id}_{inst}")
                bh = model.NewIntVar(min(w_cells, h_cells), max(w_cells, h_cells), f"bh_{spec.id}_{inst}")
                model.Add(bw == w_cells).OnlyEnforceIf(rotated.Not())
                model.Add(bh == h_cells).OnlyEnforceIf(rotated.Not())
                model.Add(bw == h_cells).OnlyEnforceIf(rotated)
                model.Add(bh == w_cells).OnlyEnforceIf(rotated)
            else:
                rotated = None
                bw_v, bh_v = w_cells, h_cells
                bw = model.NewConstant(bw_v)
                bh = model.NewConstant(bh_v)

            max_dim = max(w_cells, h_cells)  # generous bound, covers rotation too
            max_x_start = max(0, W - 1)
            max_y_start = max(0, H - 1)
            x_start = model.NewIntVar(0, max_x_start, f"x_{spec.id}_{inst}")
            y_start = model.NewIntVar(0, max_y_start, f"y_{spec.id}_{inst}")
            # Domains are sized to comfortably hold the arithmetic result even
            # for a building bigger than the grid (which must still be
            # *representable* so the solver can set presence=False instead of
            # the whole model becoming infeasible).
            x_end = model.NewIntVar(0, max_x_start + max_dim, f"xe_{spec.id}_{inst}")
            y_end = model.NewIntVar(0, max_y_start + max_dim, f"ye_{spec.id}_{inst}")
            model.Add(x_end == x_start + bw)
            model.Add(y_end == y_start + bh)
            # Only require the true footprint to fit inside the grid when the
            # building is actually placed.
            model.Add(x_end <= W).OnlyEnforceIf(presence)
            model.Add(y_end <= H).OnlyEnforceIf(presence)

            # Collision-purpose intervals extend `spacing_cells` past BOTH
            # true edges (symmetric inflation). This is required (not just
            # trailing-edge) because fixed objects (locked buildings, the
            # blocked-area rects representing boundary/obstacle exclusion)
            # are intentionally left un-inflated — two fixed objects are
            # allowed to legitimately touch (e.g. the obstacle-exclusion
            # tiling, or an existing building flush against the boundary),
            # so spacing can only be enforced from the movable side. A
            # movable interval inflated by `spacing` on both edges guarantees
            # >= spacing real-world gap from ANY un-inflated fixed object
            # regardless of which side it's on. Between two movable
            # buildings this is mildly conservative (effectively keeps them
            # >= spacing apart with some margin to spare), which is an
            # acceptable trade-off for guaranteed correctness. The *true*
            # footprint used for rendering is [x_start, x_end) / [y_start,
            # y_end) — inflation only affects what the solver checks.
            x_start_inflated = model.NewIntVar(-spacing_cells, max_x_start, f"xsi0_{spec.id}_{inst}")
            y_start_inflated = model.NewIntVar(-spacing_cells, max_y_start, f"ysi0_{spec.id}_{inst}")
            model.Add(x_start_inflated == x_start - spacing_cells)
            model.Add(y_start_inflated == y_start - spacing_cells)
            x_size_inflated = model.NewIntVar(0, max_dim + 2 * spacing_cells, f"xsi_{spec.id}_{inst}")
            y_size_inflated = model.NewIntVar(0, max_dim + 2 * spacing_cells, f"ysi_{spec.id}_{inst}")
            model.Add(x_size_inflated == bw + 2 * spacing_cells)
            model.Add(y_size_inflated == bh + 2 * spacing_cells)
            x_end_inflated = model.NewIntVar(-spacing_cells, max_x_start + max_dim + spacing_cells, f"xei_{spec.id}_{inst}")
            y_end_inflated = model.NewIntVar(-spacing_cells, max_y_start + max_dim + spacing_cells, f"yei_{spec.id}_{inst}")
            model.Add(x_end_inflated == x_start_inflated + x_size_inflated)
            model.Add(y_end_inflated == y_start_inflated + y_size_inflated)

            xi = model.NewOptionalIntervalVar(x_start_inflated, x_size_inflated, x_end_inflated, presence, f"bX_{spec.id}_{inst}")
            yi = model.NewOptionalIntervalVar(y_start_inflated, y_size_inflated, y_end_inflated, presence, f"bY_{spec.id}_{inst}")
            x_intervals.append(xi)
            y_intervals.append(yi)

            presence_vars.append(presence)
            placement_meta.append((spec, inst, presence, x_start, y_start, bw, bh, rotated))

    model.AddNoOverlap2D(x_intervals, y_intervals)

    # Objective: maximize placed footprint area (favors fitting bigger/more
    # buildings rather than just maximizing raw count). Scaled by 100 to keep
    # everything in integers since width/height are metres (floats).
    model.Maximize(sum(
        meta[2] * int(round(meta[0].width * meta[0].height * 100))
        for meta in placement_meta
    ))

    solver = cp_model.CpSolver()
    solver.parameters.max_time_in_seconds = time_limit_s
    solver.parameters.num_search_workers = 8
    status = solver.Solve(model)

    status_name = solver.StatusName(status)
    placements: List[Placement] = []
    unplaced_counts: dict[str, int] = {s.id: 0 for s in specs}

    if status in (cp_model.OPTIMAL, cp_model.FEASIBLE):
        for spec, inst, presence, x_start, y_start, bw, bh, rotated in placement_meta:
            if solver.Value(presence):
                gx = solver.Value(x_start)
                gy = solver.Value(y_start)
                gw = solver.Value(bw)
                gh = solver.Value(bh)
                placements.append(Placement(
                    spec_id=spec.id,
                    instance=inst,
                    name=spec.name,
                    color=spec.color,
                    x=grid.origin_x + gx * cell,
                    y=grid.origin_y + gy * cell,
                    w=gw * cell,
                    h=gh * cell,
                ))
            else:
                unplaced_counts[spec.id] += 1
    else:
        for s in specs:
            unplaced_counts[s.id] = s.count

    unplaced = [(sid, n) for sid, n in unplaced_counts.items() if n > 0]
    return PackResult(placements=placements, unplaced=unplaced, status=status_name, grid=grid)
