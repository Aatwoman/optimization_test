# Construction Site Planner · v9.0

**CAD Import → OR-Tools Space Optimization → Interactive SVG Canvas**

Upload a DXF site drawing, define what buildings you need, click Auto-Arrange, and the CP-SAT solver finds the densest feasible layout in seconds.

---

## Quick start

```bash
pip install -r requirements.txt
streamlit run app.py
```

Or host on Streamlit Community Cloud — just push the three files and set the repo root.

---

## Features

| Feature | Detail |
|---|---|
| **DXF import** | LWPOLYLINE, POLYLINE, LINE, ARC, CIRCLE; auto-detects boundary via layer name or largest shape; handles mm/cm/m/inch/ft units |
| **Obstacle zones** | Interior shapes in the DXF become hatched no-build zones, enforced by the solver |
| **OR-Tools CP-SAT** | Rectangle packing with NoOverlap2D; optional rotation; partial placement (oversized buildings reported, not dropped silently) |
| **Constraints** | Boundary setback, obstacle clearance, inter-building spacing — all independently configurable |
| **Interactive canvas** | Pan/zoom/drag buildings after auto-arrange; resize and rotate handles; side panel with exact dimension inputs |
| **Save/load** | Download layout as JSON; re-upload to restore it |

---

## File layout

```
app.py           # Streamlit app (canvas component + UI)
engine.py        # Rasterization + CP-SAT packing
dxf_import.py    # DXF parser (ezdxf + shapely)
requirements.txt
README.md
```

---

## DXF tips

- **Layer names:** Name your boundary layer `BOUNDARY`, `SITE`, `PROPERTY`, or `PLOT` and it auto-selects. Otherwise the largest closed shape wins.
- **Obstacles:** Any closed shape fully inside the boundary is treated as an obstacle (existing building, tank, protected tree, etc.). Name the layer `EXISTING` or `OBSTACLE` if you want.
- **Units:** Set `$INSUNITS` in your CAD export. If not set, the tool assumes metres. Use the "Units override" selector in the sidebar to force a scale.
- **Geometry:** Closed LWPOLYLINE is ideal. Disconnected LINE segments that form a closed loop are also handled (shapely's `polygonize`).

---

## Optimizer settings

| Setting | What it controls |
|---|---|
| Grid cell size | Spatial resolution of the placement grid. 1 m works well for most sites. 0.5 m is finer but slower. |
| Boundary setback | Minimum clearance between any building and the site boundary or obstacle edge. |
| Building spacing | Minimum gap between any two buildings (fire lanes, access routes). |
| Time limit | Solver runs until this many seconds, then returns the best solution found (may not be globally optimal for large problems). |
| Keep existing | Treats current canvas buildings as fixed; packs new ones around them. |

---

## How it works

```
DXF bytes
    │
    ▼
dxf_import.import_dxf()
    ├── ezdxf: parse entities
    ├── shapely.polygonize: reconstruct closed faces from linework
    ├── Layer-name heuristics: identify boundary vs obstacles
    └── Unit scaling: convert to metres
    │
    ▼
engine.rasterize()
    ├── Shrink boundary by setback (shapely buffer)
    ├── Grow obstacles by setback
    └── Conservative rasterization: cell is buildable only if
        fully inside shrunk boundary AND fully outside grown obstacles
    │
    ▼
engine.decompose_blocked()
    └── Greedy row-merge: non-buildable cells → small set of rectangles
    │
    ▼
engine.pack()   [OR-Tools CP-SAT]
    ├── Fixed intervals: blocked-area rectangles
    ├── Fixed intervals: locked/existing buildings
    ├── Optional intervals: each building instance (presence var)
    ├── Building intervals inflated by spacing (symmetric) for gap enforcement
    ├── AddNoOverlap2D: no two intervals may overlap
    ├── Objective: maximize total placed floor area
    └── Returns PackResult: placements + unplaced list + status
    │
    ▼
app.py: convert Placement → canvas building objects → rerender
```
