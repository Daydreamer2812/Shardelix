# Shardelix architecture (V15.1.0)

This guide maps the geometry-routed classical computer vision modules, blind vs.
reference-assisted boundaries, and tri-backend C++20 / WebAssembly / Python
execution kernels illustrated in the publication figures:
- [Fig. 1 — System & 5-Phase Reconstruction Architecture](assets/shardelix-methodology-architecture.svg)
- [Fig. 2 — Algorithmic Formulations & Solver Micro-Panels (a)–(d)](assets/shardelix-method-overview-panels.svg)

## Entry points and data flow

```mermaid
flowchart TD
    A[Studio / Web Worker / Python file API / CLI] --> B[uploads.py: validate and inspect]
    B --> C[workflow.py: dispatch case]
    C --> D[case_io.py / Solver.solve]
    D --> E{Known geometry or arbitrary pose?}
    E -->|Known| G[solver.py]
    E -->|Continuous or missing| H[pose.py / rectification.py]
    G --> T[tiles]
    G --> S[strips]
    G --> I[irregular]
    H --> T
    H --> I
    C -->|Scanned strips| S
    C -->|Irregular scan| I
    C -->|Explicit matching image| R[reference]
    T --> J[Predicted poses and assembly]
    S --> J
    I --> J
    R --> J
    J --> X[Export and optional evaluation]
    Y[Held-out ground truth] -.-> X
```

| Location | Responsibility |
|---|---|
| `api.py` | Supported public `Solver`, `ReconstructionResult`, `reconstruct_files`. |
| `uploads.py` | Safe ZIP extraction, public metadata, mask handling, inspection and input budgets. |
| `workflow.py` | One file-level dispatcher: digital, physical scans/strips, explicitly assisted matching; generation and post-solve evaluation/export. |
| `reconstruction/case_io.py` | Solve/evaluate file cases; shared by CLI and workflow. |
| `reconstruction/solver.py` | Known-geometry routing; classic consensus, sparse shortlist and bounded irregular stages. |
| `reconstruction/pose.py` | Normalize arbitrary angles, dispatch to geometry-specific pose recovery, attach diagnostics. |
| `reconstruction/rectification.py` | Stabilized 4th-harmonic lattice-phase `SE(2)` raster rotation, 16-tap LSQ inverse mask recovery and EDT order-3 bicubic resampling; no matching or ground truth. |
| `reconstruction/quality.py` | Shared observed seam/coverage objective and canvas orientation; no dependency on the dispatcher. |
| `reconstruction/tiles/` | Full $3 \times 3$ Mahalanobis MGC & slope edge profiles, `cKDTree` retrieval, reciprocal links, wall-calibrated component packing, $2 \times 2$ loop consensus, dense fallback and verification. |
| `reconstruction/strips/` | Opponent-color fractional $\mathcal{L}_{0.5}$ pixel/ink continuity, signed MST $180^\circ$ orientation, Or-opt/BnB global ordering, unequal-width scanned strips and single/multiple missing-gap recovery. |
| `reconstruction/irregular/` | Exact lattice arcs, verified contour assembly, hierarchical flat-background macro-jigsaw (`macro_jigsaw.py`), pocket-FFT frontier completion (`frontier.py`), physical scan `SE(2)` angular-sync pose-graph (`scan.py`), parallel offset contours (`offset_contours.py`) and isophote continuation (`continuation.py`). |
| `reconstruction/reference/` | Optional original-image registration and independent comparison. |
| `native_core.py`, `cpp/core.cpp` | Shared optional C++20 kernels (`fl_contours`, `fl_arc_votes`, `fl_lattice_contact`, `fl_profiles`, `fl_loop_votes`, `fl_reciprocal_links`, `fl_rerank`) with Python fallback and WASM bridge (`web/core_bridge.js`). |

Shared data structures, resource policies, input inference, rendering,
generators and metrics remain at the reconstruction package root. Specialized
modules are internal implementation details, not additional user-facing solvers.

## Which route should I modify?

- **Regular tiles:** start with `tiles/sparse.py` and `tiles/consensus.py`.
- **Document strips:** start with `strips/ordering.py` or `strips/physical.py`.
- **Intact irregular & low-texture jigsaw pieces:** start with `irregular/lattice.py`,
  `irregular/verified.py`, `irregular/macro_jigsaw.py` and `irregular/frontier.py`.
- **Eroded/damaged physical pieces:** start with `irregular/scan.py` (including
  `_refine_scan_component` global `SE(2)` pose-graph sync); `continuation.py`,
  `offset_contours.py`, `eroded.py` and `spectral_gap.py` are recovery stages.
- **Original-image registration:** start with `reference/index.py`.
  Never enable this path implicitly.
- **Automatic input selection:** start with `workflow.py` and
  `reconstruction/input_detection.py`.

## Compatibility and migration

The supported top-level imports (`from shardelix import Solver, Fragment, Pose,
ResourceLimits, ReconstructionResult, reconstruct_files`), CLI commands, output
file names, Studio controls and diagnostic algorithm labels are unchanged.
The old `shardelix.workflow12` entry point forwards its commonly used public
functions to the new workflow/upload implementation. Existing CLI case helper
imports also remain available.

Low-level internal research imports have moved. Examples:

| Old module | New module |
|---|---|
| `pose9` | `pose` (dispatch), `rectification` (raster transforms) |
| `gridmetrics10`, `index10`, `links11` | `tiles.metrics`, `tiles.edge_index`, `tiles.links` |
| `sparse_grid`, `grid_consensus` | `tiles.sparse`, `tiles.consensus` |
| `anchor11`, `tolerant9` | `irregular.anchor`, `irregular.tolerant` |
| `document12`, `strip_gap11` | `strips.rectification`, `strips.single_gap` |
| `recovery12` | `irregular.frame_anchor`, `strips.multi_gap`, `tiles.verification` |
| `reference_index`, `reference_match` | `reference.index`, `reference.fft` |
| `scan`, `continuation`, `eroded` | `irregular.scan`, `irregular.continuation`, `irregular.eroded` |

Repository tests and benchmark runners use the new paths. Historical report
names and algorithm diagnostic values are retained for reproducibility.
See [V14 evidence](V14_RESULTS.md) for previous measured accuracy and scale limits;
do not interpret a refactor as a new DAFNE benchmark or SOTA result.

[Paired refactor parity evidence](../reports/v14/refactor_parity.json) compares eight deterministic fixtures against V14.0.0, including arbitrary rotations and missing pieces.
