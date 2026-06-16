# CrowdVision 3D — Multi-View Crowd Analysis & 3D Reconstruction

> **Real-time crowd monitoring, 3D scene reconstruction, and behavioral analytics using the PETS2009 multi-camera surveillance dataset.**

CrowdVision 3D is a comprehensive computer vision pipeline that fuses data from **7 synchronized camera views** to detect, track, and localise pedestrians in 3D space. It provides a live web dashboard with density heatmaps, bottleneck detection, flow analytics, and an immersive **Three.js-powered 3D viewer** — all served from a single Python process.

---

## Table of Contents

- [Features](#features)
- [Architecture Overview](#architecture-overview)
- [Project Structure](#project-structure)
- [Dataset — PETS2009](#dataset--pets2009)
- [Camera Calibration](#camera-calibration)
- [Core Pipeline](#core-pipeline)
  - [Detection & Tracking](#1-detection--tracking-yolov11--bytetrack)
  - [Multi-View 3D Localisation](#2-multi-view-3d-localisation)
  - [Scene Reconstruction (SIFT Photogrammetry)](#3-scene-reconstruction-sift-photogrammetry)
  - [Crowd Analytics Engine](#4-crowd-analytics-engine)
- [Web Interface](#web-interface)
  - [2D Dashboard](#2d-dashboard-httplocalhost5000)
  - [3D Live Viewer](#3d-live-viewer-httplocalhost50003d)
  - [REST & WebSocket API](#rest--websocket-api)
- [Utility Scripts](#utility-scripts)
- [Prerequisites](#prerequisites)
- [Installation](#installation)
- [Usage](#usage)
- [Configuration Reference](#configuration-reference)
- [Technical Deep-Dive](#technical-deep-dive)
- [Troubleshooting](#troubleshooting)
- [License](#license)

---

## Features

| Category | Capability |
|---|---|
| **Detection** | YOLOv11-Large person detection with configurable confidence threshold |
| **Tracking** | Custom ByteTrack-style multi-object tracker with IoU-based two-stage association |
| **3D Localisation** | Multi-view DLT triangulation (up to 3 secondary cameras) with ground-plane fallback |
| **Scene Reconstruction** | All-pairs SIFT feature matching across 21 view combinations for dense point clouds |
| **Density Mapping** | Gaussian-smoothed density maps with temporal averaging and cumulative heatmaps |
| **Bottleneck Detection** | Current (density + speed) and predicted (convergent flow) bottleneck identification |
| **Movement Classification** | Per-person classification: Standing / Slow / Moving based on velocity thresholds |
| **Flow Analytics** | Region-based optical flow, turnaround detection, and crowd dynamics insights |
| **3D Visualization** | Immersive Three.js scene with animated crowd spheres, motion trails, camera frustums, and procedural environment |
| **Live Dashboard** | Real-time WebSocket-driven dashboard with video feed, charts, heatmaps, and event logs |

---

## Architecture Overview

```
┌─────────────────────────────────────────────────────────────┐
│                     PETS2009 Dataset                        │
│   View_001 │ View_003 │ View_004 │ ... │ View_008          │
│   (frames)   (primary)  (frames)        (frames)           │
│             + calibration XMLs (Tsai format)                │
└──────┬──────────┬──────────┬───────────────┬────────────────┘
       │          │          │               │
       ▼          ▼          ▼               ▼
┌──────────────────────────────────────────────────────────────┐
│                   camera_loop() Thread                       │
│                                                              │
│  ┌──────────┐   ┌─────────────┐   ┌───────────────────┐     │
│  │ YOLO v11 │──▶│ ByteTracker │──▶│ Movement Classify │     │
│  │ Detection │   │ (2-stage    │   │ standing/slow/    │     │
│  │ cls=[0]   │   │  IoU match) │   │ moving            │     │
│  └──────────┘   └──────┬──────┘   └────────┬──────────┘     │
│                        │                    │                │
│                        ▼                    ▼                │
│  ┌─────────────────────────────────────────────────────┐     │
│  │           PETSReconstructor                         │     │
│  │  • Multi-view DLT (foot → 3D)                      │     │
│  │  • Per-person trails (deque, 40 pts)                │     │
│  │  • 3D speed computation                             │     │
│  │  • SIFT pair triangulation (cycled, all C(7,2)=21)  │     │
│  └──────────────────────┬──────────────────────────────┘     │
│                         │                                    │
│  ┌──────────────────────┴──────────────────────────────┐     │
│  │           CrowdAnalytics                            │     │
│  │  • Density maps (frame + cumulative)                │     │
│  │  • Grid-based region counts (6×8)                   │     │
│  │  • Bottleneck scoring (current + predicted)         │     │
│  │  • Flow dynamics, turnaround logging                │     │
│  │  • Temporal time-series (count, speed, density)     │     │
│  └─────────────────────────────────────────────────────┘     │
└──────────────────────────┬───────────────────────────────────┘
                           │
                           ▼
┌──────────────────────────────────────────────────────────────┐
│                    Flask + flask-sock                         │
│                                                              │
│  GET /          → 2D Dashboard (live video + analytics)      │
│  GET /3d        → 3D Three.js Viewer (animated crowd map)   │
│  WS  /ws        → Full frame + stats stream                 │
│  WS  /ws3d      → Lightweight crowd positions + trails      │
│  GET /api/*     → REST endpoints (scene3d, crowd, cameras)  │
│  GET /control/* → Runtime parameter toggles                 │
└──────────────────────────────────────────────────────────────┘
```

---

## Project Structure

```
cv/
├── run_3d.py              # Main application (2320 lines) — detection, tracking,
│                          #   3D reconstruction, analytics, Flask server, and
│                          #   embedded HTML/JS for both dashboard & 3D viewer
│
├── map.py                 # Offline point cloud generator — SIFT triangulation
│                          #   across all view pairs → Open3D cleaning → .ply export
│
├── data.py                # Utility to extract first frames from each view into
│                          #   a COLMAP-compatible directory structure
│
├── yolo11l.pt             # YOLOv11-Large pretrained weights (~49 MB)
│
├── pets_map.ply            # Pre-generated 3D point cloud (Open3D PLY format)
│
├── pets2009/              # PETS2009 dataset root
│   ├── View_001/          # Camera 1 frames (frame_0000.jpg … frame_0794.jpg)
│   ├── View_003/          # Camera 3 frames (PRIMARY view)
│   ├── View_004/          # Camera 4 frames
│   ├── View_005/          # Camera 5 frames
│   ├── View_006/          # Camera 6 frames
│   ├── View_007/          # Camera 7 frames
│   ├── View_008/          # Camera 8 frames
│   └── calibration/       # Tsai-format camera calibration XMLs
│       ├── View_001.xml
│       ├── View_003.xml
│       ├── View_004.xml
│       ├── View_005.xml
│       ├── View_006.xml
│       ├── View_007.xml
│       └── View_008.xml
│
└── project/
    └── images/            # Extracted reference frames per view (from data.py)
        ├── View_001.jpg
        ├── View_003.jpg
        └── ...
```

---

## Dataset — PETS2009

The project uses the **PETS2009** benchmark dataset, a standard multi-camera pedestrian tracking dataset captured at a university campus.

| Property | Value |
|---|---|
| **Camera views** | 7 (View_001, View_003–View_008) |
| **Resolution** | 768 × 576 pixels per view |
| **Frame format** | JPEG sequences (`frame_NNNN.jpg`) |
| **Total frames** | ~795 per view |
| **Calibration** | Tsai camera model (XML format) |
| **World coordinates** | Millimetres (converted to metres at runtime) |
| **Primary view** | View_003 (used for YOLO detection) |
| **Secondary views** | All others (used for multi-view triangulation) |

Each calibration XML encodes:
- **Geometry**: Sensor dimensions (`width`, `height`, `dpx`, `dpy`)
- **Intrinsic**: Focal length (mm), principal point (`cx`, `cy`), scale factor (`sx`), radial distortion (`kappa1`)
- **Extrinsic**: Translation (`tx`, `ty`, `tz` in mm) and Euler angles (`rx`, `ry`, `rz` in radians)

---

## Camera Calibration

The `PETSCamera` class (in `run_3d.py`) parses Tsai-format calibration XML files and constructs:

| Matrix | Description | Formula |
|---|---|---|
| **K** (3×3) | Intrinsic matrix | `fx = f_mm * sx / dpx`, `fy = f_mm / dpy` |
| **R** (3×3) | Rotation matrix | Euler Rz · Ry · Rx composition |
| **t** (3×1) | Translation vector | World-to-camera, scaled by 1e-3 (mm → m) |
| **P** (3×4) | Projection matrix | `P = K · [R | t]` |
| **dist** (5,) | Distortion coefficients | `[kappa1, 0, 0, 0, 0]` |

Key methods:
- `project(xyz_world)` — Projects a 3D world point to 2D image coordinates
- `back_project(u, v, depth)` — Lifts a 2D pixel to 3D along the camera ray at given depth

---

## Core Pipeline

### 1. Detection & Tracking (YOLOv11 + ByteTrack)

**Detection**: Each primary-view frame is passed through YOLOv11-Large (`yolo11l.pt`) filtering for class `0` (person) at confidence ≥ 0.35.

**Tracking** (`SimpleByteTracker`): A two-stage IoU-based tracker inspired by ByteTrack:

| Stage | Input | IoU Threshold | Purpose |
|---|---|---|---|
| **Stage 1** | Active tracks vs high-conf detections (≥ 0.50) | 0.35 | Match confident detections to active tracks |
| **Stage 2** | Unmatched + lost tracks vs remaining detections | 0.15 | Recover low-confidence and lost associations |

Per-track state includes:
- Bounding box, velocity (exponential moving average: `α=0.4`)
- Speed history (last 10 frames)
- Trajectory history (last 60 positions)
- Stationary start time (for turnaround detection)
- Lost frame counter (evicted after 30 frames)

### 2. Multi-View 3D Localisation

For each detected person, the foot point (bottom-centre of bounding box) is localised in 3D via:

1. **Multi-view DLT** — The foot pixel is re-projected into up to 3 secondary cameras using `back_project()`. Each primary-secondary pair yields a DLT (Direct Linear Transform) triangulation via SVD. Results are averaged for robustness.

2. **Ground-plane fallback** — If no secondary correspondence is available, a single-view ray-ground intersection is used (assuming Z=0 ground plane).

3. **3D Speed** — Computed as Euclidean distance between consecutive 3D positions divided by elapsed time.

4. **Stale eviction** — Persons not seen for >4 seconds are removed from the crowd state.

### 3. Scene Reconstruction (SIFT Photogrammetry)

The `PETSReconstructor` builds a coloured 3D point cloud of the environment:

1. **Feature extraction**: SIFT with 6000 features per view
2. **Matching**: Brute-force L2 with ratio test (threshold 0.85)
3. **Triangulation**: `cv2.triangulatePoints()` using calibrated projection matrices
4. **Filtering**: Positive depth, distance < 100m, height < 5m (near ground)
5. **Colour sampling**: RGB sampled from the first view of each pair
6. **Merging**: Global cloud capped at 30,000 points, subsampled to 8,000 if exceeded
7. **Cycling**: All C(7,2) = 21 view pairs are triangulated in round-robin fashion

The offline script `map.py` performs the same process with additional cleaning (RANSAC fundamental matrix, Open3D voxel downsampling, statistical outlier removal) and exports to `pets_map.ply`.

### 4. Crowd Analytics Engine

The `CrowdAnalytics` class computes rolling analytics over a configurable window (default 120 seconds):

| Metric | Description |
|---|---|
| **Density trend** | Rising / stable based on temporal mean comparison |
| **Flow label** | Flowing / slow / stagnant based on mean speed vs thresholds |
| **Count peak/low** | Max/min person count in the analytics window |
| **Bottleneck events** | Count and average duration of resolved bottlenecks |
| **Turnaround events** | Persons who stood still ≥1s then resumed moving |
| **Grid density** | 6×8 spatial grid with per-cell density counts |
| **Heatmaps** | Frame-smoothed (Gaussian, JET colormap) + cumulative (HOT colormap) |

**Bottleneck detection** operates in two modes:

| Mode | Algorithm |
|---|---|
| **Current** | Cell density > 60% of max AND mean speed < 2.0 px/frame |
| **Predicted** | ≥2 neighbouring cells have flow vectors converging toward the cell (dot product > 0.55) |

Bottleneck scores decay exponentially (factor 0.99) for temporal persistence visualisation.

---

## Web Interface

### 2D Dashboard (`http://localhost:5000`)

A real-time control panel served as an embedded HTML page with WebSocket updates:

- **Live video feed** — Annotated primary-view frame with bounding boxes, velocity arrows, depth overlays, grid lines, and bottleneck highlights
- **Global count** — Large numeric display with temporal sparkline chart (count + speed)
- **Movement pills** — Moving / Slow / Standing counts with color coding
- **Region density grid** — 6×8 heatmap grid with bottleneck cell highlighting
- **Heatmap panel** — Toggleable between frame-level (JET) and cumulative (HOT)
- **3D mini-map** — Top-down canvas showing person positions with speed-coloured dots and trails
- **Analytics panel** — Flow dynamics, bottleneck stats, turnaround metrics
- **Event log** — Timestamped crowd changes and bottleneck alerts
- **Controls** — Toggle bottleneck mode (current/predicted), heatmap view, link to 3D viewer

### 3D Live Viewer (`http://localhost:5000/3d`)

An immersive Three.js scene with:

- **Procedural environment** — Gradient sky dome, stars, asphalt ground texture, brick buildings, street lights with light pools, perimeter fences, atmospheric dust particles
- **Scene point cloud** — Photogrammetric reconstruction displayed as colored particles
- **Animated crowd** — Each person rendered as a glowing sphere with:
  - Speed-based coloring (blue → cyan → green → orange → red)
  - Inner bright core for holographic effect
  - Ground shadow disc
  - Dual pulsing rings (phase-offset animation)
  - Vertical holographic beam
  - Directional arrow indicator
  - Motion trail line (last 40 world positions, fading alpha)
- **Camera markers** — All 7 cameras shown with body, lens, mounting pole, glow ring, and view direction ray
- **Mini-map** — 2D top-down overlay canvas with person dots and trails
- **HUD** — Status bar with connection indicator, crowd count, reconstruction status, FPS
- **View presets** — Bird's eye, Street level, Isometric, Auto-rotate
- **Controls** — Mouse orbit/pan/zoom, touch gestures, keyboard shortcuts (R=reset, A=auto-rotate)

### REST & WebSocket API

| Endpoint | Type | Description |
|---|---|---|
| `GET /` | HTTP | 2D Dashboard page |
| `GET /3d` | HTTP | 3D Viewer page |
| `GET /api/scene3d` | REST | Scene point cloud + crowd scatter positions |
| `GET /api/crowd_live` | REST | Per-person live state (xyz, speed, cls, trail) |
| `GET /api/cameras` | REST | All camera calibration matrices (K, R, t, dist) |
| `GET /control/<cmd>/<val>` | REST | Toggle `bn_mode` (current/predicted) or `hm_view` (frame/cumulative) |
| `WS /ws` | WebSocket | Full dashboard stream: base64 frame + all stats (~5 Hz) |
| `WS /ws3d` | WebSocket | Lightweight 3D stream: crowd positions + trails (~20 Hz) |

---

## Utility Scripts

### `map.py` — Offline Point Cloud Generator

Performs SIFT-based multi-view triangulation across all 21 view pairs with RANSAC filtering, Open3D voxel downsampling (0.15m), and statistical outlier removal. Outputs `open3d_map.ply` and launches the Open3D visualizer.

**Dependencies**: `open3d`

```bash
python map.py
```

### `data.py` — COLMAP Data Preparation

Extracts the first frame (`frame_0000.jpg`) from each of the 7 views and copies them into `project/images/` with view-named filenames — useful as input for COLMAP or other SfM pipelines.

```bash
python data.py
```

---

## Prerequisites

| Requirement | Version |
|---|---|
| Python | 3.10+ |
| CUDA (optional) | 11.8+ (for GPU-accelerated YOLO inference) |
| OS | Windows / Linux / macOS |

---

## Installation

1. **Clone or download** this repository.

2. **Create a virtual environment** (recommended):
   ```bash
   python -m venv venv
   # Windows
   venv\Scripts\activate
   # Linux/macOS
   source venv/bin/activate
   ```

3. **Install Python dependencies**:
   ```bash
   pip install flask flask-sock opencv-python numpy ultralytics
   ```

   For the offline point cloud generator (`map.py`), also install:
   ```bash
   pip install open3d
   ```

4. **Ensure dataset is in place**: The `pets2009/` directory should contain all 7 view folders and the `calibration/` folder with XML files.

5. **Ensure YOLO weights are present**: `yolo11l.pt` should be in the project root. If missing, Ultralytics will auto-download it on first run.

---

## Usage

### Run the main application

```bash
python run_3d.py
```

This will:
1. Load the YOLOv11-Large model
2. Parse all 7 camera calibrations
3. Initialize secondary view readers
4. Start the camera processing loop in a background thread
5. Launch the Flask web server on `http://0.0.0.0:5000`

### Access the interfaces

| Interface | URL |
|---|---|
| **2D Dashboard** | http://localhost:5000 |
| **3D Viewer** | http://localhost:5000/3d |
| **Camera Calibrations** | http://localhost:5000/api/cameras |
| **Live Crowd Data** | http://localhost:5000/api/crowd_live |
| **Scene Point Cloud** | http://localhost:5000/api/scene3d |

### Generate offline point cloud

```bash
python map.py
# Outputs: open3d_map.ply
```

### Prepare COLMAP input

```bash
python data.py
# Outputs: project/images/View_XXX.jpg
```

---

## Configuration Reference

All configuration constants are defined at the top of `run_3d.py`:

### General

| Constant | Default | Description |
|---|---|---|
| `PETS_ROOT` | `"pets2009"` | Path to dataset root |
| `PRIMARY_VIEW` | `"View_003"` | View used for YOLO detection |
| `MODEL_NAME` | `"yolo11l.pt"` | YOLO model weights file |
| `CONF_THRESHOLD` | `0.35` | Minimum detection confidence |
| `TARGET_FPS` | `10` | Target processing frame rate |
| `JPEG_QUALITY` | `75` | Dashboard stream JPEG quality |

### Grid & Temporal

| Constant | Default | Description |
|---|---|---|
| `GRID_ROWS` | `6` | Spatial grid rows for density analysis |
| `GRID_COLS` | `8` | Spatial grid columns |
| `TEMPORAL_WINDOW` | `30` | Frames for density smoothing |
| `TRACK_HISTORY` | `60` | Max trajectory points per track |

### Movement Thresholds

| Constant | Default | Description |
|---|---|---|
| `SPEED_STANDING` | `0.6` | Below this = standing (px/frame) |
| `SPEED_SLOW` | `2.5` | Below this = slow, above = moving |

### Bottleneck Detection

| Constant | Default | Description |
|---|---|---|
| `REGION_FLOW_MIN_TRACKS` | `2` | Min tracks in cell for flow computation |
| `BOTTLENECK_DENSITY_PCT` | `0.60` | Density threshold (fraction of max) |
| `BOTTLENECK_SPEED_MAX` | `2.0` | Max speed for current bottleneck |
| `CONVERGENCE_THRESHOLD` | `0.55` | Dot-product threshold for predicted BN |
| `BN_SCORE_DECAY` | `0.99` | Exponential decay for bottleneck scores |
| `ANALYTICS_WINDOW_SEC` | `120` | Rolling analytics window (seconds) |

### 3D Reconstruction

| Constant | Default | Description |
|---|---|---|
| `SYNC_EVERY_N_FRAMES` | `5` | Secondary view advance interval |
| `POINT3D_HISTORY` | `800` | Max crowd scatter points retained |
| `TRAIL_LENGTH` | `40` | World positions per person trail |
| `WORLD_SCALE_MM` | `True` | PETS coords in mm → divide by 1000 |
| `RECON_PAIR_INTERVAL` | `5` | Frames between SIFT pair triangulations |
| `CROWD_STALE_SEC` | `4.0` | Seconds before evicting unseen persons |

---

## Technical Deep-Dive

### DLT Triangulation

Given corresponding 2D points `(u₁,v₁)` and `(u₂,v₂)` in two calibrated cameras with projection matrices P₁ and P₂, the DLT builds a 4×4 linear system:

```
A = [ u₁·P₁[2] - P₁[0] ]
    [ v₁·P₁[2] - P₁[1] ]
    [ u₂·P₂[2] - P₂[0] ]
    [ v₂·P₂[2] - P₂[1] ]
```

The 3D point is the right null vector of A (last row of Vᵀ from SVD), dehomogenised by dividing by the 4th coordinate. Results with height > 3m or distance > 200m are rejected.

### ByteTrack Two-Stage Association

```
Stage 1:  Active tracks  ×  High-conf detections (≥0.50)  →  IoU ≥ 0.35
Stage 2:  (Unmatched active + Lost tracks)  ×  (Remaining high + Low-conf)  →  IoU ≥ 0.15
New:      Unmatched high-conf detections  →  New track IDs
Evict:    Lost > 30 frames  →  Remove
```

### Velocity Estimation

Per-track velocity is an exponential moving average:
```
vx_new = 0.6 · vx_old + 0.4 · (cx_new - cx_old)
vy_new = 0.6 · vy_old + 0.4 · (cy_new - cy_old)
```

### Depth Overlay

Monocular depth estimated from apparent person height:
```
depth = (focal_length_px × assumed_height_m) / bbox_height_px
```
Where `assumed_height_m = 1.7m`.

---

## Troubleshooting

| Issue | Solution |
|---|---|
| `Cannot open source` | Ensure `pets2009/View_003/` contains `.jpg` frames |
| Model download fails | Manually download `yolo11l.pt` from Ultralytics and place in project root |
| Low FPS | Reduce `TARGET_FPS`, increase `CONF_THRESHOLD`, or use a smaller YOLO model |
| No 3D reconstruction | Wait for secondary views to sync (every 5 frames) and pairs to triangulate |
| WebSocket disconnects | Check browser console; the client auto-reconnects every 2 seconds |
| `open3d` import error | Install separately: `pip install open3d` (only needed for `map.py`) |
| Port 5000 in use | Modify `app.run(port=...)` at the bottom of `run_3d.py` |

---

## License

This project is for academic and research purposes. The PETS2009 dataset is publicly available for research use. YOLOv11 weights are provided under the [Ultralytics AGPL-3.0 license](https://github.com/ultralytics/ultralytics/blob/main/LICENSE).
