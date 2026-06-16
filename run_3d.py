"""
CrowdVision 3D — PETS2009 Edition  (Multi-View Enhanced)
===========================================================================
NEW in this version
───────────────────
• ALL 7 views (001/003-008) used simultaneously for scene reconstruction
• Per-person crowd trails + 3-D velocity computed from consecutive positions
• Live 3D viewer   http://localhost:5000/3d  connects via WebSocket /ws3d
  - Animated glowing spheres coloured by speed (blue→green→orange→red)
  - Per-person motion trail lines (last 40 world positions)
  - All camera frustums visualised
  - Pulsing ring animation for moving persons
• All-pairs SIFT triangulation cycles through every view combination to
  build the densest possible scene point cloud
• Multi-view DLT: person foot localised in up to 3 secondary views and
  averaged for robust 3-D position

Dataset layout (unchanged)
──────────────────────────
pets2009/
  View_001/  View_003/  View_004/  View_005/
  View_006/  View_007/  View_008/
  calibration/
    View_001.xml  View_003.xml  …  View_008.xml

Set PETS_ROOT below, then:
    python run_3d.py
    Dashboard  →  http://localhost:5000
    3D Viewer  →  http://localhost:5000/3d
"""

import base64, collections, itertools, json, math, threading, time, os, glob
import xml.etree.ElementTree as ET
import cv2, numpy as np
from flask import Flask, render_template_string, jsonify
from flask_sock import Sock
from ultralytics import YOLO

# ── Config ───────────────────────────────────────────────────────────────────
PETS_ROOT        = "pets2009"
PRIMARY_VIEW     = "View_003"
ALL_VIEW_NAMES   = ["View_001", "View_003", "View_004",
                    "View_005", "View_006", "View_007", "View_008"]
SECONDARY_VIEWS  = [v for v in ALL_VIEW_NAMES if v != PRIMARY_VIEW]

SOURCE           = None          # auto-resolved below

MODEL_NAME       = "yolo11l.pt"
CONF_THRESHOLD   = 0.35
GRID_ROWS        = 6
GRID_COLS        = 8
TEMPORAL_WINDOW  = 30
TRACK_HISTORY    = 60
TARGET_FPS       = 10
JPEG_QUALITY     = 75

SPEED_STANDING           = 0.6
SPEED_SLOW               = 2.5
REGION_FLOW_MIN_TRACKS   = 2
BOTTLENECK_DENSITY_PCT   = 0.60
BOTTLENECK_SPEED_MAX     = 2.0
CONVERGENCE_THRESHOLD    = 0.55
BN_SCORE_DECAY           = 0.99
BOTTLENECK_LOG_MAX       = 300
ANALYTICS_WINDOW_SEC     = 120

# 3-D config
SYNC_EVERY_N_FRAMES      = 5     # advance secondary views every N primary frames
POINT3D_HISTORY          = 800   # max total crowd 3-D pts kept (for scatter)
TRAIL_LENGTH             = 40    # world-coord positions stored per person for trail
WORLD_SCALE_MM           = True  # PETS coords in mm → divide by 1000 for metres
RECON_PAIR_INTERVAL      = 5    # triangulate a new view-pair every N primary frames
CROWD_STALE_SEC          = 4.0   # remove persons not seen for this many seconds

# ── Auto-resolve SOURCE ───────────────────────────────────────────────────────
def _resolve_source():
    img_dir = os.path.join(PETS_ROOT, PRIMARY_VIEW)
    if os.path.isdir(img_dir):
        imgs = sorted(glob.glob(os.path.join(img_dir, "*.jpg")) +
                      glob.glob(os.path.join(img_dir, "*.png")))
        if imgs:
            return img_dir
    for ext in [".avi", ".mp4", ".mov"]:
        p = os.path.join(PETS_ROOT, PRIMARY_VIEW + ext)
        if os.path.isfile(p):
            return p
    return img_dir

if SOURCE is None:
    SOURCE = _resolve_source()

# ── Flask ─────────────────────────────────────────────────────────────────────
app  = Flask(__name__)
sock = Sock(app)
_lock             = threading.Lock()
_latest_frame_b64 = ""
_latest_stats: dict = {}
_control = {"bn_mode": "current", "hm_view": "frame"}

print(f"[CrowdVision3D] Loading {MODEL_NAME} …")
model = YOLO(MODEL_NAME)
print("[CrowdVision3D] Model ready.")
print(f"[CrowdVision3D] Primary source: {SOURCE}")
print(f"[CrowdVision3D] Secondary views: {SECONDARY_VIEWS}")


# ══════════════════════════════════════════════════════════════════════════════
# ██  PETS2009 CALIBRATION PARSER  (Tsai format)
# ══════════════════════════════════════════════════════════════════════════════

class PETSCamera:
    """Parses PETS2009 Tsai-format XML → K, R, t, P, dist_coeffs."""
    def __init__(self, xml_path: str):
        self.name   = os.path.splitext(os.path.basename(xml_path))[0]
        self.K      = np.eye(3, dtype=np.float64)
        self.R      = np.eye(3, dtype=np.float64)
        self.t      = np.zeros((3, 1), dtype=np.float64)
        self.dist   = np.zeros(5, dtype=np.float64)
        self.P      = np.zeros((3, 4), dtype=np.float64)
        self.width  = 768
        self.height = 576
        if os.path.isfile(xml_path):
            self._parse(xml_path)
        else:
            print(f"[PETS Calib] WARNING: {xml_path} not found — identity camera.")
        self._build_P()

    def _parse(self, path):
        tree = ET.parse(path)
        root = tree.getroot()
        cam  = root if root.tag == "Camera" else (root.find("Camera") or root)

        geom = cam.find("Geometry")
        if geom is not None:
            self.width  = int(geom.get("width",  self.width))
            self.height = int(geom.get("height", self.height))
            dpx = float(geom.get("dpx", geom.get("dx", "0.0065")))
            dpy = float(geom.get("dpy", geom.get("dy", "0.0065")))
        else:
            dpx = dpy = 0.0065

        intr = cam.find("Intrinsic")
        if intr is not None:
            f_mm = float(intr.get("focal_length", intr.get("focal", "0")))
            cx   = float(intr.get("cx", str(self.width  / 2.0)))
            cy   = float(intr.get("cy", str(self.height / 2.0)))
            sx   = float(intr.get("sx", "1.0"))
            k1   = float(intr.get("kappa1", "0.0"))
            fx   = f_mm * sx / dpx
            fy   = f_mm / dpy
            self.K    = np.array([[fx, 0, cx], [0, fy, cy], [0, 0, 1]], dtype=np.float64)
            self.dist = np.array([k1, 0., 0., 0., 0.], dtype=np.float64)
        else:
            f_px   = max(self.width, self.height) * 1.2
            self.K = np.array([[f_px, 0, self.width/2.],
                                [0, f_px, self.height/2.],
                                [0, 0, 1.]], dtype=np.float64)

        extr = cam.find("Extrinsic")
        if extr is not None:
            Tx = float(extr.get("tx", extr.get("Tx", "0")))
            Ty = float(extr.get("ty", extr.get("Ty", "0")))
            Tz = float(extr.get("tz", extr.get("Tz", "0")))
            Rx = float(extr.get("rx", extr.get("Rx", "0")))
            Ry = float(extr.get("ry", extr.get("Ry", "0")))
            Rz = float(extr.get("rz", extr.get("Rz", "0")))
            self.R = self._euler_to_R(Rx, Ry, Rz)
            s      = 1e-3 if WORLD_SCALE_MM else 1.0
            self.t = np.array([[Tx*s], [Ty*s], [Tz*s]], dtype=np.float64)

    @staticmethod
    def _euler_to_R(rx, ry, rz):
        cx, sx_ = math.cos(rx), math.sin(rx)
        cy, sy  = math.cos(ry), math.sin(ry)
        cz, sz  = math.cos(rz), math.sin(rz)
        Rx_ = np.array([[1,   0,    0  ], [0,  cx, -sx_], [0, sx_,  cx]], dtype=np.float64)
        Ry_ = np.array([[ cy, 0,  sy], [  0, 1,   0], [-sy, 0,  cy]], dtype=np.float64)
        Rz_ = np.array([[cz, -sz, 0], [sz,  cz, 0], [ 0,   0, 1]], dtype=np.float64)
        return Rz_ @ Ry_ @ Rx_

    def _build_P(self):
        self.P = self.K @ np.hstack([self.R, self.t])

    def project(self, xyz_world: np.ndarray):
        p = self.P @ np.append(xyz_world, 1.0)
        if abs(p[2]) < 1e-9: return None
        return (p[0]/p[2], p[1]/p[2])

    def back_project(self, u, v, depth_m):
        K_inv   = np.linalg.inv(self.K)
        ray_c   = K_inv @ np.array([u, v, 1.0])
        ray_c   = ray_c / np.linalg.norm(ray_c) * depth_m
        world   = self.R.T @ (ray_c.reshape(3,1) - self.t)
        return world.flatten()


def load_pets_cameras(pets_root: str, view_names: list) -> dict:
    cameras   = {}
    calib_dir = os.path.join(pets_root, "calibration")
    for vn in view_names:
        xml_path    = os.path.join(calib_dir, vn + ".xml")
        cameras[vn] = PETSCamera(xml_path)
        K = cameras[vn].K
        print(f"[PETS Calib] {vn}: fx={K[0,0]:.1f} fy={K[1,1]:.1f} cx={K[0,2]:.1f} cy={K[1,2]:.1f}")
    return cameras


# ══════════════════════════════════════════════════════════════════════════════
# ██  SECONDARY VIEW READER
# ══════════════════════════════════════════════════════════════════════════════

class ViewReader:
    def __init__(self, view_name: str, pets_root: str):
        self.name   = view_name
        self._imgs  = []
        self._cap   = None
        self._idx   = 0
        img_dir     = os.path.join(pets_root, view_name)
        if os.path.isdir(img_dir):
            self._imgs = sorted(
                glob.glob(os.path.join(img_dir, "*.jpg")) +
                glob.glob(os.path.join(img_dir, "*.png")))
            if self._imgs:
                print(f"[ViewReader] {view_name}: {len(self._imgs)} frames"); return
        for ext in [".avi", ".mp4"]:
            p = os.path.join(pets_root, view_name + ext)
            if os.path.isfile(p):
                self._cap = cv2.VideoCapture(p)
                print(f"[ViewReader] {view_name}: opened {p}"); return
        print(f"[ViewReader] WARNING: no frames for {view_name}")

    def read(self):
        if self._imgs:
            img = cv2.imread(self._imgs[self._idx % len(self._imgs)])
            self._idx += 1
            return img
        if self._cap:
            ret, f = self._cap.read()
            if not ret:
                self._cap.set(cv2.CAP_PROP_POS_FRAMES, 0)
                ret, f = self._cap.read()
            return f if ret else None
        return None

    @property
    def available(self):
        return bool(self._imgs) or (self._cap is not None)


# ══════════════════════════════════════════════════════════════════════════════
# ██  3D RECONSTRUCTION MODULE  — all views, animated crowd trails
# ══════════════════════════════════════════════════════════════════════════════

class PETSReconstructor:
    """
    Enhanced multi-view 3-D reconstruction.
    • triangulate_scene_all_pairs()  – cycles through all C(N,2) view pairs
    • process_frame()                – DLT with up to 3 secondary views
    • crowd_current                  – per-ID live position + speed
    • crowd_trails                   – per-ID deque of last TRAIL_LENGTH world pts
    """

    def __init__(self, cameras: dict):
        self.cameras        = cameras
        self.sift           = cv2.SIFT_create(nfeatures=6000)
        self.matcher        = cv2.BFMatcher(cv2.NORM_L2, crossCheck=False)
        self.scene_pts3d    = np.zeros((0, 3), dtype=np.float32)
        self.scene_colors   = np.zeros((0, 3), dtype=np.float32)
        self.crowd_pts3d    = collections.deque(maxlen=POINT3D_HISTORY)  # legacy scatter
        # NEW: per-person live state
        self.crowd_current: dict = {}   # id -> {xyz, speed, cls, ts}
        self.crowd_trails: dict  = collections.defaultdict(
            lambda: collections.deque(maxlen=TRAIL_LENGTH))
        self._lock          = threading.Lock()
        self._view_frames: dict = {}    # latest frame per view name
        self._recon_done    = False
        # Pair iterator for cycled triangulation
        all_pairs           = list(itertools.combinations(list(cameras.keys()), 2))
        self._pair_cycle    = itertools.cycle(all_pairs)
        print(f"[PETS3D] {len(cameras)} cameras · {len(all_pairs)} view pairs")

    # ── Accept latest secondary frame ─────────────────────────────────────────
    def update_view(self, view_name: str, frame: np.ndarray):
        with self._lock:
            self._view_frames[view_name] = frame.copy()

    # ── Triangulate one view pair (SIFT) ──────────────────────────────────────
    def triangulate_pair(self, view_a: str, view_b: str):
        """Triangulate SIFT matches between two calibrated views → merge into scene cloud."""
        with self._lock:
            fa = self._view_frames.get(view_a)
            fb = self._view_frames.get(view_b)
        if fa is None or fb is None:
            return

        cam_a = self.cameras.get(view_a)
        cam_b = self.cameras.get(view_b)
        if cam_a is None or cam_b is None:
            return

        ga = cv2.cvtColor(fa, cv2.COLOR_BGR2GRAY)
        gb = cv2.cvtColor(fb, cv2.COLOR_BGR2GRAY)
        kp_a, des_a = self.sift.detectAndCompute(ga, None)
        kp_b, des_b = self.sift.detectAndCompute(gb, None)
        if des_a is None or des_b is None or len(des_a) < 8 or len(des_b) < 8:
            return

        matches = self.matcher.knnMatch(des_a, des_b, k=2)
        good    = [m for m, n in matches if m.distance < 0.85 * n.distance]
        if len(good) < 8:
            return

        pts_a = np.float32([kp_a[m.queryIdx].pt for m in good]).T
        pts_b = np.float32([kp_b[m.trainIdx].pt for m in good]).T

        pts_a_u = cv2.undistortPoints(pts_a.T.reshape(-1,1,2),
                                       cam_a.K, cam_a.dist, P=cam_a.K).reshape(-1,2).T
        pts_b_u = cv2.undistortPoints(pts_b.T.reshape(-1,1,2),
                                       cam_b.K, cam_b.dist, P=cam_b.K).reshape(-1,2).T

        pts4d   = cv2.triangulatePoints(cam_a.P, cam_b.P, pts_a_u, pts_b_u)
        pts3d   = (pts4d[:3] / (pts4d[3:4] + 1e-9)).T

        # Filter: positive depth, <100 m, near ground plane
        pts_cam = (cam_a.R @ pts3d.T + cam_a.t).T
        valid   = pts_cam[:, 2] > 0.1
        dist_v  = np.linalg.norm(pts3d, axis=1)
        valid  &= (dist_v < 100.0) & (dist_v > 0.05)
        valid  &= np.abs(pts3d[:, 2]) < 5.0
        pts3d   = pts3d[valid].astype(np.float32)
        if len(pts3d) == 0:
            return

        # Sample colours from view_a
        h, w = fa.shape[:2]
        idx_valid = np.where(valid)[0]
        colors = []
        for i in idx_valid[:len(pts3d)]:
            u, v = pts_a.T[i]
            pu   = int(np.clip(u, 0, w-1))
            pv   = int(np.clip(v, 0, h-1))
            b, g, r = fa[pv, pu]
            colors.append([r/255., g/255., b/255.])
        colors = np.array(colors[:len(pts3d)], dtype=np.float32)
        if len(colors) < len(pts3d):
            pts3d = pts3d[:len(colors)]

        # Subsample to 2000 per pair
        if len(pts3d) > 2000:
            idx = np.random.choice(len(pts3d), 2000, replace=False)
            pts3d  = pts3d[idx]
            colors = colors[idx]

        # Merge into global scene cloud (cap at 8000 pts total)
        with self._lock:
            if len(self.scene_pts3d) == 0:
                self.scene_pts3d  = pts3d
                self.scene_colors = colors
            else:
                combined_pts = np.vstack([self.scene_pts3d, pts3d])
                combined_col = np.vstack([self.scene_colors, colors])
                if len(combined_pts) > 30000:
                    idx = np.random.choice(len(combined_pts), 8000, replace=False)
                    combined_pts = combined_pts[idx]
                    combined_col = combined_col[idx]
                self.scene_pts3d  = combined_pts
                self.scene_colors = combined_col
            self._recon_done = True

        print(f"[PETS3D] Pair {view_a}↔{view_b}: +{len(pts3d)} pts "
              f"→ total {len(self.scene_pts3d)}")

    def triangulate_next_pair(self):
        """Advance to the next view-pair in the cycle and triangulate it."""
        view_a, view_b = next(self._pair_cycle)
        t = threading.Thread(target=self.triangulate_pair, args=(view_a, view_b), daemon=True)
        t.start()

    # ── Ground-plane ray intersection ─────────────────────────────────────────
    def localise_person_ground(self, u, v, cam: 'PETSCamera'):
        K_inv      = np.linalg.inv(cam.K)
        pt_cam     = K_inv @ np.array([u, v, 1.0])
        R_inv      = cam.R.T
        world_dir  = R_inv @ pt_cam
        C          = -R_inv @ cam.t.flatten()
        if abs(world_dir[2]) < 1e-6:
            return None
        s = -C[2] / world_dir[2]
        if s < 0:
            return None
        return (C + s * world_dir).astype(np.float32)

    # ── DLT triangulation (2 views) ───────────────────────────────────────────
    def localise_person_dlt(self, u1, v1, cam1, u2, v2, cam2):
        A = np.array([
            u1 * cam1.P[2] - cam1.P[0],
            v1 * cam1.P[2] - cam1.P[1],
            u2 * cam2.P[2] - cam2.P[0],
            v2 * cam2.P[2] - cam2.P[1],
        ], dtype=np.float64)
        _, _, Vt = np.linalg.svd(A)
        X = Vt[-1]
        if abs(X[3]) < 1e-9:
            return None
        world = (X[:3] / X[3]).astype(np.float32)
        if abs(world[2]) > 3.0 or np.linalg.norm(world) > 200.0:
            return None
        return world

    def _find_corresponding_foot(self, u1, v1, cam1, cam2, frame2):
        if frame2 is None:
            return None
        world_approx = cam1.back_project(u1, v1, 3.0)
        proj         = cam2.project(world_approx)
        if proj is None:
            return None
        h2, w2 = frame2.shape[:2]
        return (np.clip(proj[0], 0, w2-1), np.clip(proj[1], 0, h2-1))

    # ── Multi-view DLT: average over up to 3 secondary cams ──────────────────
    def localise_person_multiview(self, foot_u, foot_v, primary_cam,
                                   secondary_frames: dict) -> np.ndarray | None:
        candidates = []
        # Try up to 3 secondary cameras
        checked = 0
        for vn in SECONDARY_VIEWS:
            if checked >= 3:
                break
            sf = secondary_frames.get(vn)
            if sf is None:
                continue
            sec_cam = self.cameras.get(vn)
            if sec_cam is None:
                continue
            sec_pt = self._find_corresponding_foot(foot_u, foot_v, primary_cam, sec_cam, sf)
            if sec_pt is None:
                continue
            wp = self.localise_person_dlt(foot_u, foot_v, primary_cam,
                                           sec_pt[0], sec_pt[1], sec_cam)
            if wp is not None:
                candidates.append(wp)
            checked += 1

        if candidates:
            return np.mean(candidates, axis=0).astype(np.float32)

        # Fallback: single-view ground-plane projection
        return self.localise_person_ground(foot_u, foot_v, primary_cam)

    # ── Process frame: detect → 3D + update trails ────────────────────────────
    def process_frame(self, primary_frame: np.ndarray,
                       active_tracks: list, secondary_frames: dict,
                       fps: float = TARGET_FPS) -> list:
        primary_cam = self.cameras.get(PRIMARY_VIEW)
        results     = []
        now         = time.time()

        for t in active_tracks:
            x1, y1, x2, y2 = t['box']
            foot_u = (x1 + x2) / 2.0
            foot_v = float(y2)

            world_pt = self.localise_person_multiview(
                foot_u, foot_v, primary_cam, secondary_frames) \
                if primary_cam else None

            if world_pt is None:
                continue

            pid   = t['id']
            xyz   = world_pt.tolist()
            mv_cls = _classify_movement_from_velocity(t['velocity'])

            # Compute 3-D speed (m/s)
            prev = self.crowd_current.get(pid)
            if prev is not None:
                dt    = max(now - prev['ts'], 1e-3)
                delta = np.linalg.norm(world_pt - np.array(prev['xyz'], dtype=np.float32))
                speed3d = float(delta / dt)
            else:
                speed3d = 0.0

            # Update live state
            with self._lock:
                self.crowd_current[pid] = {'xyz': xyz, 'speed': round(speed3d, 3),
                                            'cls': mv_cls, 'ts': now}
                self.crowd_trails[pid].append(xyz)
                self.crowd_pts3d.append({'id': pid, 'xyz': xyz, 't': now})

            results.append({'id': pid, 'xyz': xyz, 'speed': round(speed3d, 3),
                             'cls': mv_cls})

        # Evict stale persons
        with self._lock:
            stale = [pid for pid, v in self.crowd_current.items()
                     if now - v['ts'] > CROWD_STALE_SEC]
            for pid in stale:
                del self.crowd_current[pid]
                if pid in self.crowd_trails:
                    del self.crowd_trails[pid]

        return results

    # ── JSON exports ──────────────────────────────────────────────────────────
    def get_scene_json(self):
        with self._lock:
            sp = self.scene_pts3d.copy()
            sc = self.scene_colors.copy()
            cp = list(self.crowd_pts3d)
        return {
            "scene_pts":   sp.tolist() if len(sp) else [],
            "scene_cols":  sc.tolist() if len(sc) else [],
            "crowd_pts":   [p["xyz"] for p in cp],
            "crowd_ids":   [p["id"]  for p in cp],
            "count":       len(cp),
            "recon_ready": self._recon_done,
        }

    def get_crowd_live(self) -> dict:
        """Return current persons with xyz, speed, cls, and trail for the 3-D viewer."""
        with self._lock:
            persons = []
            for pid, state in self.crowd_current.items():
                trail = list(self.crowd_trails.get(pid, []))
                persons.append({
                    "id":    pid,
                    "xyz":   state['xyz'],
                    "speed": state['speed'],
                    "cls":   state['cls'],
                    "trail": trail,
                })
        return {
            "persons": persons,
            "count":   len(persons),
            "recon_ready": self._recon_done,
            "scene_pts_count": len(self.scene_pts3d),
        }

    # ── Depth overlay ─────────────────────────────────────────────────────────
    def render_depth_overlay(self, frame: np.ndarray, tracks: list,
                              primary_cam: 'PETSCamera') -> np.ndarray:
        if not tracks:
            return frame
        out   = frame.copy()
        f_px  = primary_cam.K[0, 0] if primary_cam else 800.0
        depths = [(f_px * 1.7) / max(t['box'][3]-t['box'][1], 1) for t in tracks]
        if not depths:
            return out
        d_min, d_max = min(depths), max(depths)
        d_rng = max(d_max - d_min, 0.1)
        for t, d in zip(tracks, depths):
            x1, y1, x2, y2 = t['box']
            norm  = np.clip((d - d_min) / d_rng, 0, 1)
            color = (int(norm*255+(1-norm)*40), int((1-norm)*80), int((1-norm)*30))
            ov = out.copy()
            cv2.rectangle(ov, (x1,y1), (x2,y2), color, -1)
            out = cv2.addWeighted(ov, 0.22, out, 0.78, 0)
            cv2.rectangle(out, (x1,y1), (x2,y2), color, 2)
            cv2.putText(out, f"{d:.1f}m", (x1, y1-16),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.35, color, 1, cv2.LINE_AA)
        return out


# ── Initialise cameras, reconstructor, secondary readers ─────────────────────
cameras           = load_pets_cameras(PETS_ROOT, ALL_VIEW_NAMES)
recon             = PETSReconstructor(cameras)
secondary_readers = {vn: ViewReader(vn, PETS_ROOT) for vn in SECONDARY_VIEWS}


# ══════════════════════════════════════════════════════════════════════════════
# ██  CROWD ANALYTICS — unchanged
# ══════════════════════════════════════════════════════════════════════════════

_frame_density_buf: collections.deque = collections.deque(maxlen=TEMPORAL_WINDOW)
_cumulative_heatmap: np.ndarray | None = None


def build_density_map(detections, height, width):
    density = np.zeros((height, width), dtype=np.float32)
    if not detections:
        return density
    for det in detections:
        if len(det) >= 4:
            x1,y1,x2,y2 = int(det[0]),int(det[1]),int(det[2]),int(det[3])
            cx,cy = (x1+x2)//2,(y1+y2)//2
        else:
            cx,cy = int(det[0]),int(det[1])
        density[np.clip(cy,0,height-1), np.clip(cx,0,width-1)] += 1.0
    sigma = max(min(height,width)*0.08, 15.0)
    ksize = max(int(6*sigma)|1, 31)
    return cv2.GaussianBlur(density, (ksize, ksize), sigma)


def update_heatmaps(density):
    global _cumulative_heatmap
    _frame_density_buf.append(density)
    smoothed = np.mean(_frame_density_buf, axis=0)
    alpha = 0.05
    if _cumulative_heatmap is None or _cumulative_heatmap.shape != density.shape:
        _cumulative_heatmap = density.copy()
    else:
        _cumulative_heatmap = (1.0-alpha)*_cumulative_heatmap + alpha*density
    return smoothed, _cumulative_heatmap.copy()


def grid_counts(density):
    h, w = density.shape
    rh, rw = h//GRID_ROWS, w//GRID_COLS
    return [float(np.sum(density[r*rh:(r+1)*rh, c*rw:(c+1)*rw]))
            for r in range(GRID_ROWS) for c in range(GRID_COLS)]


class SimpleByteTracker:
    def __init__(self, max_lost=30, iou_hi=0.35, iou_lo=0.15, high_conf=0.50):
        self.max_lost=max_lost; self.iou_hi=iou_hi
        self.iou_lo=iou_lo;    self.high_conf=high_conf
        self._next_id=1;       self._tracks: dict={}

    @staticmethod
    def _iou(a, b):
        ix1,iy1 = max(a[0],b[0]),max(a[1],b[1])
        ix2,iy2 = min(a[2],b[2]),min(a[3],b[3])
        inter   = max(0,ix2-ix1)*max(0,iy2-iy1)
        if inter == 0: return 0.0
        ua = (a[2]-a[0])*(a[3]-a[1])+(b[2]-b[0])*(b[3]-b[1])-inter
        return inter/ua if ua > 0 else 0.0

    def _match(self, track_ids, dets, thresh):
        if not track_ids or not dets:
            return {}, set(track_ids), list(range(len(dets)))
        mat = np.zeros((len(track_ids), len(dets)))
        for i, tid in enumerate(track_ids):
            for j, (box,_) in enumerate(dets):
                mat[i,j] = self._iou(self._tracks[tid]['box'], box)
        matched, ut, ud = {}, set(), set()
        while True:
            if mat.size == 0: break
            idx = np.unravel_index(np.argmax(mat), mat.shape)
            if mat[idx] < thresh: break
            ti, di = idx
            if ti in ut or di in ud: mat[ti,di]=0; continue
            matched[track_ids[ti]] = di; ut.add(ti); ud.add(di)
            mat[ti,:]=0; mat[:,di]=0
        unm_t = set(track_ids) - set(matched.keys())
        unm_d = [i for i in range(len(dets)) if i not in ud]
        return matched, unm_t, unm_d

    def update(self, boxes_confs):
        hi = [(b[:4],b[4]) for b in boxes_confs if b[4]>=self.high_conf]
        lo = [(b[:4],b[4]) for b in boxes_confs if b[4]< self.high_conf]
        active = [tid for tid,t in self._tracks.items() if t['lost']==0]
        lost   = [tid for tid,t in self._tracks.items() if t['lost']>0]
        m1,_,unm_d1   = self._match(active, hi, self.iou_hi)
        stage2 = [tid for tid in active if tid not in m1]+lost
        hi_unm = [hi[i] for i in unm_d1]
        m2,unm_t2,_   = self._match(stage2, hi_unm+lo, self.iou_lo)
        for tid, di in m1.items():  self._apply_match(tid, hi[di][0])
        for tid, di in m2.items():
            combined = hi_unm+lo
            if di < len(combined): self._apply_match(tid, combined[di][0])
        for tid in unm_t2: self._tracks[tid]['lost'] += 1
        used_hi = set(m1.values())
        for i, (box,_) in enumerate(hi):
            if i not in used_hi:
                cx=(box[0]+box[2])//2; cy=(box[1]+box[3])//2
                tid = self._next_id; self._next_id += 1
                self._tracks[tid] = {
                    'id':tid,'box':box,'lost':0,'velocity':(0.,0.),
                    'speed_history':collections.deque(maxlen=10),
                    'history':collections.deque([(cx,cy)],maxlen=TRACK_HISTORY),
                    'first_seen':time.time(),'stationary_start':None,
                    'was_standing':False,
                }
        self._tracks = {k:v for k,v in self._tracks.items() if v['lost']<=self.max_lost}
        return [t for t in self._tracks.values() if t['lost']==0]

    def _apply_match(self, tid, box):
        t  = self._tracks[tid]
        ox = (t['box'][0]+t['box'][2])//2; oy = (t['box'][1]+t['box'][3])//2
        nx = (box[0]+box[2])//2;           ny = (box[1]+box[3])//2
        rvx,rvy = nx-ox, ny-oy
        t['velocity'] = (0.6*t['velocity'][0]+0.4*rvx, 0.6*t['velocity'][1]+0.4*rvy)
        spd = math.hypot(t['velocity'][0], t['velocity'][1])
        t['speed_history'].append(spd)
        t['box']=box; t['lost']=0; t['history'].append((nx,ny))
        if spd < SPEED_STANDING:
            if t['stationary_start'] is None: t['stationary_start'] = time.time()
            t['was_standing'] = True
        else:
            if t['was_standing'] and t['stationary_start'] is not None:
                t['_resume_stationary_start'] = t['stationary_start']
                t['_resume_time'] = time.time()
            t['stationary_start'] = None


tracker = SimpleByteTracker()


def _classify_movement_from_velocity(velocity) -> str:
    spd = math.hypot(*velocity)
    if spd < SPEED_STANDING: return 'standing'
    if spd < SPEED_SLOW:     return 'slow'
    return 'moving'


def classify_movement(track) -> str:
    return _classify_movement_from_velocity(track['velocity'])


_bn_score = np.zeros((GRID_ROWS, GRID_COLS), dtype=np.float32)


def compute_flow_per_region(tracks, height, width):
    rh, rw = height//GRID_ROWS, width//GRID_COLS
    cells = [[[] for _ in range(GRID_COLS)] for _ in range(GRID_ROWS)]
    for t in tracks:
        vx, vy = t['velocity']
        cx, cy = t['history'][-1]
        r = min(int(cy//rh), GRID_ROWS-1)
        c = min(int(cx//rw), GRID_COLS-1)
        cells[r][c].append((t['id'],vx,vy))
    flow_grid = np.zeros((GRID_ROWS,GRID_COLS,4))
    for r in range(GRID_ROWS):
        for c in range(GRID_COLS):
            vs = cells[r][c]
            if vs:
                flow_grid[r,c,0] = np.mean([v[1] for v in vs])
                flow_grid[r,c,1] = np.mean([v[2] for v in vs])
                flow_grid[r,c,2] = len(vs)
                flow_grid[r,c,3] = np.mean([math.hypot(v[1],v[2]) for v in vs])
    return cells, flow_grid


def detect_current_bottlenecks(flow_grid, density, height, width):
    rh, rw = height//GRID_ROWS, width//GRID_COLS
    max_dens = max(float(np.max(density)), 1e-6)
    bns = []
    for r in range(GRID_ROWS):
        for c in range(GRID_COLS):
            _,_,cnt,mean_spd = flow_grid[r,c]
            if cnt < 1: continue
            cell_dens = float(np.sum(density[r*rh:(r+1)*rh, c*rw:(c+1)*rw]))
            if cell_dens/max_dens > BOTTLENECK_DENSITY_PCT and mean_spd < BOTTLENECK_SPEED_MAX:
                bns.append((r,c))
    return bns


def detect_predicted_bottlenecks(flow_grid):
    bns = []
    for r in range(GRID_ROWS):
        for c in range(GRID_COLS):
            inflow = 0
            for dr, dc in [(-1,0),(1,0),(0,-1),(0,1)]:
                nr, nc = r+dr, c+dc
                if not(0<=nr<GRID_ROWS and 0<=nc<GRID_COLS): continue
                nvx,nvy,ncnt,_ = flow_grid[nr,nc]
                if ncnt < 1: continue
                dx, dy = c-nc, r-nr
                dot = (nvx*dx+nvy*dy)/(math.hypot(nvx,nvy)*math.hypot(dx,dy)+1e-6)
                if dot > CONVERGENCE_THRESHOLD: inflow += 1
            if inflow >= 2: bns.append((r,c))
    return bns


def update_bn_score(bottlenecks):
    global _bn_score
    _bn_score *= BN_SCORE_DECAY
    for r, c in bottlenecks: _bn_score[r,c] += 1.0


class CrowdAnalytics:
    def __init__(self):
        self.bn_log         = collections.deque(maxlen=BOTTLENECK_LOG_MAX)
        self.turnaround_log = collections.deque(maxlen=200)
        self.count_ts       = collections.deque(maxlen=1200)
        self.speed_ts       = collections.deque(maxlen=1200)
        self.density_ts     = collections.deque(maxlen=1200)
        self._active_bns    = {}
        self._lock          = threading.Lock()

    def update(self, bns, tracks, density, flow_grid):
        now = time.time()
        with self._lock:
            bn_set = set(map(tuple,bns))
            for cell in list(self._active_bns.keys()):
                if cell not in bn_set:
                    dur = now - self._active_bns.pop(cell)
                    self.bn_log.append({'cell':cell,'end':now,'duration':round(dur,1)})
            for cell in bn_set:
                if cell not in self._active_bns: self._active_bns[cell] = now
            for t in tracks:
                rs = t.pop('_resume_stationary_start', None)
                rt = t.pop('_resume_time', None)
                if rs is not None and rt is not None:
                    dur = rt - rs
                    if dur >= 1.0:
                        self.turnaround_log.append({'id':t['id'],'duration':round(dur,1),'time':rt})
                    t['was_standing'] = False
            speeds   = [math.hypot(*t['velocity']) for t in tracks]
            mean_spd = float(np.mean(speeds)) if speeds else 0.0
            self.count_ts.append((now, len(tracks)))
            self.speed_ts.append((now, mean_spd))
            self.density_ts.append((now, float(np.mean(density))))

    def get_insights(self):
        now    = time.time(); cutoff = now-ANALYTICS_WINDOW_SEC
        with self._lock:
            rd    = [v for t,v in self.density_ts if t>cutoff]
            trend = ("rising" if len(rd)>=10 and
                     np.mean(rd[len(rd)//2:]) > np.mean(rd[:len(rd)//2]) else "stable")
            rs    = [v for t,v in self.speed_ts if t>cutoff]
            mean_spd = round(float(np.mean(rs)),2) if rs else 0.0
            rc    = [v for t,v in self.count_ts if t>cutoff]
            peak  = max(rc) if rc else 0; low = min(rc) if rc else 0
            rb    = [e for e in self.bn_log if e['end']>cutoff]
            avg_bn = round(float(np.mean([e['duration'] for e in rb])),1) if rb else 0.0
            rtr   = [e for e in self.turnaround_log if e['time']>cutoff]
            avg_ta = round(float(np.mean([e['duration'] for e in rtr])),1) if rtr else 0.0
            fl    = ("flowing" if mean_spd>SPEED_SLOW else
                     ("slow" if mean_spd>SPEED_STANDING else "stagnant"))
        return {"density_trend":trend,"mean_speed":mean_spd,"count_peak":peak,
                "count_low":low,"active_bns":len(self._active_bns),"bn_events":len(rb),
                "avg_bn_duration":avg_bn,"flow_label":fl,
                "turnaround_count":len(rtr),"avg_turnaround":avg_ta}

    def max_stationary_duration(self, tracks):
        now = time.time()
        return round(max((now-t['stationary_start'] for t in tracks
                          if t['stationary_start'] is not None), default=0.0), 1)

    def get_temporal_series(self, last_n_sec=120):
        now = time.time(); cutoff = now-last_n_sec
        with self._lock:
            c_pts = [(t,v) for t,v in self.count_ts if t>cutoff]
            s_map = {t:v for t,v in self.speed_ts if t>cutoff}
        return [{"t":round(t-now,1),"count":int(v),"speed":round(s_map.get(t,0.0),2)}
                for t,v in c_pts]

    def get_recent_turnarounds(self, n=8):
        with self._lock: return list(self.turnaround_log)[-n:]


analytics = CrowdAnalytics()

_MOV_COLOR = {'moving':(0,220,100),'slow':(0,160,255),'standing':(60,60,255)}


def _arrow(img, cx, cy, vx, vy, color, scale=5.0, min_len=6):
    ex, ey = int(cx+vx*scale), int(cy+vy*scale)
    if math.hypot(ex-cx, ey-cy) < min_len: return
    cv2.arrowedLine(img,(cx,cy),(ex,ey),color,2,tipLength=0.35,line_type=cv2.LINE_AA)


def _encode_heatmap_thumb(density, colormap, size=(160,100), threshold=0.02):
    d_max = float(density.max())
    if d_max < 1e-6:
        blank = np.zeros((size[1],size[0],3),np.uint8)
        _,buf = cv2.imencode(".jpg",blank); return base64.b64encode(buf).decode()
    d_norm   = np.clip(density/d_max*255.0,0,255).astype(np.uint8)
    colored  = cv2.applyColorMap(d_norm, colormap)
    mask     = cv2.GaussianBlur((density>d_max*threshold).astype(np.float32),(11,11),4)[:,:,np.newaxis]
    vis      = np.clip(colored.astype(np.float32)*mask,0,255).astype(np.uint8)
    thumb    = cv2.resize(vis, size)
    _,buf    = cv2.imencode(".jpg",thumb,[int(cv2.IMWRITE_JPEG_QUALITY),70])
    return base64.b64encode(buf).decode()


def render_frame(frame, tracks, global_count, fps, flow_grid, bottlenecks, bn_mode):
    h, w   = frame.shape[:2]
    rh, rw = h//GRID_ROWS, w//GRID_COLS
    out    = recon.render_depth_overlay(frame, tracks, cameras.get(PRIMARY_VIEW))
    for t in tracks:
        mv_cls = classify_movement(t); color = _MOV_COLOR[mv_cls]
        pts    = list(t['history'])
        for i in range(1,len(pts)):
            fade = i/len(pts)
            cv2.line(out,pts[i-1],pts[i],tuple(int(v*fade) for v in color),1,cv2.LINE_AA)
        x1,y1,x2,y2 = t['box']
        cv2.rectangle(out,(x1,y1),(x2,y2),color,1)
        cv2.putText(out,f"{t['id']}{mv_cls[0].upper()}",(x1,y1-3),
                    cv2.FONT_HERSHEY_SIMPLEX,0.32,color,1,cv2.LINE_AA)
        if mv_cls != 'standing':
            vx,vy = t['velocity']
            _arrow(out,(x1+x2)//2,(y1+y2)//2,vx,vy,color,scale=4.0,min_len=5)
    for r in range(GRID_ROWS): cv2.line(out,(0,r*rh),(w,r*rh),(255,255,255),1)
    for c in range(GRID_COLS): cv2.line(out,(c*rw,0),(c*rw,h),(255,255,255),1)
    for r in range(GRID_ROWS):
        for c in range(GRID_COLS):
            vx,vy,cnt,mean_spd = flow_grid[r,c]
            if cnt < REGION_FLOW_MIN_TRACKS: continue
            ratio = min(mean_spd/8.0,1.0)
            ac    = (0,int(200*(1-ratio)+255*ratio),int(255*(1-ratio)))
            _arrow(out,c*rw+rw//2,r*rh+rh//2,vx,vy,ac,scale=6.0)
    for (r,c) in bottlenecks:
        ov = out.copy()
        cv2.rectangle(ov,(c*rw,r*rh),((c+1)*rw,(r+1)*rh),
                      (0,0,180) if bn_mode=='current' else (180,0,180),-1)
        out = cv2.addWeighted(ov,0.28,out,0.72,0)
        cv2.putText(out,"CURR" if bn_mode=='current' else "PRED",
                    (c*rw+3,r*rh+22),cv2.FONT_HERSHEY_SIMPLEX,0.34,(80,130,255),1,cv2.LINE_AA)
    hud = out.copy(); cv2.rectangle(hud,(0,0),(w,44),(6,8,12),-1)
    out = cv2.addWeighted(hud,0.70,out,0.30,0)
    cv2.putText(out,f"COUNT:{global_count}",(10,30),cv2.FONT_HERSHEY_DUPLEX,0.85,(0,230,255),2,cv2.LINE_AA)
    sc = sum(1 for t in tracks if classify_movement(t)=='standing')
    cv2.putText(out,f"STAND:{sc}",(w//2-80,30),cv2.FONT_HERSHEY_SIMPLEX,0.55,(80,80,255),1,cv2.LINE_AA)
    cv2.putText(out,f"BN[{bn_mode[0].upper()}]:{len(bottlenecks)}",(w//2+30,30),
                cv2.FONT_HERSHEY_SIMPLEX,0.52,(255,140,0),1,cv2.LINE_AA)
    cv2.putText(out,f"{fps:.1f}fps",(w-85,30),cv2.FONT_HERSHEY_SIMPLEX,0.52,(130,130,130),1,cv2.LINE_AA)
    cv2.putText(out,"PETS·3D",(w-75,55),cv2.FONT_HERSHEY_SIMPLEX,0.45,(0,180,255),1,cv2.LINE_AA)
    return out


# ══════════════════════════════════════════════════════════════════════════════
# ██  CAMERA LOOP
# ══════════════════════════════════════════════════════════════════════════════

def _open_source(source):
    if os.path.isdir(source):
        imgs = sorted(glob.glob(os.path.join(source,"*.jpg")) +
                      glob.glob(os.path.join(source,"*.png")))
        return None, imgs
    cap = cv2.VideoCapture(source)
    return cap, []


def camera_loop(source):
    global _latest_frame_b64, _latest_stats

    cap, imgs = _open_source(source)
    img_idx   = 0

    def _next_frame():
        nonlocal img_idx
        if imgs:
            if img_idx >= len(imgs): img_idx = 0
            f = cv2.imread(imgs[img_idx]); img_idx += 1; return f
        ret, f = cap.read()
        if not ret:
            cap.set(cv2.CAP_PROP_POS_FRAMES, 0); ret, f = cap.read()
        return f if ret else None

    if not imgs and (cap is None or not cap.isOpened()):
        print(f"[CrowdVision3D] ERROR: Cannot open '{source}'"); return

    frame_interval = 1.0 / TARGET_FPS
    prev_time      = time.time()
    fps_smooth     = float(TARGET_FPS)
    frame_idx      = 0

    while True:
        t0    = time.time()
        frame = _next_frame()
        if frame is None: time.sleep(0.05); continue
        h, w  = frame.shape[:2]
        frame_idx += 1

        # ── Advance ALL secondary views ───────────────────────────────────────
        if frame_idx % SYNC_EVERY_N_FRAMES == 0:
            for vn, reader in secondary_readers.items():
                if reader.available:
                    sf = reader.read()
                    if sf is not None:
                        recon.update_view(vn, sf)

        # ── Cycle through view pairs for scene reconstruction ─────────────────
        if frame_idx % RECON_PAIR_INTERVAL == 0:
            recon.triangulate_next_pair()

        # ── YOLO ──────────────────────────────────────────────────────────────
        results    = model(frame, classes=[0], conf=CONF_THRESHOLD, verbose=False)[0]
        boxes_conf = []
        for box in results.boxes:
            x1,y1,x2,y2 = map(int, box.xyxy[0])
            boxes_conf.append((x1,y1,x2,y2,float(box.conf[0])))

        raw_density, cum_density = update_heatmaps(
            build_density_map(boxes_conf, h, w))
        smoothed_density = raw_density  # already smoothed inside update_heatmaps

        # re-get from buffer (update_heatmaps returns smoothed, cumulative)
        active_tracks = tracker.update(boxes_conf)
        _, flow_grid  = compute_flow_per_region(active_tracks, h, w)

        # ── 3-D person localisation (multi-view DLT) ──────────────────────────
        secondary_frames = {}
        for vn in SECONDARY_VIEWS:
            with recon._lock:
                sf = recon._view_frames.get(vn)
            if sf is not None:
                secondary_frames[vn] = sf

        people_3d = recon.process_frame(frame, active_tracks, secondary_frames,
                                         fps=fps_smooth)

        # ── Bottlenecks ───────────────────────────────────────────────────────
        bn_mode     = _control["bn_mode"]
        bottlenecks = (detect_current_bottlenecks(flow_grid, smoothed_density, h, w)
                       if bn_mode == "current"
                       else detect_predicted_bottlenecks(flow_grid))
        update_bn_score(bottlenecks)

        analytics.update(bottlenecks, active_tracks, smoothed_density, flow_grid)
        insights  = analytics.get_insights()
        max_stat  = analytics.max_stationary_duration(active_tracks)
        temporal  = analytics.get_temporal_series(last_n_sec=120)
        recent_ta = analytics.get_recent_turnarounds(8)

        mov_counts = {'moving':0,'slow':0,'standing':0}
        for t in active_tracks: mov_counts[classify_movement(t)] += 1
        g_flat  = [round(v) for v in grid_counts(smoothed_density)]

        now     = time.time(); elapsed = now-prev_time; prev_time = now
        fps_smooth = 0.85*fps_smooth + 0.15*(1.0/elapsed if elapsed>0 else TARGET_FPS)

        vis     = render_frame(frame, active_tracks, len(boxes_conf), fps_smooth,
                               flow_grid, bottlenecks, bn_mode)
        _, buf  = cv2.imencode(".jpg", vis, [int(cv2.IMWRITE_JPEG_QUALITY), JPEG_QUALITY])
        b64     = base64.b64encode(buf).decode()

        frame_thumb = _encode_heatmap_thumb(smoothed_density, cv2.COLORMAP_JET)
        cum_thumb   = _encode_heatmap_thumb(cum_density,      cv2.COLORMAP_HOT)

        bn_score_max  = float(_bn_score.max()) if _bn_score.max()>0 else 1.0
        bn_score_flat = [round(float(_bn_score[r,c]/bn_score_max),3)
                         for r in range(GRID_ROWS) for c in range(GRID_COLS)]

        with _lock:
            _latest_frame_b64 = b64
            _latest_stats = {
                "count":len(boxes_conf),"fps":round(fps_smooth,1),
                "grid":g_flat,"bottlenecks":bottlenecks,"bn_mode":bn_mode,
                "bn_score":bn_score_flat,"active_tracks":len(active_tracks),
                "mov_moving":mov_counts['moving'],"mov_slow":mov_counts['slow'],
                "mov_standing":mov_counts['standing'],
                "insights":insights,"max_stationary":max_stat,
                "temporal":temporal,"turnarounds":recent_ta,
                "frame_heatmap":frame_thumb,"cum_heatmap":cum_thumb,
                "hm_view":_control["hm_view"],
                "people_3d":     people_3d,
                "scene_pts_count": len(recon.scene_pts3d),
                "recon_ready":   recon._recon_done,
            }

        st = frame_interval - (time.time() - t0)
        if st > 0: time.sleep(st)

    if cap: cap.release()


# ══════════════════════════════════════════════════════════════════════════════
# ██  FLASK ROUTES
# ══════════════════════════════════════════════════════════════════════════════

@app.route("/")
def index():
    return render_template_string(DASHBOARD_HTML, grid_rows=GRID_ROWS, grid_cols=GRID_COLS)

@app.route("/3d")
def viewer_3d():
    return render_template_string(VIEWER_3D_HTML)

@app.route("/api/scene3d")
def api_scene3d():
    return jsonify(recon.get_scene_json())

@app.route("/api/crowd_live")
def api_crowd_live():
    return jsonify(recon.get_crowd_live())

@app.route("/api/cameras")
def api_cameras():
    out = {}
    for vn, cam in cameras.items():
        out[vn] = {"K": cam.K.tolist(), "R": cam.R.tolist(),
                   "t": cam.t.flatten().tolist(), "dist": cam.dist.tolist()}
    return jsonify(out)

@app.route("/control/<cmd>/<val>")
def control(cmd, val):
    if cmd=="bn_mode" and val in("current","predicted"): _control["bn_mode"]=val
    if cmd=="hm_view" and val in("frame","cumulative"):  _control["hm_view"]=val
    return {"ok":True,"control":dict(_control)}

@sock.route("/ws")
def stream(ws):
    """Dashboard WebSocket — full frame + stats."""
    while True:
        with _lock:
            b64 = _latest_frame_b64; stats = dict(_latest_stats)
        if b64:
            ws.send(json.dumps({"frame":b64, **stats}))
        time.sleep(0.5/TARGET_FPS)

@sock.route("/ws3d")
def stream_3d(ws):
    """Lightweight 3-D viewer WebSocket — crowd positions + trails only."""
    while True:
        crowd = recon.get_crowd_live()
        with _lock:
            stats = {
                "fps":   _latest_stats.get("fps", 0),
                "count": _latest_stats.get("count", 0),
            }
        ws.send(json.dumps({**crowd, **stats, "ts": time.time()}))
        time.sleep(0.5 / TARGET_FPS)   # ~20 Hz burst


# ══════════════════════════════════════════════════════════════════════════════
# ██  3D VIEWER — full live animated Three.js scene
# ══════════════════════════════════════════════════════════════════════════════

VIEWER_3D_HTML = r"""
<!DOCTYPE html><html lang="en"><head>
<meta charset="UTF-8"/><title>CrowdVision · 3D Live Map</title>
<link href="https://fonts.googleapis.com/css2?family=Share+Tech+Mono&family=Barlow:wght@300;500;700&display=swap" rel="stylesheet"/>
<style>
*{margin:0;padding:0;box-sizing:border-box}
body{background:#000;color:#b8d0e8;font-family:'Share Tech Mono',monospace;overflow:hidden}
canvas{display:block;width:100vw!important;height:100vh!important}

/* ── HUD ─────────────────────────────────────────────────────────────── */
#hud{position:fixed;top:0;left:0;right:0;pointer-events:none;z-index:20}
#topBar{display:flex;align-items:center;justify-content:space-between;
        padding:8px 16px;background:linear-gradient(to bottom,rgba(2,6,18,.96),transparent);
        border-bottom:1px solid rgba(0,229,255,.08)}
.hud-title{font-family:'Barlow',sans-serif;font-weight:700;font-size:15px;
           letter-spacing:3px;color:#00e5ff;text-shadow:0 0 14px rgba(0,229,255,.7)}
.hud-sub{font-size:9px;letter-spacing:2px;color:#3a6080;margin-top:2px}
#statusRow{display:flex;gap:10px;align-items:center;flex-wrap:wrap}
.pill{background:rgba(4,10,22,.85);border:1px solid rgba(0,229,255,.15);
      border-radius:20px;padding:3px 10px;font-size:10px;letter-spacing:1px;
      backdrop-filter:blur(6px)}
.pill.live{border-color:rgba(0,255,157,.4);color:#00ff9d}
.pill.warn{border-color:rgba(255,140,0,.4);color:#ff8c00}
.pill.info{color:#00e5ff}
.pill.dim{color:#3a5070}
#statusDot{width:7px;height:7px;border-radius:50%;background:#ff3d71;
           display:inline-block;margin-right:5px;vertical-align:middle}
#statusDot.live{background:#00ff9d;animation:pulseG 1.4s ease-in-out infinite}
@keyframes pulseG{0%{box-shadow:0 0 0 0 rgba(0,255,157,.8)}70%{box-shadow:0 0 0 8px rgba(0,255,157,0)}100%{box-shadow:0 0 0 0}}

/* ── Left panel ──────────────────────────────────────────────────────── */
#leftPanel{position:fixed;top:70px;left:12px;z-index:20;
           display:flex;flex-direction:column;gap:6px;width:200px;pointer-events:none}
.lpRow{background:rgba(4,10,22,.82);border:1px solid rgba(0,229,255,.1);
       border-radius:5px;padding:5px 10px;font-size:10px;
       backdrop-filter:blur(8px);letter-spacing:.5px}
.lpLabel{color:#3a6080;font-size:8px;letter-spacing:1.5px;text-transform:uppercase}
.lpVal{color:#00e5ff;font-size:14px;font-weight:bold;font-family:'Barlow',sans-serif}

/* ── Legend ──────────────────────────────────────────────────────────── */
#legend{position:fixed;top:70px;right:12px;z-index:20;
        background:rgba(4,10,22,.85);border:1px solid rgba(0,229,255,.12);
        border-radius:6px;padding:10px 14px;font-size:9px;
        backdrop-filter:blur(8px);min-width:150px}
.legTitle{color:#b8d0e8;letter-spacing:2px;font-size:9px;margin-bottom:6px;text-transform:uppercase}
.legRow{display:flex;align-items:center;gap:8px;margin-bottom:4px}
.legDot{width:10px;height:10px;border-radius:50%;flex-shrink:0;box-shadow:0 0 6px currentColor}

/* ── Controls hint ───────────────────────────────────────────────────── */
#hint{position:fixed;bottom:10px;left:50%;transform:translateX(-50%);
      font-size:9px;color:#1a2d40;letter-spacing:.8px;pointer-events:none;z-index:20;
      background:rgba(2,6,12,.5);padding:4px 14px;border-radius:20px;white-space:nowrap}
#backBtn{position:fixed;bottom:10px;right:14px;z-index:20;
         background:rgba(4,10,22,.88);border:1px solid rgba(0,229,255,.2);
         color:#00e5ff;padding:5px 14px;border-radius:4px;cursor:pointer;
         font-size:10px;text-decoration:none;letter-spacing:1px;font-family:'Share Tech Mono',monospace;
         pointer-events:all;transition:border-color .2s}
#backBtn:hover{border-color:#00e5ff}

/* ── Mini-map overlay ────────────────────────────────────────────────── */
#miniMap{position:fixed;bottom:40px;left:12px;z-index:20;
         width:200px;height:140px;background:rgba(2,6,14,.9);
         border:1px solid rgba(0,229,255,.15);border-radius:6px;overflow:hidden}
#miniMapCanvas{width:100%;height:100%}
#miniMapLabel{position:absolute;bottom:3px;right:6px;font-size:8px;color:#1a3050;letter-spacing:.5px}

/* ── Cinematic vignette ──────────────────────────────────────────────── */
#vignette{position:fixed;inset:0;pointer-events:none;z-index:15;
  background:radial-gradient(ellipse at center, transparent 55%, rgba(0,0,0,.75) 100%)}

/* ── Scanline overlay ────────────────────────────────────────────────── */
#scan{position:fixed;inset:0;pointer-events:none;z-index:16;opacity:.03;
  background:repeating-linear-gradient(0deg,transparent,transparent 2px,#000 2px,#000 4px)}

/* ── View toggle buttons ─────────────────────────────────────────────── */
#viewBtns{position:fixed;bottom:10px;left:220px;z-index:20;
          display:flex;gap:6px;pointer-events:all}
.vBtn{background:rgba(4,10,22,.85);border:1px solid rgba(0,229,255,.15);
      color:#3a6080;padding:4px 10px;border-radius:4px;cursor:pointer;
      font-size:9px;letter-spacing:1px;font-family:'Share Tech Mono',monospace;
      transition:all .2s}
.vBtn.active,.vBtn:hover{color:#00e5ff;border-color:rgba(0,229,255,.4)}
</style>
</head><body>

<!-- HUD -->
<div id="hud">
  <div id="topBar">
    <div>
      <div class="hud-title">CROWDVISION · 3D LIVE MAP</div>
      <div class="hud-sub">PETS2009 MULTI-VIEW · REAL-TIME RECONSTRUCTION</div>
    </div>
    <div id="statusRow">
      <div class="pill"><span id="statusDot"></span><span id="connLabel">CONNECTING…</span></div>
      <div class="pill info" id="countPill">CROWD: —</div>
      <div class="pill warn" id="reconPill">RECON: WAITING</div>
      <div class="pill dim"  id="fpsPill">— FPS</div>
      <div class="pill dim"  id="camPill">CAMERAS: —</div>
    </div>
  </div>
</div>

<div id="leftPanel">
  <div class="lpRow"><div class="lpLabel">Active Persons</div><div class="lpVal" id="lpCount">0</div></div>
  <div class="lpRow"><div class="lpLabel">Scene Points</div><div class="lpVal" id="lpPts">0</div></div>
  <div class="lpRow"><div class="lpLabel">Standing</div><div class="lpVal" id="lpStand" style="color:#5577ff">0</div></div>
  <div class="lpRow"><div class="lpLabel">Slow / Moving</div><div class="lpVal" id="lpMov" style="color:#00ff9d">0 / 0</div></div>
  <div class="lpRow"><div class="lpLabel">Max Speed (m/s)</div><div class="lpVal" id="lpSpeed" style="color:#ff8c00">0.00</div></div>
</div>

<div id="legend">
  <div class="legTitle">Crowd Speed</div>
  <div class="legRow"><div class="legDot" style="background:#3355ff;color:#3355ff"></div><span style="color:#5577ff">Standing</span></div>
  <div class="legRow"><div class="legDot" style="background:#00aaff;color:#00aaff"></div><span style="color:#00aaff">Slow (0.6–2.5)</span></div>
  <div class="legRow"><div class="legDot" style="background:#00ff9d;color:#00ff9d"></div><span style="color:#00ff9d">Moving (2.5–5)</span></div>
  <div class="legRow"><div class="legDot" style="background:#ffaa00;color:#ffaa00"></div><span style="color:#ffaa00">Fast (5–10)</span></div>
  <div class="legRow"><div class="legDot" style="background:#ff3d71;color:#ff3d71"></div><span style="color:#ff3d71">Sprint (&gt; 10)</span></div>
  <div style="margin-top:8px;color:#1a3050;font-size:8px;letter-spacing:1px">SCENE CLOUD: PHOTOGRAMMETRIC</div>
</div>

<div id="miniMap">
  <canvas id="miniMapCanvas"></canvas>
  <div id="miniMapLabel">TOP-DOWN</div>
</div>

<div id="vignette"></div>
<div id="scan"></div>
<div id="hint">Drag=Orbit · Scroll=Zoom · Right-drag=Pan · R=Reset View · A=Auto-rotate</div>
<a href="/" id="backBtn">← DASHBOARD</a>
<div id="viewBtns">
  <button class="vBtn active" onclick="setView('birds')">BIRD'S EYE</button>
  <button class="vBtn" onclick="setView('street')">STREET</button>
  <button class="vBtn" onclick="setView('iso')">ISOMETRIC</button>
  <button class="vBtn" onclick="toggleAutoRotate()">AUTO ▶</button>
</div>

<script src="https://cdnjs.cloudflare.com/ajax/libs/three.js/r128/three.min.js"></script>
<script>
// ═══════════════════════════════════════════════════════════════════════════
// RENDERER
// ═══════════════════════════════════════════════════════════════════════════
const renderer = new THREE.WebGLRenderer({antialias:true, alpha:false, logarithmicDepthBuffer:true});
renderer.setSize(window.innerWidth, window.innerHeight);
renderer.setPixelRatio(Math.min(window.devicePixelRatio, 2));
renderer.shadowMap.enabled  = true;
renderer.shadowMap.type     = THREE.PCFSoftShadowMap;
renderer.toneMapping        = THREE.ACESFilmicToneMapping;
renderer.toneMappingExposure = 1.1;
renderer.outputEncoding     = THREE.sRGBEncoding;
document.body.appendChild(renderer.domElement);

const scene = new THREE.Scene();
scene.background = new THREE.Color(0x010307);
scene.fog = new THREE.FogExp2(0x010307, 0.008);

// ── Camera ────────────────────────────────────────────────────────────────
const camera = new THREE.PerspectiveCamera(52, window.innerWidth/window.innerHeight, 0.05, 600);

// ── World group: PETS is Z-up, convert to Y-up ────────────────────────────
const worldGroup = new THREE.Group();
worldGroup.rotation.x = -Math.PI / 2;
scene.add(worldGroup);

// ─────────────────────────────────────────────────────────────────────────
// PROCEDURAL WORLD ENVIRONMENT
// ─────────────────────────────────────────────────────────────────────────

// ── 1. SKY (gradient dome) ────────────────────────────────────────────────
(function buildSky(){
  const skyGeo = new THREE.SphereGeometry(280, 32, 16);
  const skyMat = new THREE.ShaderMaterial({
    side: THREE.BackSide,
    uniforms: { uTop:{value:new THREE.Color(0x020714)}, uBot:{value:new THREE.Color(0x050e1c)} },
    vertexShader:`varying float vY; void main(){vY=position.y;gl_Position=projectionMatrix*modelViewMatrix*vec4(position,1.);}`,
    fragmentShader:`uniform vec3 uTop,uBot; varying float vY;
      void main(){float t=clamp((vY+100.)/260.,0.,1.);gl_FragColor=vec4(mix(uBot,uTop,t),1.);}`
  });
  scene.add(new THREE.Mesh(skyGeo, skyMat));
})();

// ── 2. STARS ──────────────────────────────────────────────────────────────
(function buildStars(){
  const N=1800, pos=new Float32Array(N*3), cols=new Float32Array(N*3);
  for(let i=0;i<N;i++){
    const th=Math.random()*Math.PI*2, ph=Math.random()*Math.PI;
    const r=200+Math.random()*60;
    pos[i*3]=r*Math.sin(ph)*Math.cos(th);
    pos[i*3+1]=r*Math.cos(ph);
    pos[i*3+2]=r*Math.sin(ph)*Math.sin(th);
    const br=0.3+Math.random()*0.7;
    cols[i*3]=br; cols[i*3+1]=br*0.9+0.1; cols[i*3+2]=br*0.8+0.2;
  }
  const geo=new THREE.BufferGeometry();
  geo.setAttribute('position',new THREE.BufferAttribute(pos,3));
  geo.setAttribute('color',new THREE.BufferAttribute(cols,3));
  scene.add(new THREE.Points(geo,new THREE.PointsMaterial({size:0.55,vertexColors:true,transparent:true,opacity:0.7})));
})();

// ── 3. REALISTIC GROUND (multi-layer) ────────────────────────────────────
function makeProcTexture(fn, size=256){
  const canvas=document.createElement('canvas'); canvas.width=canvas.height=size;
  const ctx=canvas.getContext('2d'); fn(ctx,size); return new THREE.CanvasTexture(canvas);
}

const asphaltTex = makeProcTexture((ctx,s)=>{
  ctx.fillStyle='#0d1117'; ctx.fillRect(0,0,s,s);
  for(let i=0;i<600;i++){
    ctx.fillStyle=`rgba(${20+Math.random()*12},${22+Math.random()*10},${28+Math.random()*8},0.6)`;
    const sz=1+Math.random()*3;
    ctx.fillRect(Math.random()*s,Math.random()*s,sz,sz);
  }
  // crack lines
  for(let i=0;i<8;i++){
    ctx.strokeStyle='rgba(0,0,0,0.35)'; ctx.lineWidth=0.5+Math.random();
    ctx.beginPath(); const x=Math.random()*s,y=Math.random()*s;
    ctx.moveTo(x,y); ctx.lineTo(x+(-20+Math.random()*40),y+(-20+Math.random()*40));
    ctx.stroke();
  }
});
asphaltTex.wrapS=asphaltTex.wrapT=THREE.RepeatWrapping;
asphaltTex.repeat.set(12,12);

const groundGeo = new THREE.PlaneGeometry(120, 120, 40, 40);
const groundMat = new THREE.MeshStandardMaterial({
  map: asphaltTex, roughness:0.92, metalness:0.0,
  color:0x0a0f18
});
const ground = new THREE.Mesh(groundGeo, groundMat);
ground.receiveShadow = true;
worldGroup.add(ground);

// ── 4. REALISTIC GRID (road markings style) ───────────────────────────────
// Fine grid
const fineGrid = new THREE.GridHelper(80, 80, 0x0a1520, 0x080e18);
fineGrid.position.y = 0.001;
worldGroup.add(fineGrid);
// Zone grid
const zoneGrid = new THREE.GridHelper(80, 16, 0x0e2535, 0x0a1820);
zoneGrid.position.y = 0.003;
worldGroup.add(zoneGrid);

// ── 5. ZONE MARKERS (coloured ground zones like a real venue) ─────────────
const zoneData = [
  {x:-15,z:-10,w:20,h:16,col:0x001a30,alpha:0.25},
  {x:10,z:5,w:18,h:14,col:0x001505,alpha:0.18},
  {x:-5,z:12,w:14,h:12,col:0x1a1000,alpha:0.15},
];
zoneData.forEach(z=>{
  const geo=new THREE.PlaneGeometry(z.w,z.h);
  const mat=new THREE.MeshBasicMaterial({color:z.col,transparent:true,opacity:z.alpha,depthWrite:false});
  const m=new THREE.Mesh(geo,mat); m.position.set(z.x,z.z,0.005);
  worldGroup.add(m);
});

// ── 6. BUILDINGS / PERIMETER WALLS ───────────────────────────────────────
function makeBrickTex(){
  return makeProcTexture((ctx,s)=>{
    ctx.fillStyle='#1a1f2a'; ctx.fillRect(0,0,s,s);
    const bh=14,bw=28;
    for(let row=0;row*bh<s;row++){
      const offset=row%2===0?0:bw/2;
      for(let col=-1;col*bw<s+bw;col++){
        const x=col*bw+offset, y=row*bh;
        ctx.strokeStyle='rgba(0,0,0,0.5)'; ctx.lineWidth=1;
        ctx.strokeRect(x+0.5,y+0.5,bw-1,bh-1);
        const shade=Math.random()*0.07;
        ctx.fillStyle=`rgba(${shade>0.04?30:22},${shade>0.04?36:28},${shade>0.04?48:38},0.4)`;
        ctx.fillRect(x+1,y+1,bw-2,bh-2);
      }
    }
  });
}
const brickTex=makeBrickTex();
brickTex.wrapS=brickTex.wrapT=THREE.RepeatWrapping; brickTex.repeat.set(3,2);

const buildingSpecs=[
  {x:-42,z:0,w:4,h:10,d:30,col:0x141a26},
  {x:42,z:0,w:4,h:8,d:30,col:0x12181f},
  {x:0,z:-42,w:35,h:9,d:4,col:0x13192a},
  {x:0,z:42,w:35,h:7,d:4,col:0x111720},
  // Corner features
  {x:-38,z:-38,w:6,h:12,d:6,col:0x0f151e},
  {x:38,z:-38,w:6,h:11,d:6,col:0x0f161e},
  {x:-38,z:38,w:6,h:9,d:6,col:0x101620},
  {x:38,z:38,w:6,h:10,d:6,col:0x111821},
];
buildingSpecs.forEach(b=>{
  const geo=new THREE.BoxGeometry(b.w,b.h,b.d);
  const mat=new THREE.MeshStandardMaterial({
    map:brickTex, color:b.col, roughness:0.85, metalness:0.05
  });
  const mesh=new THREE.Mesh(geo,mat);
  mesh.position.set(b.x, b.z, b.h/2);
  mesh.castShadow=mesh.receiveShadow=true;
  worldGroup.add(mesh);

  // Window lights
  const winCols=[0x224466,0x334422,0x442233,0x223344];
  for(let i=0;i<6;i++){
    if(Math.random()<0.35) continue;
    const wgeo=new THREE.PlaneGeometry(0.6,0.4);
    const wmat=new THREE.MeshBasicMaterial({color:winCols[Math.floor(Math.random()*winCols.length)],transparent:true,opacity:0.25+Math.random()*0.3});
    const win=new THREE.Mesh(wgeo,wmat);
    const side=Math.random()<0.5?1:-1;
    win.position.set(
      b.x+(side*(b.w/2+0.01)),
      b.z+(0.3+Math.random()*0.5)*b.h,
      (-b.d/3)+Math.random()*(b.d*0.6)
    );
    win.rotation.y=side*Math.PI/2;
    worldGroup.add(win);
  }

  // Rooftop edge
  const roofGeo=new THREE.BoxGeometry(b.w+0.2,0.25,b.d+0.2);
  const roofMat=new THREE.MeshStandardMaterial({color:0x0a1020,roughness:1.0});
  const roof=new THREE.Mesh(roofGeo,roofMat);
  roof.position.set(b.x, b.z, b.h+0.12);
  worldGroup.add(roof);
});

// ── 7. STREET LIGHTS ─────────────────────────────────────────────────────
const lightPositions=[
  [-30,-25],[30,-25],[-30,25],[30,25],[0,-30],[0,30],[-20,0],[20,0]
];
lightPositions.forEach(([lx,lz])=>{
  // Pole
  const poleGeo=new THREE.CylinderGeometry(0.06,0.09,5,6);
  const poleMat=new THREE.MeshStandardMaterial({color:0x1a2030,roughness:0.7,metalness:0.5});
  const pole=new THREE.Mesh(poleGeo,poleMat);
  pole.position.set(lx,lz,2.5);
  worldGroup.add(pole);
  // Lamp head
  const headGeo=new THREE.SphereGeometry(0.22,8,6);
  const headMat=new THREE.MeshStandardMaterial({
    color:0xffffff,emissive:new THREE.Color(0xffe8a0),emissiveIntensity:1.8,
    roughness:0.3,metalness:0.2
  });
  const head=new THREE.Mesh(headGeo,headMat); head.position.set(lx,lz,5.15);
  worldGroup.add(head);
  // Actual point light
  const pl=new THREE.PointLight(0xffe8a0,0.8,18,1.8);
  pl.position.set(lx,lz,5);
  worldGroup.add(pl);
  // Ground pool
  const poolGeo=new THREE.CircleGeometry(4,24);
  const poolMat=new THREE.MeshBasicMaterial({color:0x14200a,transparent:true,opacity:0.2,depthWrite:false});
  const pool=new THREE.Mesh(poolGeo,poolMat); pool.position.set(lx,lz,0.01);
  worldGroup.add(pool);
});

// ── 8. SCENE LIGHTING ────────────────────────────────────────────────────
scene.add(new THREE.AmbientLight(0x080e1e, 2.2));

// Moon/overhead cool light
const moonLight = new THREE.DirectionalLight(0x4488cc, 0.6);
moonLight.position.set(20, 60, 40);
moonLight.castShadow=true;
moonLight.shadow.mapSize.width=2048; moonLight.shadow.mapSize.height=2048;
moonLight.shadow.camera.near=0.5; moonLight.shadow.camera.far=200;
moonLight.shadow.camera.left=-60; moonLight.shadow.camera.right=60;
moonLight.shadow.camera.top=60; moonLight.shadow.camera.bottom=-60;
moonLight.shadow.bias=-0.001;
scene.add(moonLight);

// Warm fill from opposite
const warmFill = new THREE.DirectionalLight(0xffa050, 0.15);
warmFill.position.set(-30, 20, -20);
scene.add(warmFill);

// ── 9. PERIMETER FENCE / BARRIERS ────────────────────────────────────────
const fenceLen=80;
[[-40,0,0],[ 40,0,0],[0,-40,1],[0,40,1]].forEach(([fx,fz,axis])=>{
  const fgeo=new THREE.BoxGeometry(axis?fenceLen:0.2, 1.2, axis?0.2:fenceLen);
  const fmat=new THREE.MeshStandardMaterial({color:0x0a1520,roughness:0.9,metalness:0.3});
  const fm=new THREE.Mesh(fgeo,fmat); fm.position.set(fx,fz,0.6);
  worldGroup.add(fm);
});

// ── 10. AMBIENT PARTICLES (dust / atmosphere) ─────────────────────────────
(function buildParticles(){
  const N=600, pos=new Float32Array(N*3);
  for(let i=0;i<N;i++){
    pos[i*3]  = (Math.random()-0.5)*80;
    pos[i*3+1]= (Math.random()-0.5)*80;
    pos[i*3+2]= Math.random()*6;
  }
  const geo=new THREE.BufferGeometry();
  geo.setAttribute('position',new THREE.BufferAttribute(pos,3));
  const mat=new THREE.PointsMaterial({color:0x3a5070,size:0.06,transparent:true,opacity:0.25});
  worldGroup.add(new THREE.Points(geo,mat));
  // animate in render loop
  window._dustGeo=geo; window._dustPos=pos;
})();

// ── 11. CROWD DENSITY HEATMAP PLANE (ground overlay) ─────────────────────
const heatPlaneGeo = new THREE.PlaneGeometry(60, 60, 1, 1);
const heatPlaneMat = new THREE.MeshBasicMaterial({
  transparent:true, opacity:0.0, depthWrite:false
});
const heatPlane = new THREE.Mesh(heatPlaneGeo, heatPlaneMat);
heatPlane.position.z = 0.012;
worldGroup.add(heatPlane);
// We'll draw crowd density as coloured circles on the ground using instanced geometry

// ─────────────────────────────────────────────────────────────────────────
// CAMERA CONTROL
// ─────────────────────────────────────────────────────────────────────────
let isDragging=false, isRight=false, lastX=0, lastY=0;
let theta=0.45, phi=Math.PI/3.2, radius=32, panX=0, panY=0;
let autoRotate=false;

function updateCam(){
  camera.position.set(
    panX + radius*Math.sin(phi)*Math.sin(theta),
    panY + radius*Math.cos(phi),
    radius*Math.sin(phi)*Math.cos(theta)
  );
  camera.lookAt(panX, panY, 0);
}
updateCam();

const VIEW_PRESETS = {
  birds: {theta:0.45, phi:0.55, radius:38, panX:0, panY:0},
  street:{theta:0.8,  phi:1.35, radius:14, panX:0, panY:-2},
  iso:   {theta:0.6,  phi:0.85, radius:28, panX:0, panY:0},
};
function setView(name){
  const p=VIEW_PRESETS[name]; if(!p)return;
  theta=p.theta; phi=p.phi; radius=p.radius; panX=p.panX; panY=p.panY;
  updateCam();
  document.querySelectorAll('.vBtn').forEach(b=>b.classList.remove('active'));
  event.target.classList.add('active');
}
function toggleAutoRotate(){
  autoRotate=!autoRotate;
  document.querySelectorAll('.vBtn').forEach(b=>{if(b.textContent.startsWith('AUTO'))b.textContent='AUTO '+(autoRotate?'■':'▶');});
}

renderer.domElement.addEventListener('mousedown',e=>{
  isDragging=true; isRight=(e.button===2); lastX=e.clientX; lastY=e.clientY; e.preventDefault();
});
window.addEventListener('mouseup',()=>isDragging=false);
window.addEventListener('mousemove',e=>{
  if(!isDragging)return;
  const dx=(e.clientX-lastX)*0.005, dy=(e.clientY-lastY)*0.005;
  lastX=e.clientX; lastY=e.clientY;
  if(isRight){panX-=dx*radius*0.25; panY+=dy*radius*0.25;}
  else{theta-=dx; phi=Math.max(0.04,Math.min(Math.PI*0.96,phi+dy));}
  updateCam();
});
renderer.domElement.addEventListener('wheel',e=>{
  radius=Math.max(0.5,Math.min(250,radius+e.deltaY*0.02)); updateCam();
},{passive:true});
renderer.domElement.addEventListener('contextmenu',e=>e.preventDefault());
window.addEventListener('resize',()=>{
  camera.aspect=window.innerWidth/window.innerHeight;
  camera.updateProjectionMatrix();
  renderer.setSize(window.innerWidth,window.innerHeight);
});
window.addEventListener('keydown',e=>{
  if(e.key==='r'||e.key==='R'){theta=0.45;phi=Math.PI/3.2;radius=32;panX=0;panY=0;updateCam();}
  if(e.key==='a'||e.key==='A') toggleAutoRotate();
});

// Touch
let initDist=0, initRadius=0;
renderer.domElement.addEventListener('touchstart',e=>{
  if(e.touches.length===1){isDragging=true;isRight=false;lastX=e.touches[0].clientX;lastY=e.touches[0].clientY;}
  if(e.touches.length===2){initDist=Math.hypot(e.touches[0].clientX-e.touches[1].clientX,e.touches[0].clientY-e.touches[1].clientY);initRadius=radius;}
  e.preventDefault();},{passive:false});
renderer.domElement.addEventListener('touchend',()=>{isDragging=false;},{passive:false});
renderer.domElement.addEventListener('touchmove',e=>{
  if(e.touches.length===1&&isDragging){
    const dx=(e.touches[0].clientX-lastX)*0.006,dy=(e.touches[0].clientY-lastY)*0.006;
    lastX=e.touches[0].clientX;lastY=e.touches[0].clientY;
    theta-=dx;phi=Math.max(0.04,Math.min(Math.PI*0.96,phi+dy));updateCam();
  }
  if(e.touches.length===2){
    const d=Math.hypot(e.touches[0].clientX-e.touches[1].clientX,e.touches[0].clientY-e.touches[1].clientY);
    radius=Math.max(0.5,Math.min(250,initRadius*initDist/d));updateCam();
  }
  e.preventDefault();},{passive:false});

// ─────────────────────────────────────────────────────────────────────────
// SPEED → COLOR
// ─────────────────────────────────────────────────────────────────────────
function speedColor(speed,cls){
  if(cls==='standing'||speed<0.6) return new THREE.Color(0x3355ff);
  if(speed<2.5) return new THREE.Color(0x00aaff);
  if(speed<5.0) return new THREE.Color(0x00ff9d);
  if(speed<10.0) return new THREE.Color(0xffaa00);
  return new THREE.Color(0xff3d71);
}
function speedHex(speed,cls){
  if(cls==='standing'||speed<0.6) return '#3355ff';
  if(speed<2.5) return '#00aaff';
  if(speed<5.0) return '#00ff9d';
  if(speed<10.0) return '#ffaa00';
  return '#ff3d71';
}

// ─────────────────────────────────────────────────────────────────────────
// CAMERAS FROM API
// ─────────────────────────────────────────────────────────────────────────
const CAM_COLORS={
  View_001:0x00e5ff,View_003:0xff8c00,View_004:0xff3d71,
  View_005:0xc084fc,View_006:0x00ff9d,View_007:0xffdd00,View_008:0xffffff
};
async function fetchCameras(){
  try{
    const d=await(await fetch('/api/cameras')).json();
    const entries=Object.entries(d);
    document.getElementById('camPill').textContent=`CAMERAS: ${entries.length}`;
    entries.forEach(([name,cam])=>{
      const R=cam.R,t=cam.t;
      const Rt=[[R[0][0],R[1][0],R[2][0]],[R[0][1],R[1][1],R[2][1]],[R[0][2],R[1][2],R[2][2]]];
      const nt=[-t[0],-t[1],-t[2]];
      const pos=[
        Rt[0][0]*nt[0]+Rt[0][1]*nt[1]+Rt[0][2]*nt[2],
        Rt[1][0]*nt[0]+Rt[1][1]*nt[1]+Rt[1][2]*nt[2],
        Rt[2][0]*nt[0]+Rt[2][1]*nt[1]+Rt[2][2]*nt[2],
      ];
      const col=CAM_COLORS[name]||0xffffff;
      // Camera body (realistic box camera shape)
      const bodyGeo=new THREE.BoxGeometry(0.3,0.2,0.18);
      const bodyMat=new THREE.MeshStandardMaterial({color:0x1a2030,roughness:0.6,metalness:0.4});
      const body=new THREE.Mesh(bodyGeo,bodyMat);
      body.position.set(pos[0],pos[1],pos[2]);
      worldGroup.add(body);
      // Lens
      const lensGeo=new THREE.CylinderGeometry(0.06,0.08,0.1,12);
      const lensMat=new THREE.MeshStandardMaterial({color:col,emissive:new THREE.Color(col),emissiveIntensity:0.5,roughness:0.3,metalness:0.5});
      const lens=new THREE.Mesh(lensGeo,lensMat); lens.rotation.x=Math.PI/2;
      lens.position.set(0,0,-0.12); body.add(lens);
      // Glow ring
      const ringGeo=new THREE.TorusGeometry(0.22,0.025,8,24);
      const ringMat=new THREE.MeshBasicMaterial({color:col,transparent:true,opacity:0.55});
      const ring=new THREE.Mesh(ringGeo,ringMat); ring.rotation.x=Math.PI/2;
      worldGroup.add(ring); ring.position.set(pos[0],pos[1],pos[2]);
      // Mounting pole (down to ground)
      const poleH=Math.max(0.5,pos[2]);
      const poleGeo=new THREE.CylinderGeometry(0.025,0.035,poleH,6);
      const poleMat=new THREE.MeshStandardMaterial({color:0x151d28,roughness:0.8,metalness:0.4});
      const pole=new THREE.Mesh(poleGeo,poleMat);
      pole.position.set(pos[0],pos[1],pos[2]-poleH/2);
      worldGroup.add(pole);
      // View ray
      const rd=[R[2][0],R[2][1],R[2][2]];
      const rayPts=new Float32Array([pos[0],pos[1],pos[2],pos[0]+rd[0]*3,pos[1]+rd[1]*3,pos[2]+rd[2]*3]);
      const rayGeo=new THREE.BufferGeometry(); rayGeo.setAttribute('position',new THREE.BufferAttribute(rayPts,3));
      const rayLine=new THREE.Line(rayGeo,new THREE.LineBasicMaterial({color:col,transparent:true,opacity:0.25}));
      worldGroup.add(rayLine);
    });
  }catch(e){console.warn('Camera fetch error',e);}
}
fetchCameras();

// ─────────────────────────────────────────────────────────────────────────
// SCENE POINT CLOUD (photogrammetric reconstruction)
// ─────────────────────────────────────────────────────────────────────────
let sceneCloud=null;
function rebuildSceneCloud(data){
  if(sceneCloud){worldGroup.remove(sceneCloud);sceneCloud.geometry.dispose();sceneCloud=null;}
  if(!data.scene_pts||data.scene_pts.length===0)return;
  const pts=data.scene_pts,cols=data.scene_cols;
  const pos=new Float32Array(pts.length*3),col=new Float32Array(pts.length*3);
  for(let i=0;i<pts.length;i++){
    pos[i*3]=pts[i][0]; pos[i*3+1]=pts[i][1]; pos[i*3+2]=pts[i][2];
    if(cols&&cols[i]){col[i*3]=cols[i][0];col[i*3+1]=cols[i][1];col[i*3+2]=cols[i][2];}
    else{col[i*3]=0.08;col[i*3+1]=0.14;col[i*3+2]=0.28;}
  }
  const geo=new THREE.BufferGeometry();
  geo.setAttribute('position',new THREE.BufferAttribute(pos,3));
  geo.setAttribute('color',new THREE.BufferAttribute(col,3));
  sceneCloud=new THREE.Points(geo,new THREE.PointsMaterial({
    size:0.055,vertexColors:true,transparent:true,opacity:0.7,sizeAttenuation:true
  }));
  worldGroup.add(sceneCloud);
  document.getElementById('lpPts').textContent=pts.length.toLocaleString();
}

let lastSceneFetch=0;
async function maybeRefreshScene(recon_ready){
  const now=Date.now();
  if(recon_ready&&now-lastSceneFetch>8000){
    lastSceneFetch=now;
    try{
      const d=await(await fetch('/api/scene3d')).json();
      rebuildSceneCloud(d);
      document.getElementById('reconPill').textContent='RECON: READY ✓';
      document.getElementById('reconPill').style.borderColor='rgba(0,255,157,.4)';
      document.getElementById('reconPill').style.color='#00ff9d';
    }catch(e){}
  }
}

// ─────────────────────────────────────────────────────────────────────────
// PER-PERSON 3D OBJECTS (highly realistic crowd dots)
// ─────────────────────────────────────────────────────────────────────────
const personObjs={};

function getOrCreatePerson(id,color){
  if(personObjs[id])return personObjs[id];

  // Main body sphere (person representation)
  const bodyGeo=new THREE.SphereGeometry(0.24,12,10);
  const bodyMat=new THREE.MeshStandardMaterial({
    color, emissive:color, emissiveIntensity:0.5,
    roughness:0.4, metalness:0.1,
    transparent:true, opacity:0.92
  });
  const body=new THREE.Mesh(bodyGeo,bodyMat);
  body.castShadow=true;
  worldGroup.add(body);

  // Inner bright core (holographic feel)
  const coreGeo=new THREE.SphereGeometry(0.10,8,6);
  const coreMat=new THREE.MeshBasicMaterial({color:0xffffff,transparent:true,opacity:0.35});
  const core=new THREE.Mesh(coreGeo,coreMat);
  worldGroup.add(core);

  // Ground shadow disc (soft)
  const shadowGeo=new THREE.CircleGeometry(0.38,20);
  const shadowMat=new THREE.MeshBasicMaterial({
    color:0x000000,transparent:true,opacity:0.45,depthWrite:false
  });
  const shadowDisc=new THREE.Mesh(shadowGeo,shadowMat);
  shadowDisc.rotation.x=-Math.PI/2;
  worldGroup.add(shadowDisc);

  // Animated ring (foot level pulse)
  const ringGeo=new THREE.TorusGeometry(0.36,0.028,6,24);
  const ringMat=new THREE.MeshBasicMaterial({color,transparent:true,opacity:0.7});
  const ring=new THREE.Mesh(ringGeo,ringMat);
  ring.rotation.x=Math.PI/2;
  worldGroup.add(ring);

  // Outer pulse ring (second, larger)
  const outerRingGeo=new THREE.TorusGeometry(0.55,0.018,6,24);
  const outerRingMat=new THREE.MeshBasicMaterial({color,transparent:true,opacity:0.3});
  const outerRing=new THREE.Mesh(outerRingGeo,outerRingMat);
  outerRing.rotation.x=Math.PI/2;
  worldGroup.add(outerRing);

  // Vertical beam (holographic scan line)
  const beamGeo=new THREE.CylinderGeometry(0.015,0.015,1.8,6);
  const beamMat=new THREE.MeshBasicMaterial({color,transparent:true,opacity:0.18});
  const beam=new THREE.Mesh(beamGeo,beamMat);
  worldGroup.add(beam);

  // Speed indicator (small directional arrow bar above)
  const arrowGeo=new THREE.ConeGeometry(0.07,0.22,6);
  const arrowMat=new THREE.MeshBasicMaterial({color,transparent:true,opacity:0.5});
  const arrow=new THREE.Mesh(arrowGeo,arrowMat);
  worldGroup.add(arrow);

  personObjs[id]={body,core,shadowDisc,ring,outerRing,beam,arrow,
                   trailLine:null,trailPts:null,lastSeen:Date.now(),color,_phaseOff:Math.random()*Math.PI*2};
  return personObjs[id];
}

function updatePersonTrail(id,trail,color){
  const obj=personObjs[id]; if(!obj)return;
  if(obj.trailLine){worldGroup.remove(obj.trailLine);obj.trailLine.geometry.dispose();obj.trailLine=null;}
  if(!trail||trail.length<2)return;

  // Build trail with fading alpha via vertex colors
  const N=trail.length;
  const pts3d=[], colArr=new Float32Array(N*3);
  for(let i=0;i<N;i++){
    pts3d.push(new THREE.Vector3(trail[i][0],trail[i][1],trail[i][2]+0.15));
    const a=i/(N-1);
    const c=new THREE.Color(color);
    colArr[i*3]=c.r*a; colArr[i*3+1]=c.g*a; colArr[i*3+2]=c.b*a;
  }
  const geo=new THREE.BufferGeometry().setFromPoints(pts3d);
  geo.setAttribute('color',new THREE.BufferAttribute(colArr,3));
  const mat=new THREE.LineBasicMaterial({vertexColors:true,transparent:true,opacity:0.7,linewidth:1});
  const line=new THREE.Line(geo,mat);
  worldGroup.add(line); obj.trailLine=line;
}

function updatePerson(id,xyz,speed,cls,trail){
  const color=speedColor(speed,cls);
  const hexCol=color.getHex();
  const obj=getOrCreatePerson(id,hexCol);
  const[x,y,z]=xyz;
  const t=Date.now()*0.001;
  const phase=obj._phaseOff;

  // Smooth height bob for movers
  const bob=(cls==='standing')?0:(Math.sin(t*4+phase)*0.04);

  obj.body.position.set(x,y,z+0.28+bob);
  obj.body.material.color.set(color);
  obj.body.material.emissive.set(color);

  obj.core.position.set(x,y,z+0.28+bob);

  obj.shadowDisc.position.set(x,y,z+0.002);

  // Pulse ring scale
  const pulse1=1.0+0.15*Math.sin(t*3.5+phase);
  obj.ring.position.set(x,y,z+0.02);
  obj.ring.material.color.set(color);
  obj.ring.scale.set(pulse1,1,pulse1);

  // Outer ring: opposite phase, larger
  const pulse2=1.0+0.22*Math.sin(t*2.8+phase+Math.PI*0.6);
  obj.outerRing.position.set(x,y,z+0.02);
  obj.outerRing.material.color.set(color);
  obj.outerRing.scale.set(pulse2,1,pulse2);
  obj.outerRing.material.opacity=0.15+0.15*Math.sin(t*2.8+phase);

  // Vertical beam
  obj.beam.position.set(x,y,z+0.9);
  obj.beam.material.color.set(color);
  obj.beam.scale.y=0.7+0.3*Math.sin(t*2+phase);

  // Arrow (points upward, tilted by movement direction — simplified)
  obj.arrow.position.set(x,y,z+0.72+bob);
  obj.arrow.material.color.set(color);
  obj.arrow.material.opacity=(cls==='standing')?0.0:0.5;
  obj.arrow.rotation.z=t*2.5*((cls==='moving')?1:0.3);

  obj.lastSeen=Date.now();
  updatePersonTrail(id,trail,color);
}

function cleanStalePersons(){
  const now=Date.now();
  Object.keys(personObjs).forEach(id=>{
    const obj=personObjs[id];
    if(now-obj.lastSeen>4500){
      [obj.body,obj.core,obj.shadowDisc,obj.ring,obj.outerRing,obj.beam,obj.arrow].forEach(m=>{
        worldGroup.remove(m); m.geometry.dispose();
      });
      if(obj.trailLine){worldGroup.remove(obj.trailLine);obj.trailLine.geometry.dispose();}
      delete personObjs[id];
    }
  });
}

// ─────────────────────────────────────────────────────────────────────────
// MINI-MAP (top-down 2D canvas overlay)
// ─────────────────────────────────────────────────────────────────────────
const mmCanvas=document.getElementById('miniMapCanvas');
const mmCtx=mmCanvas.getContext('2d');
let _lastPersons=[];

function drawMiniMap(persons){
  const W=mmCanvas.offsetWidth||200, H=mmCanvas.offsetHeight||140;
  mmCanvas.width=W; mmCanvas.height=H;
  mmCtx.fillStyle='#010509'; mmCtx.fillRect(0,0,W,H);
  // Grid
  mmCtx.strokeStyle='#0a1520'; mmCtx.lineWidth=0.5;
  for(let i=0;i<=8;i++){
    mmCtx.beginPath(); mmCtx.moveTo(i*(W/8),0); mmCtx.lineTo(i*(W/8),H); mmCtx.stroke();
    mmCtx.beginPath(); mmCtx.moveTo(0,i*(H/8)); mmCtx.lineTo(W,i*(H/8)); mmCtx.stroke();
  }
  if(!persons||persons.length===0){
    mmCtx.fillStyle='#1a3050'; mmCtx.font='9px Share Tech Mono';
    mmCtx.fillText('Awaiting data…',6,H/2); return;
  }
  const allX=persons.flatMap(p=>[p.xyz[0],...(p.trail||[]).map(t=>t[0])]);
  const allY=persons.flatMap(p=>[p.xyz[1],...(p.trail||[]).map(t=>t[1])]);
  const xMin=Math.min(...allX)-3, xMax=Math.max(...allX)+3;
  const yMin=Math.min(...allY)-3, yMax=Math.max(...allY)+3;
  const sx=v=>(v-xMin)/(xMax-xMin+.01)*(W-14)+7;
  const sy=v=>H-((v-yMin)/(yMax-yMin+.01)*(H-14)+7);

  // Trails
  persons.forEach(p=>{
    if(!p.trail||p.trail.length<2)return;
    mmCtx.beginPath();
    mmCtx.moveTo(sx(p.trail[0][0]),sy(p.trail[0][1]));
    p.trail.forEach(pt=>mmCtx.lineTo(sx(pt[0]),sy(pt[1])));
    mmCtx.strokeStyle=speedHex(p.speed,p.cls)+'55'; mmCtx.lineWidth=1; mmCtx.stroke();
  });
  // Dots
  persons.forEach(p=>{
    const px=sx(p.xyz[0]),py=sy(p.xyz[1]);
    const col=speedHex(p.speed,p.cls);
    const g=mmCtx.createRadialGradient(px,py,0,px,py,7);
    g.addColorStop(0,col+'cc'); g.addColorStop(1,col+'00');
    mmCtx.beginPath(); mmCtx.arc(px,py,7,0,Math.PI*2); mmCtx.fillStyle=g; mmCtx.fill();
    mmCtx.beginPath(); mmCtx.arc(px,py,2.8,0,Math.PI*2); mmCtx.fillStyle=col; mmCtx.fill();
  });
  // Count label
  mmCtx.fillStyle='#1a3a56'; mmCtx.font='8px Share Tech Mono';
  mmCtx.fillText(`${persons.length} active`,4,H-4);
}

// ─────────────────────────────────────────────────────────────────────────
// WEBSOCKET
// ─────────────────────────────────────────────────────────────────────────
let ws, reconnectTimer;
let _statsCounts={stand:0,slow:0,move:0};

function connect3d(){
  document.getElementById('statusDot').className='';
  document.getElementById('connLabel').textContent='CONNECTING…';
  ws=new WebSocket(`ws://${location.host}/ws3d`);
  ws.onopen=()=>{
    document.getElementById('statusDot').className='live';
    document.getElementById('connLabel').textContent='LIVE';
  };
  ws.onmessage=e=>{
    const d=JSON.parse(e.data);
    const persons=d.persons||[];
    _lastPersons=persons;
    let maxSpd=0, nStand=0, nSlow=0, nMove=0;
    persons.forEach(p=>{
      updatePerson(p.id,p.xyz,p.speed,p.cls,p.trail);
      if(p.speed>maxSpd)maxSpd=p.speed;
      if(p.cls==='standing')nStand++;
      else if(p.cls==='slow')nSlow++;
      else nMove++;
    });
    cleanStalePersons();
    document.getElementById('lpCount').textContent=d.count||0;
    document.getElementById('lpStand').textContent=nStand;
    document.getElementById('lpMov').textContent=`${nSlow} / ${nMove}`;
    document.getElementById('lpSpeed').textContent=maxSpd.toFixed(2);
    document.getElementById('countPill').textContent=`CROWD: ${d.count||0}`;
    document.getElementById('fpsPill').textContent=`${(d.fps||0).toFixed(1)} FPS`;
    drawMiniMap(persons);
    maybeRefreshScene(d.recon_ready);
  };
  ws.onerror=()=>{document.getElementById('statusDot').className='';document.getElementById('connLabel').textContent='ERROR';};
  ws.onclose=()=>{
    document.getElementById('statusDot').className='';
    document.getElementById('connLabel').textContent='RECONNECTING…';
    clearTimeout(reconnectTimer); reconnectTimer=setTimeout(connect3d,2000);
  };
}
connect3d();

// ─────────────────────────────────────────────────────────────────────────
// ANIMATION LOOP
// ─────────────────────────────────────────────────────────────────────────
let renderFrames=0, renderT=performance.now();
const clock=new THREE.Clock();

function animate(){
  requestAnimationFrame(animate);
  const elapsed=clock.getElapsedTime();

  // Auto-rotate
  if(autoRotate){theta+=0.0008; updateCam();}

  // Animate ambient dust particles
  if(window._dustPos){
    const pos=window._dustPos;
    for(let i=0;i<pos.length/3;i++){
      pos[i*3+2]+=0.003+Math.sin(elapsed*0.5+i)*0.001;
      if(pos[i*3+2]>6) pos[i*3+2]=0;
    }
    window._dustGeo.attributes.position.needsUpdate=true;
  }

  // Animate person outer rings (phase-offset pulse for realism)
  Object.values(personObjs).forEach(obj=>{
    if(!obj.outerRing) return;
    const ph=obj._phaseOff||0;
    const s=1.0+0.25*Math.sin(elapsed*2.5+ph);
    obj.outerRing.scale.set(s,1,s);
  });

  renderer.render(scene,camera);

  renderFrames++;
  const now=performance.now();
  if(now-renderT>600){
    document.getElementById('fpsPill').textContent=`${(renderFrames*1000/(now-renderT)).toFixed(1)} FPS`;
    renderFrames=0; renderT=now;
  }
}
animate();

// Initial scene cloud fetch
setTimeout(async()=>{
  try{
    const d=await(await fetch('/api/scene3d')).json();
    rebuildSceneCloud(d); lastSceneFetch=Date.now();
  }catch(e){}
},1500);
</script></body></html>
"""


# ══════════════════════════════════════════════════════════════════════════════
# ██  DASHBOARD HTML
# ══════════════════════════════════════════════════════════════════════════════

DASHBOARD_HTML = r"""
<!DOCTYPE html><html lang="en"><head>
<meta charset="UTF-8"/>
<meta name="viewport" content="width=device-width,initial-scale=1"/>
<title>CrowdVision · PETS2009 · 3D</title>
<link href="https://fonts.googleapis.com/css2?family=Share+Tech+Mono&family=Barlow:wght@300;500;700;900&display=swap" rel="stylesheet"/>
<style>
  :root{--bg:#04060d;--panel:#090e1a;--border:#152030;--accent:#00e5ff;
        --red:#ff3d71;--green:#00ff9d;--orange:#ff8c00;--purple:#c084fc;
        --dim:#3a5070;--text:#b8d0e8;--mono:'Share Tech Mono',monospace;--ui:'Barlow',sans-serif}
  *,*::before,*::after{box-sizing:border-box;margin:0;padding:0}
  html,body{height:100%;background:var(--bg);color:var(--text);font-family:var(--ui);overflow:hidden}
  body::after{content:'';position:fixed;inset:0;pointer-events:none;z-index:9999;
    background:repeating-linear-gradient(0deg,transparent,transparent 2px,rgba(0,0,0,.07) 2px,rgba(0,0,0,.07) 4px)}
  #root{display:grid;grid-template-rows:46px 1fr;grid-template-columns:1fr 310px;height:100vh}
  header{grid-column:1/-1;display:flex;align-items:center;gap:10px;padding:0 16px;
         background:var(--panel);border-bottom:1px solid var(--border)}
  .logo{font-family:var(--mono);font-size:14px;color:var(--accent);letter-spacing:2px}
  .logo span{color:var(--red)}
  .blinker{display:flex;align-items:center;gap:6px;font-family:var(--mono);font-size:10px;letter-spacing:1px}
  .blinker-dot{width:9px;height:9px;border-radius:50%;flex-shrink:0}
  .blinker-dot.live{background:var(--green);animation:pulse-live 1.4s ease-in-out infinite}
  .blinker-dot.stopped{background:var(--red)}.blinker-dot.connecting{background:var(--orange);animation:pulse-live .7s ease-in-out infinite}
  @keyframes pulse-live{0%{box-shadow:0 0 0 0 rgba(0,255,157,.7)}70%{box-shadow:0 0 0 8px rgba(0,255,157,0)}100%{box-shadow:0 0 0 0 rgba(0,255,157,0)}}
  #blinker-label{color:var(--green)}#blinker-label.stopped{color:var(--red)}#blinker-label.connecting{color:var(--orange)}
  .tog-group{display:flex;gap:5px;margin-left:10px;align-items:center}
  .tog-lbl{font-family:var(--mono);font-size:10px;color:var(--dim)}
  .tog{font-family:var(--mono);font-size:10px;padding:3px 8px;border-radius:3px;border:1px solid var(--border);
       color:var(--dim);background:transparent;cursor:pointer;letter-spacing:1px;transition:all .2s}
  .tog.active-bn{border-color:var(--orange);color:var(--orange);background:rgba(255,140,0,.12)}
  .tog.active-hm{border-color:var(--accent);color:var(--accent);background:rgba(0,229,255,.10)}
  .tog.t3d{border-color:var(--purple);color:var(--purple);background:rgba(192,100,252,.12)}
  .ml{margin-left:auto;font-family:var(--mono);font-size:12px;color:var(--dim)}
  #video-wrap{position:relative;background:#000;border-right:1px solid var(--border);overflow:hidden}
  #feed{width:100%;height:100%;object-fit:contain;display:block}
  #nosig{position:absolute;inset:0;display:flex;flex-direction:column;align-items:center;
         justify-content:center;gap:10px;font-family:var(--mono);color:var(--dim);font-size:13px}
  .spin{width:28px;height:28px;border:2px solid var(--border);border-top-color:var(--accent);
        border-radius:50%;animation:rot .7s linear infinite}
  @keyframes rot{to{transform:rotate(360deg)}}
  #sidebar{display:flex;flex-direction:column;background:var(--panel);overflow-y:auto}
  .sec{padding:10px 13px;border-bottom:1px solid var(--border)}
  .st{font-family:var(--mono);font-size:9px;letter-spacing:2px;color:var(--dim);text-transform:uppercase;margin-bottom:6px}
  #cnt{font-family:var(--mono);font-size:46px;color:var(--accent);line-height:1;text-shadow:0 0 18px rgba(0,229,255,.35)}
  .csub{font-family:var(--mono);font-size:10px;color:var(--dim);letter-spacing:1px;margin-top:2px}
  #tchart{width:100%;height:70px;display:block;margin-top:8px}
  .chart-legend{display:flex;gap:12px;margin-top:3px}
  .cl{font-family:var(--mono);font-size:9px;display:flex;align-items:center;gap:4px}
  .cl-dot{width:8px;height:2px;border-radius:1px}
  .pills3{display:grid;grid-template-columns:repeat(3,1fr);gap:4px;margin-bottom:4px}
  .pills2{display:flex;gap:5px}.pills3d{display:flex;gap:5px;margin-top:4px}
  .pill{padding:6px 3px;border-radius:4px;border:1px solid var(--border);text-align:center;font-family:var(--mono)}
  .pill .pv{font-size:18px;line-height:1}.pill .pk{font-size:8px;letter-spacing:1px;color:var(--dim);margin-top:1px}
  .pmov{border-color:var(--green)}.pmov .pv{color:var(--green)}
  .pslow{border-color:var(--accent)}.pslow .pv{color:var(--accent)}
  .pstand{border-color:var(--red)}.pstand .pv{color:var(--red)}
  .pbn{border-color:var(--orange);flex:1}.pbn .pv{color:var(--orange)}
  .pstat{border-color:var(--purple);flex:1}.pstat .pv{color:var(--purple)}
  .p3d{border-color:#00aaff;flex:1}.p3d .pv{color:#00aaff;font-size:13px}
  #grid{display:grid;grid-template-columns:repeat({{ grid_cols }},1fr);gap:3px}
  .cell{border:1px solid var(--border);border-radius:2px;padding:3px 2px;text-align:center;
        font-family:var(--mono);font-size:12px;transition:background .25s,color .25s,border-color .25s}
  .hot{background:rgba(255,61,113,.18);border-color:var(--red);color:var(--red)}
  .warm{background:rgba(255,140,0,.12);border-color:var(--orange);color:var(--orange)}
  .cool{background:rgba(0,255,157,.06);border-color:var(--green);color:var(--green)}
  .bn-curr{background:rgba(255,80,0,.25);border-color:#ff5000;color:#ff8040}
  .bn-pred{background:rgba(192,100,252,.22);border-color:var(--purple);color:var(--purple)}
  #hmPanel{width:100%;border-radius:3px;border:1px solid var(--border);margin-top:5px;display:block}
  .ins-row{display:flex;justify-content:space-between;padding:2px 0;border-bottom:1px solid rgba(21,32,48,.5)}
  .ins-k{color:var(--dim);font-family:var(--mono);font-size:10px}
  .ins-v{color:var(--text);font-family:var(--mono);font-size:10px}
  .ins-v.rising{color:var(--red)}.ins-v.falling{color:var(--green)}
  .ins-v.flowing{color:var(--green)}.ins-v.stagnant{color:var(--red)}
  #talog,#log{font-family:var(--mono);font-size:10px;color:var(--dim);line-height:1.7;max-height:88px;overflow-y:auto}
  .lt{color:var(--accent)}.lm{color:var(--text)}.lw{color:var(--red)}.lg{color:var(--green)}
  #miniMap3d{width:100%;height:110px;border:1px solid var(--border);border-radius:3px;margin-top:5px;background:#020408}
  ::-webkit-scrollbar{width:3px}::-webkit-scrollbar-thumb{background:var(--border);border-radius:2px}
</style></head><body>
<div id="root">
  <header>
    <div class="logo">Crowd<span>Vision</span> <span style="color:var(--purple);font-size:11px">PETS·3D</span></div>
    <div class="blinker" style="margin-left:8px">
      <div class="blinker-dot connecting" id="blinkDot"></div>
      <span id="blinker-label" class="connecting">CONNECTING</span>
    </div>
    <div class="tog-group" style="margin-left:16px">
      <span class="tog-lbl">BN:</span>
      <button class="tog active-bn" id="togCurr" onclick="setBnMode('current')">CURRENT</button>
      <button class="tog"           id="togPred" onclick="setBnMode('predicted')">PREDICTED</button>
    </div>
    <div class="tog-group">
      <span class="tog-lbl">HM:</span>
      <button class="tog active-hm" id="togFrame" onclick="setHmView('frame')">FRAME</button>
      <button class="tog"           id="togCum"   onclick="setHmView('cumulative')">CUMUL</button>
    </div>
    <div class="tog-group">
      <a href="/3d" target="_blank" class="tog t3d">3D VIEWER ↗</a>
      <a href="/api/cameras" target="_blank" class="tog" style="font-size:9px">CALIB ↗</a>
    </div>
    <div class="ml" id="fpsEl">-- FPS</div>
  </header>

  <div id="video-wrap">
    <img id="feed" alt=""/>
    <div id="nosig"><div class="spin"></div>Waiting for stream…</div>
  </div>

  <div id="sidebar">
    <div class="sec">
      <div class="st">Global Count</div>
      <div id="cnt">—</div><div class="csub">PERSONS DETECTED</div>
      <canvas id="tchart"></canvas>
      <div class="chart-legend">
        <div class="cl"><div class="cl-dot" style="background:#00e5ff"></div><span style="color:var(--dim)">count</span></div>
        <div class="cl"><div class="cl-dot" style="background:rgba(0,255,157,.6)"></div><span style="color:var(--dim)">speed</span></div>
      </div>
    </div>
    <div class="sec">
      <div class="st">Movement Classification</div>
      <div class="pills3">
        <div class="pill pmov"><div class="pv" id="pmov">0</div><div class="pk">MOVING</div></div>
        <div class="pill pslow"><div class="pv" id="pslow">0</div><div class="pk">SLOW</div></div>
        <div class="pill pstand"><div class="pv" id="pstand">0</div><div class="pk">STANDING</div></div>
      </div>
      <div class="pills2">
        <div class="pill pbn"><div class="pv" id="pbn">0</div><div class="pk">BOTTLENECKS</div></div>
        <div class="pill pstat"><div class="pv" id="pstat">0s</div><div class="pk">MAX STATIONARY</div></div>
      </div>
      <div class="pills3d">
        <div class="pill p3d"><div class="pv" id="p3dPts">0</div><div class="pk">3D SCENE PTS</div></div>
        <div class="pill p3d"><div class="pv" id="p3dPpl">0</div><div class="pk">3D CROWD PTS</div></div>
      </div>
    </div>
    <div class="sec"><div class="st">Region Density</div><div id="grid"></div></div>
    <div class="sec">
      <div class="st" id="hmTitle">Frame Heatmap (JET)</div>
      <img id="hmPanel" src="" alt="heatmap"/>
    </div>
    <div class="sec">
      <div class="st">3D Top-Down Map · Ground Plane <span style="color:var(--purple);font-size:8px">(speed-coloured)</span></div>
      <canvas id="miniMap3d"></canvas>
    </div>
    <div class="sec"><div class="st">Analytics · Flow Dynamics</div><div id="insBox"></div></div>
    <div class="sec" style="flex:0">
      <div class="st">Turnaround Log</div>
      <div id="talog">Waiting…</div>
    </div>
    <div class="sec" style="flex:1"><div class="st">Event Log</div><div id="log"></div></div>
  </div>
</div>

<script>
const tc=document.getElementById('tchart'),tx=tc.getContext('2d');let tcData=[];
function drawChart(){
  const W=tc.offsetWidth||284,H=70;tc.width=W;tc.height=H;tx.clearRect(0,0,W,H);
  if(tcData.length<2)return;
  const counts=tcData.map(p=>p.count),speeds=tcData.map(p=>p.speed);
  const maxC=Math.max(...counts,1),maxS=Math.max(...speeds,0.1);
  const ts=tcData.map(p=>p.t),minT=ts[0],range=ts[ts.length-1]-minT||1;
  const xp=t=>(t-minT)/range*W,yC=v=>H-(v/maxC)*H*.85-2,yS=v=>H-(v/maxS)*H*.5-2;
  tx.beginPath();tx.moveTo(xp(ts[0]),H);
  tcData.forEach((p,i)=>tx.lineTo(xp(ts[i]),yC(p.count)));
  tx.lineTo(xp(ts[ts.length-1]),H);tx.closePath();
  const gC=tx.createLinearGradient(0,0,0,H);
  gC.addColorStop(0,'rgba(0,229,255,.28)');gC.addColorStop(1,'rgba(0,229,255,.02)');
  tx.fillStyle=gC;tx.fill();
  tx.beginPath();tcData.forEach((p,i)=>i?tx.lineTo(xp(ts[i]),yC(p.count)):tx.moveTo(xp(ts[i]),yC(p.count)));
  tx.strokeStyle='#00e5ff';tx.lineWidth=1.5;tx.stroke();
  tx.beginPath();tx.setLineDash([3,3]);
  tcData.forEach((p,i)=>i?tx.lineTo(xp(ts[i]),yS(p.speed)):tx.moveTo(xp(ts[i]),yS(p.speed)));
  tx.strokeStyle='rgba(0,255,157,.65)';tx.lineWidth=1.2;tx.stroke();tx.setLineDash([]);
}
const GRID_ROWS={{ grid_rows }},GRID_COLS={{ grid_cols }},GRID_TOTAL=GRID_ROWS*GRID_COLS;
const gridEl=document.getElementById('grid');const cells=[];
for(let i=0;i<GRID_TOTAL;i++){const d=document.createElement('div');d.className='cell';d.textContent='0';gridEl.appendChild(d);cells.push(d);}
function updGrid(flat,bns,bnMode){
  if(!flat||flat.length<GRID_TOTAL)return;
  const bnSet=new Set((bns||[]).map(b=>b[0]*GRID_COLS+b[1]));
  const mx=Math.max(...flat,1);const bc=bnMode==='predicted'?'bn-pred':'bn-curr';
  flat.forEach((v,i)=>{cells[i].textContent=v;cells[i].className='cell '+(bnSet.has(i)?bc:v/mx>.72?'hot':v/mx>.38?'warm':'cool');});
}

// Enhanced 3D mini-map: shows per-person trails + speed colours
const mm=document.getElementById('miniMap3d'),mx2=mm.getContext('2d');
const miniTrails={};  // id -> [[x,y],...]
function speedHex(speed,cls){
  if(cls==='standing'||speed<0.6) return '#3355ff';
  if(speed<2.5) return '#00aaff';
  if(speed<5.0) return '#00ff9d';
  if(speed<10)  return '#ffaa00';
  return '#ff3d71';
}
function draw3dMap(persons){
  const W=mm.offsetWidth||284,H=110;mm.width=W;mm.height=H;
  mx2.fillStyle='#020408';mx2.fillRect(0,0,W,H);
  if(!persons||persons.length===0){
    mx2.fillStyle='#3a5070';mx2.font='9px Share Tech Mono';
    mx2.fillText('Waiting for 3D data…',6,H/2);return;
  }
  const allX=persons.map(p=>p.xyz[0]),allY=persons.map(p=>p.xyz[1]);
  // Also include trail points
  persons.forEach(p=>{if(p.trail)p.trail.forEach(pt=>{allX.push(pt[0]);allY.push(pt[1]);});});
  const xMin=Math.min(...allX)-2,xMax=Math.max(...allX)+2;
  const yMin=Math.min(...allY)-2,yMax=Math.max(...allY)+2;
  const scX=v=>(v-xMin)/(xMax-xMin+0.01)*(W-12)+6;
  const scY=v=>H-((v-yMin)/(yMax-yMin+0.01)*(H-12)+6);
  // Grid lines
  mx2.strokeStyle='#0d1a2a';mx2.lineWidth=1;
  for(let i=0;i<=4;i++){
    mx2.beginPath();mx2.moveTo(i*(W/4),0);mx2.lineTo(i*(W/4),H);mx2.stroke();
    mx2.beginPath();mx2.moveTo(0,i*(H/4));mx2.lineTo(W,i*(H/4));mx2.stroke();
  }
  // Draw trails
  persons.forEach(p=>{
    if(!p.trail||p.trail.length<2)return;
    const col=speedHex(p.speed,p.cls);
    mx2.beginPath();
    mx2.moveTo(scX(p.trail[0][0]),scY(p.trail[0][1]));
    for(let i=1;i<p.trail.length;i++){
      mx2.lineTo(scX(p.trail[i][0]),scY(p.trail[i][1]));
    }
    mx2.strokeStyle=col+'66';mx2.lineWidth=1.2;mx2.stroke();
  });
  // Draw dots
  persons.forEach(p=>{
    const px=scX(p.xyz[0]),py=scY(p.xyz[1]);
    const col=speedHex(p.speed,p.cls);
    // Glow
    const grad=mx2.createRadialGradient(px,py,0,px,py,7);
    grad.addColorStop(0,col+'cc');grad.addColorStop(1,col+'00');
    mx2.beginPath();mx2.arc(px,py,7,0,Math.PI*2);mx2.fillStyle=grad;mx2.fill();
    // Core dot
    mx2.beginPath();mx2.arc(px,py,3.5,0,Math.PI*2);mx2.fillStyle=col;mx2.fill();
  });
  mx2.fillStyle='#3a5070';mx2.font='8px Share Tech Mono';
  mx2.fillText(`${persons.length} persons · top-down X-Y`,4,H-3);
}

const insBox=document.getElementById('insBox');
function updInsights(ins,maxStat){
  if(!ins)return;
  const rows=[['Density Trend',ins.density_trend,ins.density_trend],['Count Peak/Low',`${ins.count_peak}/${ins.count_low}`,''],
    ['Mean Speed (px/f)',ins.mean_speed,''],['Flow Pattern',ins.flow_label,ins.flow_label],
    ['Active BNs',ins.active_bns,''],['Avg BN Duration',`${ins.avg_bn_duration}s`,''],
    ['BN Events (2min)',ins.bn_events,''],['Turnarounds (2m)',ins.turnaround_count,''],
    ['Avg Turnaround',`${ins.avg_turnaround}s`,''],['Max Stationary',`${maxStat}s`,'']];
  insBox.innerHTML=rows.map(([k,v,c])=>`<div class="ins-row"><span class="ins-k">${k}</span><span class="ins-v ${c}">${v}</span></div>`).join('');
}
const talogEl=document.getElementById('talog');
function updTurnaround(ta){
  if(!ta||ta.length===0){talogEl.textContent='No turnaround events yet';return;}
  talogEl.innerHTML=[...ta].reverse().map(e=>{
    const ts=new Date(e.time*1000).toTimeString().slice(0,8);
    return `<span class="lt">[${ts}]</span> #<span style="color:var(--accent)">${e.id}</span> resumed after <span style="color:var(--orange)">${e.duration}s</span>`;
  }).join('<br>');
}
const hmPanel=document.getElementById('hmPanel'),hmTitle=document.getElementById('hmTitle');
let currentHmView='frame';
function updHeatmap(d){
  if(currentHmView==='cumulative'&&d.cum_heatmap){hmPanel.src='data:image/jpeg;base64,'+d.cum_heatmap;hmTitle.textContent='Cumulative Heatmap (HOT)';}
  else if(d.frame_heatmap){hmPanel.src='data:image/jpeg;base64,'+d.frame_heatmap;hmTitle.textContent='Frame Heatmap (JET)';}
}
const blinkDot=document.getElementById('blinkDot'),blinkLbl=document.getElementById('blinker-label');
function setLive(s){blinkDot.className='blinker-dot '+s;blinkLbl.className=s;blinkLbl.textContent={live:'VIDEO PROCESSING',stopped:'STOPPED',connecting:'CONNECTING'}[s]||s;}
function setBnMode(m){fetch(`/control/bn_mode/${m}`);document.getElementById('togCurr').classList.toggle('active-bn',m==='current');document.getElementById('togPred').classList.toggle('active-bn',m==='predicted');}
function setHmView(m){currentHmView=m;fetch(`/control/hm_view/${m}`);document.getElementById('togFrame').classList.toggle('active-hm',m==='frame');document.getElementById('togCum').classList.toggle('active-hm',m==='cumulative');}
const logEl=document.getElementById('log');let lines=[];
function log(msg,cls='lm'){const ts=new Date().toTimeString().slice(0,8);lines.push(`<span class="lt">[${ts}]</span> <span class="${cls}">${msg}</span>`);if(lines.length>80)lines.shift();logEl.innerHTML=lines.slice(-12).join('<br>');logEl.scrollTop=logEl.scrollHeight;}
const fpsEl=document.getElementById('fpsEl'),feedEl=document.getElementById('feed'),nosig=document.getElementById('nosig'),cntEl=document.getElementById('cnt');
let lastCnt=-1,lastBns=0,ws;
function connect(){
  setLive('connecting');ws=new WebSocket(`ws://${location.host}/ws`);
  ws.onopen=()=>{setLive('live');log('Stream connected · PETS2009 ALL VIEWS','lg')};
  ws.onmessage=e=>{
    const d=JSON.parse(e.data);
    feedEl.src='data:image/jpeg;base64,'+d.frame;nosig.style.display='none';
    cntEl.textContent=d.count??0;fpsEl.textContent=(d.fps??0).toFixed(1)+' FPS';
    if(d.temporal&&d.temporal.length>1){tcData=d.temporal;drawChart();}
    document.getElementById('pmov').textContent=d.mov_moving??0;
    document.getElementById('pslow').textContent=d.mov_slow??0;
    document.getElementById('pstand').textContent=d.mov_standing??0;
    document.getElementById('pbn').textContent=(d.bottlenecks??[]).length;
    document.getElementById('pstat').textContent=(d.max_stationary??0)+'s';
    document.getElementById('p3dPts').textContent=d.scene_pts_count??0;
    document.getElementById('p3dPpl').textContent=(d.people_3d??[]).length;
    // Enhanced mini-map uses people_3d which now includes speed+cls+trail
    draw3dMap(d.people_3d||[]);
    updGrid(d.grid,d.bottlenecks,d.bn_mode);
    updHeatmap(d);updInsights(d.insights,d.max_stationary??0);updTurnaround(d.turnarounds);
    const cnt=d.count??0,bnLen=(d.bottlenecks??[]).length;
    if(lastCnt>=0&&Math.abs(cnt-lastCnt)>=5)log(cnt>lastCnt?`▲ Crowd → ${cnt}`:`▼ Crowd → ${cnt}`);
    if(bnLen>lastBns&&bnLen>0)log(`⚠ ${bnLen} bottleneck(s)`,'lw');
    lastCnt=cnt;lastBns=bnLen;
  };
  ws.onerror=()=>{setLive('stopped');log('WebSocket error','lw')};
  ws.onclose=()=>{setLive('stopped');log('Reconnecting…','lw');setTimeout(connect,2000)};
}
log('CrowdVision PETS2009 · All Views · 3D');connect();
window.addEventListener('resize',drawChart);
</script></body></html>
"""


# ══════════════════════════════════════════════════════════════════════════════
if __name__ == "__main__":
    t = threading.Thread(target=camera_loop, args=(SOURCE,), daemon=True)
    t.start()
    print("[CrowdVision3D] Dashboard   → http://localhost:5000")
    print("[CrowdVision3D] 3D Viewer   → http://localhost:5000/3d")
    print("[CrowdVision3D] Camera API  → http://localhost:5000/api/cameras")
    print("[CrowdVision3D] Crowd Live  → http://localhost:5000/api/crowd_live")
    print("[CrowdVision3D] Scene API   → http://localhost:5000/api/scene3d")
    app.run(host="0.0.0.0", port=5000, debug=False)