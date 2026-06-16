import os
import glob
import numpy as np
import cv2
import xml.etree.ElementTree as ET
import open3d as o3d
import itertools

PETS_ROOT = "pets2009"
VIEWS = ["View_001","View_003","View_004","View_005","View_006","View_007","View_008"]

# ---------------- CAMERA ----------------
class Camera:
    def __init__(self, xml):
        self.K = np.eye(3)
        self.R = np.eye(3)
        self.t = np.zeros((3,1))
        self.dist = np.zeros(5)
        self.load(xml)

    def load(self, path):
        root = ET.parse(path).getroot()
        cam = root if root.tag=="Camera" else root.find("Camera")

        intr = cam.find("Intrinsic")
        extr = cam.find("Extrinsic")

        f = float(intr.get("focal"))
        cx, cy = float(intr.get("cx")), float(intr.get("cy"))
        sx = float(intr.get("sx",1.0))

        dpx = dpy = 0.0065
        fx = f * sx / dpx
        fy = f / dpy

        self.K = np.array([[fx,0,cx],[0,fy,cy],[0,0,1]])

        tx,ty,tz = float(extr.get("tx")), float(extr.get("ty")), float(extr.get("tz"))
        rx,ry,rz = float(extr.get("rx")), float(extr.get("ry")), float(extr.get("rz"))

        self.R = self.euler(rx,ry,rz)
        self.t = np.array([[tx],[ty],[tz]]) * 1e-3

    def euler(self,rx,ry,rz):
        cx,sx = np.cos(rx), np.sin(rx)
        cy,sy = np.cos(ry), np.sin(ry)
        cz,sz = np.cos(rz), np.sin(rz)

        Rx = np.array([[1,0,0],[0,cx,-sx],[0,sx,cx]])
        Ry = np.array([[cy,0,sy],[0,1,0],[-sy,0,cy]])
        Rz = np.array([[cz,-sz,0],[sz,cz,0],[0,0,1]])
        return Rz @ Ry @ Rx


# ---------------- LOAD DATA ----------------
cams, imgs = {}, {}

for v in VIEWS:
    xml = os.path.join(PETS_ROOT, "calibration", f"{v}.xml")
    img = sorted(glob.glob(os.path.join(PETS_ROOT, v, "*.jpg")))[0]

    cams[v] = Camera(xml)
    imgs[v] = cv2.imread(img)

# ---------------- FEATURES ----------------
sift = cv2.SIFT_create(8000)
matcher = cv2.BFMatcher()

points_all = []
colors_all = []

# ---------------- MULTI-VIEW ----------------
pairs = list(itertools.combinations(VIEWS, 2))

for a,b in pairs:
    print(f"{a} ↔ {b}")

    img1 = imgs[a]
    img2 = imgs[b]

    cam1, cam2 = cams[a], cams[b]

    kp1, des1 = sift.detectAndCompute(cv2.cvtColor(img1,cv2.COLOR_BGR2GRAY),None)
    kp2, des2 = sift.detectAndCompute(cv2.cvtColor(img2,cv2.COLOR_BGR2GRAY),None)

    if des1 is None or des2 is None:
        continue

    matches = matcher.knnMatch(des1, des2, k=2)
    good = [m for m,n in matches if m.distance < 0.7*n.distance]

    if len(good) < 50:
        continue

    pts1 = np.float32([kp1[m.queryIdx].pt for m in good])
    pts2 = np.float32([kp2[m.trainIdx].pt for m in good])

    # RANSAC
    F, mask = cv2.findFundamentalMat(pts1, pts2, cv2.FM_RANSAC, 1.0)
    pts1 = pts1[mask.ravel()==1]
    pts2 = pts2[mask.ravel()==1]

    if len(pts1) < 30:
        continue

    # Normalize
    pts1_u = cv2.undistortPoints(pts1.reshape(-1,1,2), cam1.K, None)
    pts2_u = cv2.undistortPoints(pts2.reshape(-1,1,2), cam2.K, None)

    P1 = np.hstack([cam1.R, cam1.t])
    P2 = np.hstack([cam2.R, cam2.t])

    pts4d = cv2.triangulatePoints(P1, P2, pts1_u, pts2_u)
    pts3d = (pts4d[:3]/pts4d[3]).T

    valid = pts3d[:,2] > 0
    pts3d = pts3d[valid]
    pts1 = pts1[valid]

    for i,p in enumerate(pts3d):
        u,v = map(int, pts1[i])
        if 0<=u<img1.shape[1] and 0<=v<img1.shape[0]:
            b,g,r = img1[v,u]
            points_all.append(p)
            colors_all.append([r/255,g/255,b/255])

# ---------------- OPEN3D CLEANING ----------------
pcd = o3d.geometry.PointCloud()
pcd.points = o3d.utility.Vector3dVector(np.array(points_all))
pcd.colors = o3d.utility.Vector3dVector(np.array(colors_all))

print("Cleaning point cloud...")

pcd = pcd.voxel_down_sample(voxel_size=0.15)

pcd, ind = pcd.remove_statistical_outlier(nb_neighbors=20, std_ratio=2.0)

# ---------------- SAVE ----------------
o3d.io.write_point_cloud("open3d_map.ply", pcd)

print("Saved → open3d_map.ply")

# ---------------- VISUALIZE ----------------
o3d.visualization.draw_geometries([pcd])