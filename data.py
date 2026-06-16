import os
import shutil

SRC_ROOT = "pets2009"
DST_ROOT = "project"
IMAGES_DIR = os.path.join(DST_ROOT, "images")

VIEWS = ["View_001","View_003","View_004","View_005","View_006","View_007","View_008"]

# Create folders
os.makedirs(IMAGES_DIR, exist_ok=True)

for view in VIEWS:
    src_folder = os.path.join(SRC_ROOT, view)

    # Pick first frame (you can change this if needed)
    src_image = os.path.join(src_folder, "frame_0000.jpg")

    if not os.path.exists(src_image):
        print(f"[!] Missing: {src_image}")
        continue

    dst_image = os.path.join(IMAGES_DIR, f"{view}.jpg")

    shutil.copy(src_image, dst_image)
    print(f"[+] Copied {view} → {dst_image}")

print("\n✅ Done. Your COLMAP structure is ready!")