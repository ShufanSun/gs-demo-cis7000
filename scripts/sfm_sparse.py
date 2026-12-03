"""Gaussian-splatting demo on real photos, step 1 (reconstruct): COLMAP structure-from-motion on a sparse subset.
Takes every STEP-th photo of a DL3DV scene, runs SIFT + exhaustive matching + incremental SfM (pycolmap) on only
those, and writes OUT/sparse/0 (cameras, images, points). Every other photo is held out for evaluation; their poses
come from DL3DV's own full COLMAP model, aligned to ours by a similarity transform fitted on the shared photos.
Writes OUT/transforms.json: train + test frames, camera-to-world (OpenCV), pinhole intrinsics, and the SfM points.
usage: python sfm_sparse.py SCENE_DIR(gaussian_splat) OUT_DIR [STEP=10]"""
import json, os, shutil, sys
import numpy as np, pycolmap

SCENE, OUT = sys.argv[1], sys.argv[2]
STEP = int(sys.argv[3]) if len(sys.argv) > 3 else 10
IMG = f"{SCENE}/images_4"
names = sorted(os.listdir(IMG))
train = names[::STEP]
os.makedirs(f"{OUT}/train_images", exist_ok=True)
for n in train:
    shutil.copy(f"{IMG}/{n}", f"{OUT}/train_images/{n}")
db = f"{OUT}/database.db"
if os.path.exists(db): os.remove(db)
opts = pycolmap.SiftExtractionOptions(); opts.max_num_features = 8192
pycolmap.extract_features(db, f"{OUT}/train_images", camera_mode=pycolmap.CameraMode.SINGLE, camera_model="PINHOLE", sift_options=opts)
pycolmap.match_exhaustive(db)
os.makedirs(f"{OUT}/sparse", exist_ok=True)
recs = pycolmap.incremental_mapping(db, f"{OUT}/train_images", f"{OUT}/sparse")
rec = max(recs.values(), key=lambda r: r.num_reg_images())
rec.write(f"{OUT}/sparse/0")
print("registered", rec.num_reg_images(), "of", len(train), "photos;", rec.num_points3D(), "points", flush=True)


def c2w_of(img):
    w2c = np.eye(4); w2c[:3, :4] = img.cam_from_world().matrix() if callable(getattr(img, "cam_from_world", None)) else img.cam_from_world.matrix()
    return np.linalg.inv(w2c)


ours = {img.name: c2w_of(img) for img in rec.images.values()}
cam = next(iter(rec.cameras.values()))
fx, fy, cx, cy = cam.params[:4]
ref = pycolmap.Reconstruction(f"{SCENE}/sparse/0")
refc2w = {img.name: c2w_of(img) for img in ref.images.values()}
rcam = next(iter(ref.cameras.values()))
sx = 960 / rcam.width                                   # DL3DV's model is at full resolution; our photos are images_4
# similarity (ref -> ours) from camera centres of the shared photos (Umeyama)
shared = [n for n in ours if n in refc2w]
A = np.array([refc2w[n][:3, 3] for n in shared]); Bp = np.array([ours[n][:3, 3] for n in shared])
ma, mb = A.mean(0), Bp.mean(0); Ac, Bc = A - ma, Bp - mb
U, S, Vt = np.linalg.svd(Bc.T @ Ac / len(A)); D = np.diag([1, 1, np.sign(np.linalg.det(U @ Vt))])
R = U @ D @ Vt; s = np.trace(np.diag(S) @ D) / Ac.var(0).sum(); t = mb - s * R @ ma
resid = np.linalg.norm((s * (R @ A.T)).T + t - Bp, axis=1)
print(f"alignment on {len(shared)} shared photos: scale {s:.3f}, centre residual median {np.median(resid):.4f} (scene units)", flush=True)
test = []
for n in names:
    if n in train or n not in refc2w: continue
    M = refc2w[n].copy(); M[:3, :3] = R @ M[:3, :3]; M[:3, 3] = s * R @ M[:3, 3] + t
    test.append({"file_path": f"{IMG}/{n}", "c2w_cv": M.tolist()})
pts = np.array([p.xyz for p in rec.points3D.values()]); col = np.array([p.color for p in rec.points3D.values()])
np.save(f"{OUT}/points.npy", np.concatenate([pts, col / 255.0], 1).astype(np.float32))
json.dump({"w": cam.width, "h": cam.height, "fl_x": fx, "fl_y": fy, "cx": cx, "cy": cy, "convention": "opencv",
           "train": [{"file_path": f"{OUT}/train_images/{n}", "c2w_cv": ours[n].tolist()} for n in sorted(ours)],
           "test": test, "sfm_points": int(len(pts)), "photos_total": len(names), "step": STEP,
           "align": {"shared": len(shared), "scale": float(s), "median_residual": float(np.median(resid))}},
          open(f"{OUT}/transforms.json", "w"), indent=1)
print("train", len(ours), "test", len(test), flush=True)
