"""Gallery step: framing + a lighter splat for one reconstructed scene.
Reads RUN/transforms.json (sfm_sparse.py) and SPLAT/snaps/iter_07000.splat (train_real.py); writes OUT/scene.splat
with at most MAXG Gaussians (most opaque first, oversized floaters dropped) and OUT/meta.json: cameras, a similarity
that puts the scene's up on +y and its focus at the origin at a common size, and a start view at a capture camera.
usage: python gallery_meta.py RUN SPLAT OUT [MAXG=300000]"""
import json, math, os, sys
import numpy as np
RUN, SPLAT, OUT = sys.argv[1:4]; MAXG = int(sys.argv[4]) if len(sys.argv) > 4 else 300000
os.makedirs(OUT, exist_ok=True)
T = json.load(open(f"{RUN}/transforms.json"))
C = [np.array(f["c2w_cv"], float) for f in T["train"]]
# focus: least-squares point closest to every optical axis; scale: median camera distance to it
A = np.zeros((3, 3)); b = np.zeros(3)
for M in C:
    o, d = M[:3, 3], M[:3, 2] / np.linalg.norm(M[:3, 2]); P = np.eye(3) - np.outer(d, d); A += P; b += P @ o
f = np.linalg.solve(A, b); rad = float(np.median([np.linalg.norm(M[:3, 3] - f) for M in C]))
# up: mean of the cameras' up vectors (OpenCV y points down in the image)
u = -np.mean([M[:3, 1] for M in C], 0); u /= np.linalg.norm(u)
y = np.array([0, 1.0, 0]); v = np.cross(u, y); s_, c_ = np.linalg.norm(v), u @ y
R = np.eye(3) if s_ < 1e-8 else np.eye(3) + (K := np.array([[0, -v[2], v[1]], [v[2], 0, -v[0]], [-v[1], v[0], 0]])) + K @ K * ((1 - c_) / s_ ** 2)
sc = 3.0 / rad                                            # every scene: cameras about 3 units from the focus
Wm = np.eye(4); Wm[:3, :3] = sc * R; Wm[:3, 3] = -sc * R @ f
k = len(C) // 2; start = (Wm @ np.append(C[k][:3, 3], 1))[:3]
# lighter splat
rec = np.frombuffer(open(f"{SPLAT}/snaps/iter_07000.splat", "rb").read(), dtype=[("p", "<f4", 3), ("s", "<f4", 3), ("c", "u1", 4), ("q", "u1", 4)])
keep = rec["s"].max(1) < 0.25 * rad                       # very large Gaussians are almost always floaters
keep &= np.linalg.norm(rec["p"] - f, axis=1) < 6 * rad    # and so is anything far outside the capture
r2 = rec[keep]; order = np.argsort(-r2["c"][:, 3].astype(np.int32), kind="stable")[:MAXG]
open(f"{OUT}/scene.splat", "wb").write(r2[order].tobytes())
fx = T["fl_x"]; hfov = math.degrees(2 * math.atan(T["w"] / (2 * fx)))
summ = json.load(open(f"{SPLAT}/train_summary.json"))
meta = dict(c2w=[list(map(float, M.flatten())) for M in C], world=list(map(float, Wm.flatten())), start=list(map(float, start)),
            hfov_deg=round(hfov, 2), aspect=round(T["w"] / T["h"], 4), frustum_depth=round(0.07 * rad, 5),
            photos=len(C), photos_total=T["photos_total"], sfm_points=T["sfm_points"], gaussians=int(len(order)),
            gaussians_trained=int(summ["gaussians"]), heldout_psnr=summ["heldout_psnr"], train_seconds=summ.get("seconds"),
            mb=round(os.path.getsize(f"{OUT}/scene.splat") / 1e6, 1))
json.dump(meta, open(f"{OUT}/meta.json", "w"))
print(OUT, {k: meta[k] for k in ("photos", "gaussians", "gaussians_trained", "heldout_psnr", "train_seconds", "mb")})
