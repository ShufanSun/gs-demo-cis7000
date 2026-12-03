"""Gaussian-splatting demo, step 3b (the video's motion): per-frame rigid pose of each moving piece (skewer, dominoes)
from the reconstruction's per-frame meshes (Kabsch fit to the frame-0 vertices). The viewer applies them to the splat
pieces, so the splat replays the reconstructed event. Writes OUT/motion.json: fps, frames, and per piece a list of
[px, py, pz, qx, qy, qz, qw] per frame (piece origin = its frame-0 box centre; z-up metres).
usage: python motion_export.py WORLD_DIR OUT_DIR"""
import json, sys
import numpy as np
WORLD, OUT = sys.argv[1:3]
names = {4: "stick", 5: "yellow", 6: "red", 7: "pink", 8: "green", 9: "blue", 10: "purple"}


def quat(R):
    t = np.trace(R)
    if t > 0:
        s = np.sqrt(t + 1) * 2; return [(R[2, 1] - R[1, 2]) / s, (R[0, 2] - R[2, 0]) / s, (R[1, 0] - R[0, 1]) / s, s / 4]
    i = int(np.argmax(np.diag(R))); j, k = (i + 1) % 3, (i + 2) % 3
    s = np.sqrt(1 + R[i, i] - R[j, j] - R[k, k]) * 2; q = [0, 0, 0, 0]
    q[i] = s / 4; q[j] = (R[j, i] + R[i, j]) / s; q[k] = (R[k, i] + R[i, k]) / s; q[3] = (R[k, j] - R[j, k]) / s
    return q


out = {"fps": 30, "frames": 240, "pieces": {}}
worst = {}
for i, n in names.items():
    z = np.load(f"{WORLD}/meshes/{i}.npz"); V0 = z["vertices_0000"].astype(np.float64); c0 = V0.mean(0)
    track = []; err = 0
    for f in range(240):
        V = z[f"vertices_{f:04d}"].astype(np.float64); c = V.mean(0)
        H = (V0 - c0).T @ (V - c); U, S, Vt = np.linalg.svd(H); D = np.diag([1, 1, np.sign(np.linalg.det(Vt.T @ U.T))])
        R = Vt.T @ D @ U.T                                   # V - c = R (V0 - c0)
        err = max(err, np.abs((V0 - c0) @ R.T + c - V).max())
        track.append([round(x, 5) for x in list(c) + quat(R)])
    out["pieces"][n] = track; worst[n] = round(err * 1000, 3)
json.dump(out, open(f"{OUT}/motion.json", "w"), separators=(",", ":"))
print("rigid-fit worst error (mm):", worst)
