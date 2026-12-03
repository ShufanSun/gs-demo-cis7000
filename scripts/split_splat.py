"""Gaussian-splatting demo, step 3 (prepare for physics): cut the trained splat into a static part and one piece per
domino, using each domino's box from the reconstruction, so a physics engine can move each piece as a rigid body.
Writes OUT/static.ply, OUT/domino_<name>.ply (positions relative to the box centre) and OUT/bodies.json
(box centre, half extents, rotation quaternion xyzw, in the scene's z-up metres).
usage: python split_splat.py SPLAT_PLY WORLD_DIR OUT_DIR"""
import json, os, sys
import numpy as np

PLY, WORLD, OUT = sys.argv[1:4]
os.makedirs(OUT, exist_ok=True)
raw = open(PLY, "rb").read()
head, body = raw.split(b"end_header\n", 1)
lines = head.split(b"\n")
vline = next(k for k, l in enumerate(lines) if l.startswith(b"element vertex"))   # comment lines may come before it
plines = [l for l in lines if l.startswith(b"property")]
if any(l.split()[1] != b"float" for l in plines): sys.exit("split_splat.py reads PLY files whose properties are all float32")
props = [l.split()[-1].decode() for l in plines]
A = np.frombuffer(body, np.float32).reshape(-1, len(props)).copy()
xyz = A[:, :3]


def write(path, rows):
    out = lines.copy(); out[vline] = f"element vertex {len(rows)}".encode()
    with open(path, "wb") as fh:
        fh.write(b"\n".join(out) + b"end_header\n")
        fh.write(rows.astype(np.float32).tobytes())


def quat_xyzw(R):   # as in motion_export.py: valid for every rotation (the trace-only form divides by ~0 near 180 degrees)
    t = np.trace(R)
    if t > 0:
        s = np.sqrt(t + 1) * 2; return [(R[2, 1] - R[1, 2]) / s, (R[0, 2] - R[2, 0]) / s, (R[1, 0] - R[0, 1]) / s, s / 4]
    i = int(np.argmax(np.diag(R))); j, k = (i + 1) % 3, (i + 2) % 3
    s = np.sqrt(1 + R[i, i] - R[j, j] - R[k, k]) * 2; q = [0, 0, 0, 0]
    q[i] = s / 4; q[j] = (R[j, i] + R[i, j]) / s; q[k] = (R[k, i] + R[i, k]) / s; q[3] = (R[k, j] - R[j, k]) / s
    return q


names = {4: "stick", 5: "yellow", 6: "red", 7: "pink", 8: "green", 9: "blue", 10: "purple"}   # 4 = the skewer on the turntable (a control in the video)
taken = np.zeros(len(A), bool); bodies = []
for i, n in names.items():
    V = np.load(f"{WORLD}/meshes/{i}.npz")["vertices_0000"].astype(np.float64)
    c = V.mean(0)
    # box axes: z up, x/y from the footprint's principal directions
    xy = V[:, :2] - c[:2]
    ev, evec = np.linalg.eigh(xy.T @ xy)
    ax = np.zeros((3, 3)); ax[:2, 0] = evec[:, 1]; ax[:2, 1] = evec[:, 0]; ax[2, 2] = 1
    if np.linalg.det(ax) < 0: ax[:, 1] *= -1
    loc = (V - c) @ ax
    half = np.abs(loc).max(0)
    pl = (xyz - c) @ ax
    pad = np.array([0.002, 0.002, 0.0015]) if n == "stick" else half * np.array([0.25, 0.25, 0.08])
    sel = np.all(np.abs(pl) <= half + pad, axis=1) & (xyz[:, 2] > 0.003) & ~taken
    taken |= sel
    rows = A[sel].copy(); rows[:, :3] -= c
    write(f"{OUT}/domino_{n}.ply", rows)
    bodies.append(dict(name=n, center=c.tolist(), half=half.tolist(), quat=quat_xyzw(ax), gaussians=int(sel.sum()), dynamic=n != "stick"))
    print(n, int(sel.sum()), "gaussians, half", np.round(half, 4))
write(f"{OUT}/static.ply", A[~taken])
json.dump({"bodies": bodies, "static_gaussians": int((~taken).sum())}, open(f"{OUT}/bodies.json", "w"), indent=1)
print("static", int((~taken).sum()), "gaussians")
