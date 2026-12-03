"""Gaussian-splatting demo, step 2 (train): fit a 3D Gaussian splat to the captured views with gsplat
(the rasteriser nerfstudio's Splatfacto uses), then export a standard 3DGS .ply that Spark, SuperSplat or
Blender can open. Every 8th view is held out to report PSNR on views the model never saw.
usage: python train_splat.py CAPTURE_DIR WORLD_DIR OUT_DIR [iters=7000]"""
import json, math, os, sys, time
import numpy as np, torch, torch.nn.functional as Fn
from PIL import Image
from gsplat import rasterization
from gsplat.strategy import DefaultStrategy

CAP, WORLD, OUT = sys.argv[1], sys.argv[2], sys.argv[3]
ITERS = int(sys.argv[4]) if len(sys.argv) > 4 else 7000
dev = "cuda"; torch.manual_seed(0); os.makedirs(OUT, exist_ok=True)

# ---- data: images + cameras (nerfstudio transforms.json, OpenGL camera-to-world -> OpenCV world-to-camera)
T = json.load(open(f"{CAP}/transforms.json"))
W, H = T["w"], T["h"]
K = torch.tensor([[T["fl_x"], 0, T["cx"]], [0, T["fl_y"], T["cy"]], [0, 0, 1]], dtype=torch.float32, device=dev)
imgs, views = [], []
flip = np.diag([1, -1, -1, 1]).astype(np.float32)
for f in T["frames"]:
    imgs.append(torch.from_numpy(np.asarray(Image.open(f"{CAP}/{f['file_path']}").convert("RGB"), np.float32) / 255.0))
    c2w = np.asarray(f["transform_matrix"], np.float32) @ flip
    views.append(torch.from_numpy(np.linalg.inv(c2w)))
imgs = torch.stack(imgs).to(dev); views = torch.stack(views).to(dev)
test = list(range(0, len(imgs), 8)); train = [i for i in range(len(imgs)) if i not in test]

# ---- initial points: sampled on the scene's meshes (a capture would use the COLMAP / SfM points instead)
pts = []
for i in range(1, 11):
    z = np.load(f"{WORLD}/meshes/{i}.npz"); V, F = z["vertices_0000"], z["faces_0000"]
    a, b, c = V[F[:, 0]], V[F[:, 1]], V[F[:, 2]]
    area = 0.5 * np.linalg.norm(np.cross(b - a, c - a), axis=1)
    n = max(200, int(60000 * area.sum() / 2.5))
    idx = np.random.default_rng(i).choice(len(F), n, p=area / area.sum())
    u, v = np.random.default_rng(i + 99).random((2, n))
    m = u + v > 1; u[m], v[m] = 1 - u[m], 1 - v[m]
    pts.append(a[idx] + u[:, None] * (b - a)[idx] + v[:, None] * (c - a)[idx])
P = torch.tensor(np.concatenate(pts), dtype=torch.float32, device=dev)
N0 = len(P)
d = torch.cdist(P[:2048], P).topk(4, largest=False).values[:, 1:].mean().item()
params = torch.nn.ParameterDict({
    "means": torch.nn.Parameter(P),
    "scales": torch.nn.Parameter(torch.full((N0, 3), math.log(max(d, 1e-3)), device=dev)),
    "quats": torch.nn.Parameter(Fn.normalize(torch.randn(N0, 4, device=dev), dim=-1)),
    "opacities": torch.nn.Parameter(torch.logit(torch.full((N0,), 0.1, device=dev))),
    "colors": torch.nn.Parameter(torch.full((N0, 3), 0.0, device=dev)),       # RGB in logit space (SH degree 0)
})
lrs = {"means": 1.6e-4 * 1.5, "scales": 5e-3, "quats": 1e-3, "opacities": 5e-2, "colors": 2.5e-3 * 4}
opts = {k: torch.optim.Adam([params[k]], lr=lrs[k], eps=1e-15) for k in params}
strategy = DefaultStrategy(refine_stop_iter=int(ITERS * 0.6), reset_every=3000, verbose=False)
strategy.check_sanity(params, opts)
state = strategy.initialize_state(scene_scale=1.0)
sched = torch.optim.lr_scheduler.ExponentialLR(opts["means"], gamma=0.01 ** (1.0 / ITERS))


def render(vi):
    c, a, info = rasterization(params["means"], Fn.normalize(params["quats"], dim=-1), torch.exp(params["scales"]),
                               torch.sigmoid(params["opacities"]), torch.sigmoid(params["colors"]),
                               views[vi][None], K[None], W, H, packed=False, absgrad=False)
    return c[0].clamp(0, 1), info


def ssim(x, y):
    x, y = x.permute(2, 0, 1)[None], y.permute(2, 0, 1)[None]
    w = torch.ones(3, 1, 7, 7, device=dev) / 49
    mx, my = Fn.conv2d(x, w, groups=3), Fn.conv2d(y, w, groups=3)
    sx = Fn.conv2d(x * x, w, groups=3) - mx ** 2; sy = Fn.conv2d(y * y, w, groups=3) - my ** 2; sxy = Fn.conv2d(x * y, w, groups=3) - mx * my
    c1, c2 = 0.01 ** 2, 0.03 ** 2
    return (((2 * mx * my + c1) * (2 * sxy + c2)) / ((mx ** 2 + my ** 2 + c1) * (sx + sy + c2))).mean()


def psnr_on(ids):
    with torch.no_grad():
        return float(np.mean([(-10 * torch.log10(((render(i)[0] - imgs[i]) ** 2).mean())).item() for i in ids]))


SNAPS = [int(x) for x in os.environ.get("SNAPS", "").split(",") if x]


def save_splat(path):
    with torch.no_grad():
        keep = torch.sigmoid(params["opacities"]) > 0.02
        m = params["means"][keep].cpu().numpy().astype(np.float32); s = torch.exp(params["scales"][keep]).cpu().numpy().astype(np.float32)
        rgba = np.concatenate([torch.sigmoid(params["colors"][keep]).cpu().numpy(), torch.sigmoid(params["opacities"][keep]).cpu().numpy()[:, None]], 1)
        q = Fn.normalize(params["quats"][keep], dim=-1).cpu().numpy()          # gsplat quats are wxyz
        rec = np.zeros(len(m), dtype=[("p", "<f4", 3), ("s", "<f4", 3), ("c", "u1", 4), ("q", "u1", 4)])
        rec["p"], rec["s"] = m, s
        rec["c"] = np.clip(rgba * 255, 0, 255).astype(np.uint8); rec["q"] = np.clip(q * 128 + 128, 0, 255).astype(np.uint8)
        open(path, "wb").write(rec.tobytes())
        return int(len(m))


snap_log = []
os.makedirs(f"{OUT}/snaps", exist_ok=True)
t0 = time.time(); log = []
for it in range(ITERS):
    if it in SNAPS:
        snap_log.append(dict(iter=it, gaussians=save_splat(f"{OUT}/snaps/iter_{it:05d}.splat"), heldout_psnr=round(psnr_on(test), 2)))
        print("snap", snap_log[-1], flush=True)
    vi = train[np.random.randint(len(train))]
    out, info = render(vi)
    strategy.step_pre_backward(params, opts, state, it, info)
    loss = 0.8 * (out - imgs[vi]).abs().mean() + 0.2 * (1 - ssim(out, imgs[vi]))
    loss.backward()
    for o in opts.values():
        o.step(); o.zero_grad(set_to_none=True)
    sched.step()
    strategy.step_post_backward(params, opts, state, it, info, packed=False)
    if it % 1000 == 0 or it == ITERS - 1:
        rec = dict(iter=it, gaussians=len(params["means"]), loss=round(loss.item(), 4), seconds=round(time.time() - t0, 1))
        log.append(rec); print(rec, flush=True)

snap_log.append(dict(iter=ITERS, gaussians=save_splat(f"{OUT}/snaps/iter_{ITERS:05d}.splat"), heldout_psnr=round(psnr_on(test), 2)))
res = dict(snaps=snap_log, iters=ITERS, gaussians=len(params["means"]), train_psnr=round(psnr_on(train[::4]), 2),
           heldout_psnr=round(psnr_on(test), 2), heldout_views=len(test), seconds=round(time.time() - t0, 1), log=log)
print(res, flush=True)
json.dump(res, open(f"{OUT}/train_summary.json", "w"), indent=1)
with torch.no_grad():                                        # held-out view comparison image: ground truth | splat
    row = [torch.cat([imgs[i], render(i)[0]], 1) for i in test[:4]]
    Image.fromarray((torch.cat(row, 0).cpu().numpy() * 255).astype(np.uint8)).save(f"{OUT}/heldout_gt_vs_splat.jpg", quality=90)

# ---- export: standard 3DGS .ply (SH degree 0), readable by Spark, SuperSplat, Blender, three.js
with torch.no_grad():
    keep = torch.sigmoid(params["opacities"]) > 0.02
    m = params["means"][keep].cpu().numpy(); s = params["scales"][keep].cpu().numpy()
    q = Fn.normalize(params["quats"][keep], dim=-1).cpu().numpy(); o = params["opacities"][keep].cpu().numpy()
    rgb = torch.sigmoid(params["colors"][keep]).cpu().numpy()
    dc = (rgb - 0.5) / 0.28209479177387814                   # RGB -> SH DC coefficient
n = len(m)
props = ["x", "y", "z", "nx", "ny", "nz", "f_dc_0", "f_dc_1", "f_dc_2", "opacity", "scale_0", "scale_1", "scale_2", "rot_0", "rot_1", "rot_2", "rot_3"]
arr = np.concatenate([m, np.zeros((n, 3)), dc, o[:, None], s, q], 1).astype(np.float32)
with open(f"{OUT}/scene.ply", "wb") as fh:
    fh.write(("ply\nformat binary_little_endian 1.0\nelement vertex %d\n" % n + "".join(f"property float {p}\n" for p in props) + "end_header\n").encode())
    fh.write(arr.tobytes())
print("EXPORTED", n, "gaussians", round(os.path.getsize(f"{OUT}/scene.ply") / 1e6, 1), "MB")
