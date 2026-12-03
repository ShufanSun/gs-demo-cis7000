"""Progressive variant of train_real.py: photos join the optimisation one at a time in capture order (2 at the start,
one more every PER_VIEW iterations). Times every stage (GPU-synchronised, excluding evaluation) and saves a .splat
snapshot + held-out PSNR at the view counts in SNAPK.  usage: python train_progressive.py CAP OUT"""
import json, math, os, sys, time
import numpy as np, torch, torch.nn.functional as Fn
from PIL import Image
from gsplat import rasterization
from gsplat.strategy import DefaultStrategy

CAP, OUT = sys.argv[1], sys.argv[2]
ITERS = int(sys.argv[3]) if len(sys.argv) > 3 else 7000
dev = "cuda"; torch.manual_seed(0); os.makedirs(OUT, exist_ok=True)

# ---- data: our sparse COLMAP reconstruction (sfm_sparse.py): train photos + held-out photos with aligned poses
T = json.load(open(f"{CAP}/transforms.json"))
W, H = T["w"], T["h"]
K = torch.tensor([[T["fl_x"], 0, T["cx"]], [0, T["fl_y"], T["cy"]], [0, 0, 1]], dtype=torch.float32, device=dev)
def load(frames):
    ims = [torch.from_numpy(np.asarray(Image.open(f["file_path"].replace("/w/", "/w/")).convert("RGB").resize((W, H)), np.float32) / 255.0) for f in frames]
    vs = [torch.from_numpy(np.linalg.inv(np.asarray(f["c2w_cv"], np.float32))) for f in frames]
    return torch.stack(ims).to(dev), torch.stack(vs).to(dev)
tr_imgs, tr_views = load(T["train"]); te_imgs, te_views = load(T["test"][::10])
imgs = torch.cat([tr_imgs, te_imgs]); views = torch.cat([tr_views, te_views])
train = list(range(len(tr_imgs))); test = list(range(len(tr_imgs), len(imgs)))
centres = torch.linalg.inv(tr_views)[:, :3, 3]; scene_scale = 1.1 * (centres - centres.mean(0)).norm(dim=1).max().item()
P_all = np.load(f"{CAP}/points.npy"); P = torch.tensor(P_all[:, :3], device=dev); C0 = torch.tensor(P_all[:, 3:], device=dev).clamp(0.02, 0.98)
N0 = len(P)
d = torch.cdist(P, P).topk(4, largest=False).values[:, 1:].mean(1).clamp(min=1e-4)
params = torch.nn.ParameterDict({
    "means": torch.nn.Parameter(P),
    "scales": torch.nn.Parameter(torch.log(d)[:, None].repeat(1, 3)),
    "quats": torch.nn.Parameter(Fn.normalize(torch.randn(N0, 4, device=dev), dim=-1)),
    "opacities": torch.nn.Parameter(torch.logit(torch.full((N0,), 0.1, device=dev))),
    "colors": torch.nn.Parameter(torch.logit(C0)),
})
print("train", len(train), "test", len(test), "points", N0, "scene_scale", round(scene_scale, 3), flush=True)
lrs = {"means": 1.6e-4 * scene_scale, "scales": 5e-3, "quats": 1e-3, "opacities": 5e-2, "colors": 2.5e-3 * 4}
opts = {k: torch.optim.Adam([params[k]], lr=lrs[k], eps=1e-15) for k in params}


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


PER = int(os.environ.get("PER_VIEW", 240)); K0 = 2; NV = len(train)
SNAPK = [int(x) for x in os.environ.get("SNAPK", "2,4,7,10,14,19,25,31").split(",")]
CAP_G = int(os.environ.get("SNAP_MAX", 250000))
ITERS = (NV - K0 + 1) * PER


def save_splat(path):
    with torch.no_grad():
        op = torch.sigmoid(params["opacities"]); keep = op > 0.02
        if keep.sum() > CAP_G: keep = op >= op.topk(CAP_G).values[-1]
        m = params["means"][keep].cpu().numpy().astype(np.float32); s = torch.exp(params["scales"][keep]).cpu().numpy().astype(np.float32)
        rgba = np.concatenate([torch.sigmoid(params["colors"][keep]).cpu().numpy(), op[keep].cpu().numpy()[:, None]], 1)
        q = Fn.normalize(params["quats"][keep], dim=-1).cpu().numpy()
        rec = np.zeros(len(m), dtype=[("p", "<f4", 3), ("s", "<f4", 3), ("c", "u1", 4), ("q", "u1", 4)])
        rec["p"], rec["s"] = m, s; rec["c"] = np.clip(rgba * 255, 0, 255).astype(np.uint8); rec["q"] = np.clip(q * 128 + 128, 0, 255).astype(np.uint8)
        open(path, "wb").write(rec.tobytes()); return int(len(m))


strategy = DefaultStrategy(refine_stop_iter=int(ITERS * 0.85), reset_every=3000, verbose=False, grow_grad2d=0.0002)
strategy.check_sanity(params, opts); state = strategy.initialize_state(scene_scale=scene_scale)
sched = torch.optim.lr_scheduler.ExponentialLR(opts["means"], gamma=0.01 ** (1.0 / ITERS))
os.makedirs(f"{OUT}/snaps", exist_ok=True)
stages, snap_log = [], []
torch.cuda.synchronize(); t0 = time.time(); it = 0; train_s = 0.0
for k in range(K0, NV + 1):
    ts = time.time()
    for j in range(PER):
        vi = k - 1 if np.random.rand() < 0.35 else np.random.randint(k)     # favour the photo that just joined
        out, info = render(vi)
        strategy.step_pre_backward(params, opts, state, it, info)
        loss = 0.8 * (out - imgs[vi]).abs().mean() + 0.2 * (1 - ssim(out, imgs[vi]))
        loss.backward()
        for o in opts.values():
            o.step(); o.zero_grad(set_to_none=True)
        sched.step(); strategy.step_post_backward(params, opts, state, it, info, packed=False); it += 1
    torch.cuda.synchronize(); dt = time.time() - ts; train_s += dt
    rec = dict(views=k, iter=it, stage_seconds=round(dt, 2), train_seconds=round(train_s, 2), gaussians=len(params["means"]))
    if k in SNAPK:
        rec["snap"] = f"views_{k:02d}.splat"; rec["snap_gaussians"] = save_splat(f"{OUT}/snaps/views_{k:02d}.splat")
        rec["heldout_psnr"] = round(psnr_on(test), 2); rec["seen_psnr"] = round(psnr_on(list(range(k))), 2)
        snap_log.append(rec)
    stages.append(rec); print(rec, flush=True)
res = dict(mode="progressive", per_view_iters=PER, views=NV, iters=it, train_seconds=round(train_s, 2), gaussians=len(params["means"]),
           heldout_psnr=snap_log[-1]["heldout_psnr"], heldout_views=len(test), stages=stages, snaps=snap_log)
json.dump(res, open(f"{OUT}/train_summary.json", "w"), indent=1)
print({k: v for k, v in res.items() if k not in ("stages", "snaps")}, flush=True)
raise SystemExit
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
