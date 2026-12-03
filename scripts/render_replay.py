"""Pre-render the training replay as a video: every saved stage of dl3dv_replay rendered from one held-out camera,
crossfaded, with iteration / Gaussians / held-out PSNR burned in. Writes dl3dv_replay/frames/f_XXXX.png."""
import json, os, numpy as np, torch, torch.nn.functional as Fn
from PIL import Image, ImageDraw, ImageFont
from gsplat import rasterization
dev = "cuda"; T = json.load(open("/w/dl3dv_run/transforms.json")); W, H = T["w"], T["h"]
K = torch.tensor([[T["fl_x"], 0, T["cx"]], [0, T["fl_y"], T["cy"]], [0, 0, 1]], dtype=torch.float32, device=dev)
vm = torch.tensor(np.linalg.inv(np.array(T["test"][200]["c2w_cv"], np.float32)), device=dev)
S = json.load(open("/w/dl3dv_replay/train_summary.json"))["snaps"]
def render(p):
    r = np.frombuffer(open(p, "rb").read(), dtype=[("p", "<f4", 3), ("s", "<f4", 3), ("c", "u1", 4), ("q", "u1", 4)])
    t = lambda a: torch.tensor(np.ascontiguousarray(a), dtype=torch.float32, device=dev)
    with torch.no_grad():
        img = rasterization(t(r["p"]), Fn.normalize(t(r["q"]) - 128, dim=-1), t(r["s"]), t(r["c"][:, 3]) / 255, t(r["c"][:, :3]) / 255, vm[None], K[None], W, H, packed=False)[0][0].clamp(0, 1)
    return (img.cpu().numpy() * 255).astype(np.float32)
fp = next((f for f in ["/usr/share/fonts/truetype/dejavu/DejaVuSansMono.ttf", "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf"] if os.path.exists(f)), None)
font = ImageFont.truetype(fp, 22) if fp else ImageFont.load_default()
os.makedirs("/w/dl3dv_replay/frames", exist_ok=True); n = 0
def put(arr, s):
    global n
    im = Image.fromarray(arr.astype(np.uint8)); d = ImageDraw.Draw(im)
    txt = f"iter {s['iter']:,}  ·  {s['gaussians']:,} Gaussians  ·  {s['heldout_psnr']:.1f} dB held-out"
    w = d.textlength(txt, font=font); d.rounded_rectangle([14, H - 50, 34 + w, H - 14], 8, fill=(0, 0, 0)); d.text((24, H - 45), txt, fill=(255, 255, 255), font=font)
    im.save(f"/w/dl3dv_replay/frames/f_{n:04d}.png"); n += 1
prev = None
for s in S:
    cur = render(f"/w/dl3dv_replay/snaps/iter_{s['iter']:05d}.splat")
    if prev is not None:
        for k in range(1, 4): put(prev + (cur - prev) * k / 4, s)
    put(cur, s); prev = cur
for k in range(36): put(prev, S[-1])        # hold the result
print("frames", n)
