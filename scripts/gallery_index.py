"""Gallery index: site/gallery/data/scenes.json + a thumbnail per scene (middle training photo)."""
import json, os
from PIL import Image
NAMES = {"0569e83fdc": ("Greenhouse", "dl3dv_run"), "513e4ea2e8": ("Statue at a capitol", None), "71b2dc8a2a": ("Classroom", None),
         "ff59239865": ("Garden sculpture", None)}  # 669c36225b (coffee machines) dropped: COLMAP registered 22 of 40 photos, 15.9 dB
out = []
for s, (name, run) in NAMES.items():
    d = f"site/gallery/data/{s}"
    if not os.path.exists(f"{d}/meta.json"): continue
    run = run or f"gallery/{s}/run"
    T = json.load(open(f"{run}/transforms.json")); f = T["train"][len(T["train"]) // 2]["file_path"].replace("/w/", "./")
    Image.open(f).convert("RGB").resize((192, 108)).save(f"{d}/thumb.jpg", quality=85)
    out.append(dict(id=s, name=name, meta=json.load(open(f"{d}/meta.json"))))
json.dump(out, open("site/gallery/data/scenes.json", "w"))
print([o["name"] for o in out])
