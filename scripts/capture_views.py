"""Gaussian-splatting demo, step 1 (capture): render N posed views of one of our reconstructed scenes in Blender.
This stands in for a phone capture: the camera poses are exact, so no COLMAP / Record3D step is needed.
Scene: the PhysCoE reconstruction of physics_iq_02 (domino row + turntable with skewer), frame 0, its measured colours/light.
Writes OUT/images/v###.png and OUT/transforms.json (nerfstudio format, camera-to-world in OpenGL convention).
usage: blender -b -t 4 -P capture_views.py -- WORLD SOLUTION_DIR OUT [N=120] [W=800] [H=450]"""
import bpy, sys, os, json, math
import numpy as np, mathutils

argv = sys.argv[sys.argv.index("--") + 1:]
WORLD, SOL, OUT = argv[0], argv[1], argv[2]
N = int(argv[3]) if len(argv) > 3 else 120
W = int(argv[4]) if len(argv) > 4 else 800
H = int(argv[5]) if len(argv) > 5 else 450
sys.path.insert(0, SOL)
from appearance import COLORS, LIGHT, ROUGH
try:
    from appearance import SPEC
except ImportError:
    SPEC = {}


def srgb2lin(c):
    c = np.asarray(c, float) / 255.0
    return tuple(np.where(c <= 0.04045, c / 12.92, ((c + 0.055) / 1.055) ** 2.4))


for o in list(bpy.data.objects):
    bpy.data.objects.remove(o)
sc = bpy.context.scene
sc.render.resolution_x, sc.render.resolution_y, sc.render.resolution_percentage = W, H, 100
names = {1: "table", 2: "wall", 3: "turntable", 4: "stick", 5: "yellow", 6: "red", 7: "pink", 8: "green", 9: "blue", 10: "purple"}
for i, n in names.items():
    z = np.load(os.path.join(WORLD, "meshes", f"{i}.npz"))
    me = bpy.data.meshes.new(n); me.from_pydata(z["vertices_0000"].tolist(), [], z["faces_0000"].tolist()); me.update()
    ob = bpy.data.objects.new(n, me); sc.collection.objects.link(ob)
    mat = bpy.data.materials.new(n); mat.use_nodes = True
    b = mat.node_tree.nodes["Principled BSDF"]
    b.inputs["Base Color"].default_value = (*srgb2lin(COLORS[n]), 1)
    b.inputs["Roughness"].default_value = ROUGH.get(n, 0.6)
    b.inputs["Specular IOR Level"].default_value = SPEC.get(n, 0.5)
    me.materials.append(mat)
wd = bpy.data.worlds.new("w"); sc.world = wd; wd.use_nodes = True
bg = wd.node_tree.nodes["Background"]
bg.inputs["Color"].default_value = (*LIGHT["ambient_color"], 1); bg.inputs["Strength"].default_value = LIGHT["ambient"]
ld = bpy.data.lights.new("key", "AREA"); ld.energy = LIGHT["key_energy"]; ld.size = LIGHT["key_size"]; ld.color = LIGHT["key_color"]
lo = bpy.data.objects.new("key", ld); sc.collection.objects.link(lo); lo.location = LIGHT["key_pos"]
lo.rotation_euler = (mathutils.Vector(LIGHT["key_target"]) - mathutils.Vector(LIGHT["key_pos"])).to_track_quat("-Z", "Y").to_euler()

sc.render.engine = "CYCLES"
pr = bpy.context.preferences.addons["cycles"].preferences
pr.compute_device_type = "OPTIX"; pr.get_devices()
for dv in pr.devices:
    dv.use = dv.type == "OPTIX"
sc.cycles.device = "GPU"; sc.cycles.samples = int(os.environ.get("SAMPLES", 64))
sc.cycles.use_denoising = True; sc.cycles.denoising_use_gpu = True
sc.view_settings.view_transform = "Standard"; sc.view_settings.look = "None"
sc.render.image_settings.file_format = "PNG"; sc.render.image_settings.color_mode = "RGB"

# cameras: a front hemisphere around the domino row (the wall is behind it), looking at its centre
target = mathutils.Vector((0.05, 0.50, 0.035))
hfov = math.radians(55.0)
cd = bpy.data.cameras.new("cam"); cd.sensor_fit = "HORIZONTAL"; cd.sensor_width = 36.0
cd.lens = 18.0 / math.tan(hfov / 2); cd.clip_start = 0.01; cd.clip_end = 10
co = bpy.data.objects.new("cam", cd); sc.collection.objects.link(co); sc.camera = co
fx = (W / 2) / math.tan(hfov / 2)
rng = np.random.default_rng(0)
frames = []
os.makedirs(os.path.join(OUT, "images"), exist_ok=True)
for k in range(N):
    az = math.radians(-75 + 150 * ((k * 0.618034) % 1.0))           # spread over -75..75 deg around the front
    el = math.radians(12 + 50 * ((k * 0.381966 + 0.5) % 1.0))         # 12..62 deg up
    r = 0.42 + 0.30 * rng.random()
    pos = target + mathutils.Vector((r * math.cos(el) * math.sin(az), -r * math.cos(el) * math.cos(az), r * math.sin(el)))
    co.location = pos
    co.rotation_euler = (target - pos).to_track_quat("-Z", "Y").to_euler()
    bpy.context.view_layer.update()
    fn = f"images/v{k:03d}.png"
    sc.render.filepath = os.path.join(OUT, fn)
    bpy.ops.render.render(write_still=True)
    frames.append({"file_path": fn, "transform_matrix": [list(row) for row in co.matrix_world]})
json.dump({"camera_model": "OPENCV", "fl_x": fx, "fl_y": fx, "cx": W / 2, "cy": H / 2, "w": W, "h": H,
           "frames": frames}, open(os.path.join(OUT, "transforms.json"), "w"), indent=1)
print("CAPTURED", N)
