# Gaussian splatting demo (CIS 7000 tutorial)

Live page: open `index.html` (GitHub Pages) or serve `web/` locally (`python -m http.server -d web 8000`).

A 3D Gaussian splat of one reconstructed scene (a domino row and a turntable with a skewer), shown in the browser
with World Labs' **Spark** on three.js. The skewer and dominoes are cut out of the splat as separate pieces:

- **Reconstructed motion** moves them along a reconstruction of the original video, frame by frame (240 frames).
- **Live physics** hands the dominoes to **Rapier** (WebAssembly) so you can push them or throw balls.

## Pipeline (`scripts/`)

| step | script | what it does |
|---|---|---|
| 1 capture | `capture_views.py` (Blender) | renders 120 posed views (800×450) with exact camera poses; stands in for a phone capture + COLMAP |
| 2 train | `train_splat.py` (gsplat 1.5.3) | 7,000 iterations, 186,386 Gaussians, 47.2 dB PSNR on 15 held-out views, ~23 s on an RTX 4090 |
| 3 cut | `split_splat.py` | selects each moving object's Gaussians by its box; the rest stays static |
| 3b motion | `motion_export.py` | per-frame rigid pose of each moving object from the reconstruction |
| 4 view | `web/index.html` | Spark 2.4.0 + three.js 0.186.1 + Rapier 0.17.3, all from jsDelivr |

With your own photos: run COLMAP (or `ns-process-data`) and train on its output instead of step 1.
The exported `.ply` is standard 3DGS (SH degree 0), so it also opens in SuperSplat, Blender 5.3 or three.js r186.
