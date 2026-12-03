# World Labs tools, hands-on (CIS 7000 tutorial demo)

Live: https://shufansun.github.io/gs-demo-cis7000/

- **Main page** (`index.html`): a DL3DV-benchmark scene (`0569e83f…`, the benchmark tttLRM evaluates on) rebuilt from 31 of its 307 photos,
  rendered with World Labs' **Spark**: replay of the optimization (7 stages), the 31 photo cameras as frustums, a fly-through of
  their path, and a live SplatEdit eraser. Below it: how to use Spark, Marble and Atlas (API + CLI), and how this splat was made.
- **Dominoes** (`dominoes/`): a splat whose pieces follow a reconstructed video (and Rapier physics).

## Pipeline (`scripts/`)

| step | script | result on the DL3DV scene |
|---|---|---|
| reconstruct | `sfm_sparse.py` (pycolmap 3.12.6) | every 10th photo (31); all registered; 4,366 SfM points |
| optimize | `train_real.py` via `run_train_real.sh` (gsplat 1.5.3) | 7,000 iterations, 37 s on an RTX 4090, 20.1 dB on 28 held-out frames, snapshots for the replay |
| view | `index.html` | Spark 2.4.0 + three.js 0.186.1 from jsDelivr |

DL3DV is gated on Hugging Face (request access first); the data under `data/` is our trained splat, not the dataset's photos
(no photos from the dataset are published here).

The viewers load `.spz` files converted from the scripts' `.splat` and `.ply` output with Spark 2.4.0's
`transcodeSpz` (SH degree 0, 12 fractional bits). Rendered side by side, each `.spz` matches its source to
40.8–51.1 dB PSNR, at about half the size of a `.splat` and a fifth of a `.ply`.
