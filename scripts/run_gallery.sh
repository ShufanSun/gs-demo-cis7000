#!/bin/bash
# gallery: sparse COLMAP (CPU) -> gsplat (GPU, shared lock) -> framing + lighter splat, for each DL3DV scene id given
cd "$(dirname "$0")"
IMG=4dcb/agent-reason:dev
DOCK="docker run --rm --cpus 4 --memory 18g -e MAX_JOBS=4 -e OMP_NUM_THREADS=4 -e TORCH_EXTENSIONS_DIR=/ext -e TORCH_CUDA_ARCH_LIST=8.9 -e PATH=/pip/bin:/opt/venv/bin:/usr/local/nvidia/bin:/usr/local/cuda/bin:/usr/local/bin:/usr/bin:/bin -e PYTHONPATH=/pip -u $(id -u):$(id -g) -e HOME=/tmp -v $HOME/.cache/gs_demo_pip2:/pip -v $HOME/.cache/gs_demo_torch_ext:/ext -v $PWD:/w -w /w"
for id in "$@"; do
  s=${id:0:10}; echo "=== $s $(date +%T)"
  [ -f gallery/$s/run/transforms.json ] || taskset -c 16-31 $DOCK $IMG python3 sfm_sparse.py /w/dl3dv/$id/gaussian_splat /w/gallery/$s/run 10 || continue
  [ -f gallery/$s/splat/snaps/iter_07000.splat ] || flock /tmp/aa_gpu.lock taskset -c 16-31 $DOCK --gpus all $IMG python3 train_real.py /w/gallery/$s/run /w/gallery/$s/splat 7000 || continue
  python3 gallery_meta.py gallery/$s/run gallery/$s/splat site/gallery/data/$s
done
echo ALLDONE
