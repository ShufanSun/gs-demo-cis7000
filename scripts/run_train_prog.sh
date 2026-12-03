#!/bin/bash
# progressive variant: photos join one at a time, each stage timed
cd "$(dirname "$0")"
exec flock /tmp/aa_gpu.lock taskset -c 16-31 docker run --rm --gpus all --cpus 4 --memory 18g -e MAX_JOBS=4 -e TORCH_EXTENSIONS_DIR=/ext \
  -e TORCH_CUDA_ARCH_LIST=8.9 -e PATH=/pip/bin:/opt/venv/bin:/usr/local/nvidia/bin:/usr/local/cuda/bin:/usr/local/bin:/usr/bin:/bin -e PYTHONPATH=/pip -e PER_VIEW=${PER_VIEW:-240} -u $(id -u):$(id -g) -e HOME=/tmp \
  -v $HOME/.cache/gs_demo_pip2:/pip -v $HOME/.cache/gs_demo_torch_ext:/ext -v "$(dirname "$0")":/w -w /w 4dcb/agent-reason:dev \
  python3 train_progressive.py /w/dl3dv_run /w/dl3dv_prog
