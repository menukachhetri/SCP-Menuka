#!/bin/bash

set -euo pipefail

if [[ -n "${PBS_JOBID:-}" ]]; then
    echo "Run this one-time setup on the login node, not inside a PBS job."
    exit 2
fi

SCRIPT_DIR=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)
CGAN_PROJECT_DIR=$(cd "$SCRIPT_DIR/.." && pwd)
cd "$CGAN_PROJECT_DIR"

module purge
module add python/gcc/11.4.0/3.11.7
module add cuda/gcc/11.4.0/11.8.0

echo "Python module: $(command -v python3)"
python3 --version

if [[ ! -d .venv ]]; then
    python3 -m venv .venv
    echo "Created virtual environment: $CGAN_PROJECT_DIR/.venv"
else
    echo "Reusing virtual environment: $CGAN_PROJECT_DIR/.venv"
fi

source .venv/bin/activate
export PIP_CACHE_DIR="${SCRATCH:-$HOME}/.cache/pip"
export TORCH_HOME="${SCRATCH:-$HOME}/.cache/torch"
mkdir -p "$TORCH_HOME"

python -m pip install --upgrade pip setuptools wheel
python -m pip install \
    torch==2.7.1 \
    torchvision==0.22.1 \
    --index-url https://download.pytorch.org/whl/cu118
python -m pip install -r requirements.txt
python -m pip check
python -m scripts.cache_inception_weights

python - <<'PY'
import torch
import torchvision

print(f"PyTorch version: {torch.__version__}")
print(f"torchvision version: {torchvision.__version__}")
print(f"PyTorch CUDA build: {torch.version.cuda}")
print(f"CUDA visible on login node: {torch.cuda.is_available()}")
print("Environment setup completed successfully.")
PY

echo "CUDA is normally unavailable on the login node; verify it with the PBS GPU check."
