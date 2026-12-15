#!/usr/bin/env bash
# One-time setup on the GPU machine. Safe to re-run.
#   WORK=~/introspection-lab ./setup.sh
set -euo pipefail

HERE="$(cd "$(dirname "$0")" && pwd)"
WORK="${WORK:-$HOME/introspection-lab}"
UPSTREAM=https://github.com/acsresearch/latent-introspection-code
PIN=5d4e56bcd79a476c609c84695b379d59eb22ddfe   # "NeurIPS paper code release"

command -v nvidia-smi >/dev/null || { echo "nvidia-smi not found: is the NVIDIA driver installed?"; exit 1; }
command -v uv >/dev/null || { echo "uv not found: install it from https://docs.astral.sh/uv/ and re-run"; exit 1; }
nvidia-smi --query-gpu=name,memory.total --format=csv,noheader

mkdir -p "$WORK"
if [ ! -d "$WORK/upstream/.git" ]; then
  git clone "$UPSTREAM" "$WORK/upstream"
fi
git -C "$WORK/upstream" fetch --quiet origin
git -C "$WORK/upstream" checkout --quiet "$PIN"

cd "$WORK/upstream"
uv sync --no-dev
uv pip install "bitsandbytes>=0.45"
cp "$HERE/matched.py" "$HERE/analyze.py" "$HERE/run.sh" .
chmod +x run.sh

.venv/bin/python - <<'PY'
import torch, bitsandbytes
assert torch.cuda.is_available(), "PyTorch cannot see the GPU"
print("torch", torch.__version__, "| bitsandbytes", bitsandbytes.__version__,
      "|", torch.cuda.get_device_name(0),
      f"{torch.cuda.get_device_properties(0).total_memory / 2**30:.0f} GiB")
PY

free_gb=$(df -BG --output=avail "${HF_HOME:-$HOME/.cache/huggingface}" 2>/dev/null | tail -1 | tr -dc 0-9 || echo 0)
echo "Free disk where model weights download: ${free_gb:-?} GB (the 32B model needs about 70 GB)"
echo "Ready. Next: cd $WORK/upstream && ./run.sh gate"
