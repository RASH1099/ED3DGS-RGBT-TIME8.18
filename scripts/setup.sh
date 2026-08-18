#!/usr/bin/env bash
set -euo pipefail

PYTHON=${PYTHON:-python}
CODE=$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)

"$PYTHON" -m pip install --upgrade pip setuptools wheel
"$PYTHON" -m pip install \
  torch==1.13.1+cu116 torchvision==0.14.1+cu116 torchaudio==0.13.1 \
  --extra-index-url https://download.pytorch.org/whl/cu116
"$PYTHON" -m pip install -r "$CODE/requirements.txt"
"$PYTHON" -m pip install --no-build-isolation -e "$CODE/third_party/simple-knn"
"$PYTHON" -m pip install --no-build-isolation -e "$CODE/third_party/diff-gaussian-rasterization"
"$PYTHON" -c "import diff_gaussian_rasterization, simple_knn, torch; print(torch.__version__, torch.version.cuda)"
