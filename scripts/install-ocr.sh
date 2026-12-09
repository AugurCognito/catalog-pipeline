#!/usr/bin/env bash
# Run as bash scripts/install-ocr.sh in the worktree (or pass its absolute path).
# The existing project venv supplies CUDA 12 and cuDNN 9 from its torch wheels.
set -euo pipefail
cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.."
export HF_HUB_DISABLE_XET=1
"${OCR_PYTHON:-.venv/bin/python}" -m pip install --only-binary=:all: -r requirements-ocr.txt

weights=runs/ocr-models
mkdir -p "$weights"
base=https://www.modelscope.cn/models/RapidAI/RapidOCR/resolve/v3.10.0/onnx/PP-OCRv5
fetch_weight() {
    local task=$1 file=$2 digest=$3 destination="$weights/$2"
    if [[ -f "$destination" ]] && printf '%s  %s\n' "$digest" "$destination" | sha256sum --check --status; then
        return
    fi
    curl --fail --location --retry 1 --max-time 60 "$base/$task/$file" --output "$destination.part"
    printf '%s  %s\n' "$digest" "$destination.part" | sha256sum --check
    mv -- "$destination.part" "$destination"
}
fetch_weight det ch_PP-OCRv5_det_mobile.onnx 4d97c44a20d30a81aad087d6a396b08f786c4635742afc391f6621f5c6ae78ae
fetch_weight rec en_PP-OCRv5_rec_mobile.onnx c3461add59bb4323ecba96a492ab75e06dda42467c9e3d0c18db5d1d21924be8
printf 'RapidOCR installed. For CUDA export LD_LIBRARY_PATH="$HOME/.local/lib/nvidia-host${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"\n'
