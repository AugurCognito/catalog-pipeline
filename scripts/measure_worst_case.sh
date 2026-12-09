#!/usr/bin/env bash
# Run in the repository root after generating and verifying data/degraded/*.pdf.
set -euo pipefail
export HF_HUB_DISABLE_XET=1 HF_HUB_OFFLINE=1 OMP_THREAD_LIMIT=1
export LD_LIBRARY_PATH="$HOME/.local/lib/nvidia-host${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
python=${PYTHON:-.venv/bin/python}
log=${RUN_DIR:-runs/worst-case}
out=${OUT_DIR:-output/worst-case}
source_pdf='data/Auburn Catalog 2022-2023.pdf'
mkdir -p "$log" "$out"
"$python" -m catalog_pipeline.worst_case manifest --out "$log/manifest.json"
pages=$("$python" -c 'import json,sys; print(json.load(open(sys.argv[1]))["classifier_page_spec"])' "$log/manifest.json")
run_one() {
    local name=$1 pdf=$2 status=0
    local -a extra=()
    if [[ $name == scan-* ]]; then
        extra+=(--ocr-backend tesseract --ocr-workers "${OCR_WORKERS:-2}")
    fi
    "$python" -m catalog_pipeline.measure --metrics "$log/$name-resources.json" -- \
        "$python" -u -m catalog_pipeline run "$pdf" --structure auto --classifier laya --device cuda \
        --classifier-pages "$pages" --classifier-lock "$log/cuda.lock" "${extra[@]}" --out "$out/$name" \
        > "$log/$name.log" 2>&1 || status=$?
    if (( status == 0 )); then
        "$python" -m catalog_pipeline.evaluate score "$out/$name" > "$log/$name-gold.json" || status=$?
    fi
    echo "$status" > "$log/$name.exit"
    return "$status"
}
pids=()
run_one tagged "$source_pdf" & pids+=("$!")
run_one untagged data/degraded/untagged.pdf & pids+=("$!")
run_one scan-clean data/degraded/scan-clean.pdf & pids+=("$!")
run_one scan-bad data/degraded/scan-bad.pdf & pids+=("$!")
status=0
for pid in "${pids[@]}"; do wait "$pid" || status=1; done
exit "$status"
