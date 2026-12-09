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
selection() { "$python" -c 'import json,sys; print(json.load(open(sys.argv[1]))[sys.argv[2]])' "$log/manifest.json" "$1"; }
classifier_pages=$(selection classifier_page_spec)
case ${SCAN_SCOPE:-full} in
    full) scan_pages= ;;
    gold) scan_pages=$(selection page_spec) ;;
    *) echo 'SCAN_SCOPE must be full or gold' >&2; exit 2 ;;
esac
run_one() {
    local name=$1 pdf=$2 status=0
    local -a extra=()
    if [[ $name == scan-* ]]; then
        extra+=(--ocr-backend tesseract --ocr-workers "${OCR_WORKERS:-2}")
        if [[ -n $scan_pages ]]; then extra+=(--pages "$scan_pages"); fi
        if [[ ${OCR_CHECKPOINT:-0} == 1 ]]; then extra+=(--ocr-checkpoint "$log/$name-ocr.sqlite"); fi
    fi
    if [[ -n ${REUSE_LAYA_OUTPUT:-} ]]; then extra+=(--reuse-laya-output "$REUSE_LAYA_OUTPUT"); fi
    "$python" -m catalog_pipeline.measure --metrics "$log/$name-resources.json" -- \
        "$python" -u -m catalog_pipeline run "$pdf" --structure auto --classifier laya \
        --device "${CLASSIFIER_DEVICE:-cuda}" --threads "${CLASSIFIER_THREADS:-4}" \
        --classifier-pages "$classifier_pages" --classifier-lock "$log/classifier.lock" "${extra[@]}" --out "$out/$name" \
        > "$log/$name.log" 2>&1 || status=$?
    if (( status == 0 )); then
        "$python" -m catalog_pipeline.evaluate score "$out/$name" > "$log/$name-gold.json" || status=$?
    fi
    echo "$status" > "$log/$name.exit"
    return "$status"
}
if (( $# == 0 )); then set -- tagged untagged scan-clean scan-bad; fi
for name in "$@"; do
    case $name in
        tagged|untagged|scan-clean|scan-bad) ;;
        *) echo "Unknown input variant: $name" >&2; exit 2 ;;
    esac
done
pids=()
for name in "$@"; do
    pdf="data/degraded/$name.pdf"
    if [[ $name == tagged ]]; then pdf=$source_pdf; fi
    run_one "$name" "$pdf" & pids+=("$!")
done
status=0
for pid in "${pids[@]}"; do wait "$pid" || status=1; done
exit "$status"
