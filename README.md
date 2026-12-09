# Catalog Pipeline

Read a born-digital or scanned US university catalog PDF and write the four stage-1 CSVs, evidence, and extraction QA. There is no LLM text generation and no API request from the CLI.

## Install and run

Python 3.12+; tested on 3.14. For CUDA, install a PyTorch wheel compatible with the host first. On the dev distrobox with the GTX 1650:

```bash
python -m venv .venv
.venv/bin/python -m pip install 'torch==2.11.0+cu128' --index-url https://download.pytorch.org/whl/cu128
.venv/bin/python -m pip install -e '.[dev,gliner2,laya,benchmark]'
export LD_LIBRARY_PATH="$HOME/.local/lib/nvidia-host${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
export HF_HUB_DISABLE_XET=1
.venv/bin/python -m catalog_pipeline run 'data/Auburn Catalog 2022-2023.pdf' \
  --classifier laya --device cuda --out output/auburn
```

Laya is the default classifier. It receives the prose without a prepended heading by default; `--laya-format legacy` reproduces the earlier heading-prefixed input. Use `--device cpu` with a CPU PyTorch wheel. The model is downloaded on first use. `--batch-size` defaults to 4, and `--threads` defaults to 4. CUDA requests fail rather than quietly using CPU. Use `--pages '28,46,52,601-608,1789-1791'` for a small run with physical, 1-based page numbers. `gliner2` and `laya` are local; `clef-replay` reads only the supplied fixture responses and explicitly reports blocks without a match. It is useful for smoke tests, **not** for labeling an entire new catalog.

Run `python -m pytest` from the checkout. Auburn end-to-end and gold tests require the local PDF and pilot templates; the hand-reviewed `gold.json` and its `sample.json` can be supplied with `CATALOG_GOLD`. To score full-run CSVs instead of generating a replay slice, set `CATALOG_GOLD_OUTPUT=output/auburn`. The `catalog_pipeline.evaluate` module also provides `benchmark --classifier ... --device ... --split dev` and `score output/auburn --gold /path/to/gold.json`. Do not tune on the held-out split.

## Untagged PDFs and scans

`--structure auto` (default) uses content on each page: usable tagged text → tags and bookmarks, usable untagged text → geometry, missing or garbled text → OCR and then the same geometry path. Force `--structure tags|layout|ocr` to diagnose a document. `report.json` lists the page number, selected route, reason and triage signals. OCR is only loaded when a page needs it, and an engine failure stops the run rather than changing engines silently.

Install `tesseract` and `tesseract-langpack-eng` in the dev distrobox for the default CPU OCR. `--ocr-workers N` enables CPU multiprocessing. `--ocr-checkpoint runs/scan.sqlite` saves page geometry as OCR finishes, so an interrupted run can resume with the same input and engine; cached page counts are reported separately. To compare the optional local PP-OCRv5 detector/recognizer, use `bash scripts/install-ocr.sh` and `--ocr-backend rapidocr --ocr-device cuda` (or `cpu`). `--device` controls the prose classifier independently. Both OCR engines provide text boxes; they do not supply a table or heading tree.

```bash
.venv/bin/python -m catalog_pipeline.degrade 'data/Auburn Catalog 2022-2023.pdf'
.venv/bin/python -m catalog_pipeline.worst_case ocr 'data/Auburn Catalog 2022-2023.pdf' \
  data/degraded/scan-{clean,bad}.pdf --backend tesseract --out runs/ocr-tesseract.json
bash scripts/measure_worst_case.sh
```

By default the benchmark script extracts all four PDFs fully, with Laya scoped to the same gold program/context pages (`--classifier-pages`); regular CLI runs classify all eligible prose. `SCAN_SCOPE=gold bash scripts/measure_worst_case.sh scan-clean scan-bad` uses the gold scan slice; `OCR_CHECKPOINT=1` enables a separate database for each scan. Use `RUN_DIR` and `OUT_DIR` to keep retries separate; `CLASSIFIER_DEVICE=cpu` explicitly selects CPU inference when CUDA is occupied. `--reuse-laya-output` can recover exact text-only labels from a completed run on the same PDF with the same model, threshold and pipeline version. Reused and newly classified blocks are counted separately. Logs, scores and sampled process-tree resource data go under `runs/worst-case/`. See `REPORT-worst-case.md` for the comparison and limits.

## Data contract

- `structure/` emits the same physical heading scopes and table cell records from tags or inferred geometry. The latter uses font metrics or OCR box height, position, repeated running matter, and aligned course/credit cells. Pages still empty after routing are reported.
- `courses/` compares a broad code-head census with the stricter, replaceable entry patterns. The official course section wins over a duplicate in a departmental listing. The census includes some line-wrapped course references; unmatched candidates are listed, not counted as courses.
- `programs/`, `university/`, and `classify/` label prose with one or more field labels and copy the source spans. Parent passages are classified once before inheritance. Document structure handles headings and table cells without local model inference on each cell.
- `requirements/` resolves references in scoped tagged or inferred rows and lists to extracted courses. Unresolved course mentions keep their raw item and page, with a blank course ID and an explicit resolution status. Repeated memberships, choice rows and footnotes retain their distinct item IDs. Credit totals are printed values only, not sums of the linked courses.
- Output uses the exact template headers, UTF-8 BOM and blank undocumented values. `evidence.csv` points to half-open Python character offsets into `blocks.jsonl`, which records extracted text (recognized text on OCR pages) and the heading path. `data_row` is a 1-based data-record index (excluding the header), so even table 04 memberships sharing a `requirement_item_id` join to one emitted row. Multi-span raw fields have separators between source spans; each span itself is copied, not paraphrased. Generated IDs and the file hash are local metadata, not PDF passages. `report.json` contains counts, warnings, timings, and measured memory and billing.

The Auburn pilot is a tagged CourseLeaf PDF. Multi-column prose, tag encodings other than ordinary page marked content, complicated alternatives, and untagged tables can still lose or misattribute text. See `REPORT.md` for measured coverage and failure cases.
