# Brief 2: worst-case inputs (untagged PDFs and scans)

Read `BRIEF.md` and `REPORT.md` first: this continues that work in the same repository. The Auburn PDF is tagged and
has bookmarks, which made structure easy. Most of the 20,000 catalogs may not. Assume the worst and measure how the
pipeline degrades. Same working rules as BRIEF.md (signed commits, no remote, no paid or remote inference, long jobs in
the background with logs under `runs/`, GPU via `LD_LIBRARY_PATH=$HOME/.local/lib/nvidia-host`).

## 1. Make three degraded copies of Auburn (a script in the repo, deterministic, seeded)

- **untagged**: remove `/StructTreeRoot`, `/MarkInfo`, `/Outlines`, `/PageLabels` and marked-content tags (pikepdf).
  The text layer stays. Verify that PyMuPDF and pikepdf see no structure and no bookmarks.
- **scan-clean**: every page rendered to a 200 dpi RGB image, saved as an image-only PDF (no text layer).
- **scan-bad**: 150 dpi grayscale, JPEG quality ~60, random skew within ±1.5°, light Gaussian noise.
  Image-only PDF.

Rendering all 2,165 pages is fine. Keep the copies out of git (data/degraded/).

## 2. Make the pipeline route by what it finds, never by file name

Per document and per page: tags present → current path; text layer good but untagged → layout path; no or garbled
text layer → OCR path. Triage signals: characters per page, image area share, U+FFFD / `(cid:N)` / private-use glyphs.
Record the route per page in `report.json`. A user may force a route with `--structure auto|tags|layout|ocr`.

- **Layout path**: headings from font size, weight and position relative to the body-text mode (PyMuPDF `dict`
  spans), numbering patterns, and running headers/footers removed by repetition across pages. Build the same heading
  tree the tag path builds, and the same tables: detect requirement tables from aligned columns with
  course-code + title + credits rows (PyMuPDF `find_tables` or your own column clustering).
- **OCR path**: a local model on the GTX 1650 (4 GB). Prefer one that returns layout (blocks, reading order, tables,
  boxes), e.g. PaddleOCR-VL (0.9B) or PP-StructureV3; compare against a plain OCR baseline (Tesseract or docTR) on a
  sample of pages and choose by accuracy on dev pages and pages/second. Then feed OCR lines (with box height as a
  font-size proxy) into the layout path. Download weights with `HF_HUB_DISABLE_XET=1`.

## 3. Measure

Run all four inputs (tagged, untagged, scan-clean, scan-bad):

- tagged and untagged: the full 2,165 pages.
- scans: OCR is slow on this GPU, so measure pages/second on a sample first. If the full catalog would take more
  than ~3 hours per scan variant, run the pages holding the 10 gold programs and the 40 gold courses (plus each
  gold program's surrounding college and department pages and the course pages for their subjects), and extrapolate
  time and cost to the full catalog and to 20,000 catalogs. Say clearly which runs were full and which were slices.

For every variant report: per-page routes; course census vs parsed; course gold (code, title, credits min/max,
prerequisites); program rows found for the 10 gold programs; narrative gold (lenient and strict, dev and held-out
separately, never tune on held-out); requirement rows; character error rate of OCR text against the original text
layer on the sampled pages; time, peak RAM, peak VRAM.

The narrative classifier: keep Laya as the default, but first look at why it put `heading_or_title` on 2,495 of
2,871 prose blocks (input format, prepended headings, thresholds) and fix that on the dev split only. If it cannot be
fixed cheaply, say so and leave it; the goal of this brief is structure and text under bad inputs, not the
classifier.

## 4. Deliver

- Tests: unit tests for triage and the layout heading detector on synthetic fixtures; an end-to-end test on a small
  untagged slice and a small scanned slice.
- `REPORT-worst-case.md`: one table with a row per variant (tagged, untagged, scan-clean, scan-bad) and columns for
  the measures above, then what broke and why, and the cost and time projection per catalog and for 20,000
  catalogs on this GPU and on CPU only. Report failures as failures.
- When finished, print a short summary and the report path.
