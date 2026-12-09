# Auburn 2022–2023: untagged PDFs and scans

## Scope and controls

The test uses the same Auburn Bulletin and physical page numbers as [the tagged baseline](REPORT.md). The three generated files are local, ignored by Git, and each has 2,165 pages. The untagged copy has no structure tree, mark info, outlines, page labels, or marked-content operators; its extracted text matches the source on every page. The clean copy contains only 200 dpi RGB raster pages. The bad copy contains only 150 dpi grayscale JPEG pages (quality 60, seed 0, uniform skew within ±1.5°, Gaussian noise with σ=3 on the 0–255 scale). Pikepdf and PyMuPDF both verified the outputs before publication. Logs: `runs/degrade-untagged.log` and `runs/degrade-scans.log`.

All four runs use `--structure auto`. OCR ran locally on CPU; Laya ran locally on the GTX 1650. The OCR speed test determines full versus sliced **structural** extraction. Laya was the bottleneck on the full baseline and the inferred layout creates more eligible prose. In these comparison runs, Laya is limited to a shared, prespecified 68-page gold program/context selection, **not** a full-catalog prose run. Heading discovery, course parsing, requirements, and evidence generation still see the entire extraction selection. The page selection gives the classifier access to known gold pages; it does not test discovering the right pages without that selection. The manifest also records the 221-page fallback OCR slice (10 programs with their surrounding college/department pages, 40 gold courses and their subject sections); the classifiers and extractors never read the gold values or source bookmarks from that manifest. See `runs/worst-case/manifest.json` and the `page_routes` arrays under `output/worst-case/*/report.json`.

Both initial full-scan runs were terminated with SIGTERM (exit 143) after about 78 minutes, before writing CSVs or a pipeline report. The bad scan had finished OCR and started Laya; the clean scan had logged 2,150 of 2,165 pages. There is no in-process traceback identifying the source of the signal. The failures are preserved under `runs/worst-case/full-scan-attempt/`. A full retry enabled per-page OCR checkpoints, and the gold slice was started separately as a contingency.

## Four measured runs

| Input | Pages and automatic routes | Course heads parsed / census (official; all) | Distinct courses | Gold course code, title, min, max, prereq. | Gold programs (dev; held-out) | Narrative dev L/S (n=41) | Narrative held-out L/S (n=55) | Requirement rows (resolved/unresolved/rules) | OCR CER | Wall (active), OCR pages/s | Peak RAM / VRAM (MiB) |
|---|---|---|---:|---|---|---:|---:|---|---:|---|---|
| tagged | 2,165 full: tags | 6,520/6,735; 18,735/19,534 | 6,521 | 40/40, 40/40, 40/40, 40/40, 11/11 | 4/4; 5/6 | 12/8 | 13/7 | 19,674 (13,838/227/5,609) | — (native 0%) | 12m 17s (7m 53s) | 3,336 / 2,670 |
| untagged | 2,165 full: layout | 6,520/6,735; 18,737/19,965 | 6,521 | 40/40, 40/40, 40/40, 40/40, 11/11 | 3/4; 5/6 | 6/4 | 10/5 | 16,993 (12,435/273/4,285) | — (native 0%) | 8m 11s | 3,421 / 2,670 |
| scan-clean | 221 slice: ocr | 446/474; 2,500/2,630 | 2,479 | 40/40, 39/40, 40/40, 40/40, 10/11 | 4/4; 5/6 | 7/4 | 13/7 | 725 (232/281/212) | 0.243% | 22m 32s (17m 33s); 0.311 | 3,222 / 2,666 |
| scan-bad | 221 slice: ocr | 2,411/2,503; 2,492/2,624 | 2,474 | 40/40, 38/40, 40/40, 40/40, 11/11 | 3/4; 4/6 | 5/3 | 10/5 | 616 (184/248/184) | 0.358% | 17m 06s; 0.325 | 2,955 / 2,680 |

Course gold columns are exact code coverage, title, credit minimum, credit maximum, and documented prerequisites after the existing scorer's normalization, given total correct/total annotated. The denominators are 40 courses and 11 documented prerequisites (dev 15 and 4, held-out 25 and 7). A parsed head is an occurrence, not necessarily a unique course; the candidate census can include wrapped course references. Program coverage is the number of gold program titles with a matching row on the gold page, not precision among all discovered programs. Narrative recall is evidence-aligned: lenient accepts any matching passage segment; strict requires at least half of the gold passage's words in the correct field. The source alignment and gold denominators did not change. Requirement counts include resolved memberships, unresolved references, and rule-only rows; row counts alone do not establish table accuracy. Wall time covers extraction through CSV export and excludes PDF generation, scoring, and weight installation. Parentheses remove the wait for another job's CUDA classifier. RAM is peak sampled process-tree RSS (shared pages can count twice); VRAM is peak sampled per-process device memory. The 0% native parity is on the same dev pages; no OCR ran for those rows. Slice totals are not comparable to full-catalog totals.

## Local OCR choice

The comparison used eight dev-only pages: 46, 942–943, 1374, 1506, 1557, 1885 and 1957. It measures exact character edit distance against the matching original text layer, divided by total reference characters. We used common geometric row-major order, NFKC and collapsed whitespace for both sides. CER includes reading-order and segmentation errors. This is a small sample of simulated, originally sharp scans, not a prediction for handwritten, warped, or low-contrast scans. OCR receives a 200 dpi raster for both inputs; upsizing the bad scan does not restore lost data.

| Engine | Clean CER · pages/s | Bad CER · pages/s | Extrapolated OCR only, clean / bad |
|---|---:|---:|---:|
| Tesseract 5.5.4, CPU | 0.243% · 0.451 | 0.358% · 0.408 | 1.33 / 1.48 h |
| PP-OCRv5 Mobile / RapidOCR, GTX 1650 | 0.267% · 0.134 | 1.710% · 0.094 | 4.47 / 6.39 h |
| PP-OCRv5 Mobile / RapidOCR, CPU | 0.267% · 0.097 | 1.710% · 0.105 | 6.18 / 5.73 h |

Tesseract won on both CER and speed, so the comparison uses it, not the GPU OCR path. PP-OCRv5 ran with ONNX Runtime's CUDA execution provider and peaked at 1,645 MiB of device memory (sampled); it is a text-region detector/recognizer, not a table-aware model. The CUDA and CPU RapidOCR CERs were identical on this sample. No larger layout model was benchmarked, so this does not rule out better results from one. The shared geometry stage infers hierarchy and tables from both native and recognized lines. See `runs/ocr-cuda.json`, `runs/ocr-rapidocr-cpu.json`, and `runs/ocr-tesseract-cpu.json` for the per-page data.

## Laya diagnosis and dev-only change

The old full run selected `heading_or_title` on 2,495/2,871 program prose blocks. A dev-only probe used the same 131 previously classified production passages on annotated pages, with the same vocabulary and threshold for the direct comparison. Removing the prepended headings took heading selections from **100/131 to 7/131**, with passage recall rising from **4/41 lenient and 3/41 strict** to **16/41 lenient and 10/41 strict**. Removing structural labels and changing the instruction raised lenient recall to 20/41 but reduced strict recall to 8/41; raising the threshold to .35 or .50 did not improve strict recall for the text-only arm. The smallest strict-recall improvement won: text-only Laya, still argmax plus .20, still the default. This probe measures passage labeling, not final award-row ownership or end-to-end field recall. All selection was on dev. See `runs/laya-dev-probe.json`.

## What broke

- **Born-digital course recovery survived tag removal.** Both variants parsed 6,520 head occurrences in the official course section and matched every annotated course field. Untagged segmentation left more unmatched whole-document candidates (and the broad census includes some wrapped code references).
- **More program rows did not mean better discovery.** The untagged layout produced 1,005 candidate rows versus 622 with tags. It detected the Social Science Education multi-award heading, but discovery split it into separate child awards and omitted the umbrella row required by gold. The Pharmaceutics (Non-Thesis) MS missed the exact award-row match even in the tagged run; layout used the longer visible “Pharmaceutical Sciences: Pharmaceutics Option (Non-Thesis) — MS” title. These are failures against the current entity rubric, not proof the corresponding text was absent.
- **Layout recovered fewer requirement rows:** 38,912 inferred cells versus 46,952 tagged cells, 2,681 fewer requirement rows, and fewer resolved memberships. Cell totals include non-curriculum tables on the tag path, so the cell difference is not a missing-row estimate. Aligned-column inference is most vulnerable at merged or wrapped cells, plan columns and page continuations.
- **Narrative remains incomplete.** Even tagged text-only Laya recovered only 7/55 strict held-out fields on the gold-page-controlled evaluation; geometry reduced that to 5/55. Attachment and segmentation errors remain after removing the spurious heading context; these scores do not establish precision.
- **OCR can preserve the code and credit but corrupt the title.** Both slices read the Roman numeral `I` as `|` in ISMN 8030; the bad slice also read `II` as `Il` in CHEM 4081. The clean slice lost the line containing `7926.` from a CTSE 6210 prerequisite. Each slice still found 40/40 gold codes, but exact-field extraction is not lossless.
- **Heading errors can distort the official census.** In the clean slice, numbered continuations such as `6196. Wireless standards …` were mistaken for top-level headings, breaking the `Courses of Instruction` scope. Its smaller official-section census is not evidence that it found fewer courses than the bad scan. Use whole-document census and gold as cross-checks. No rule was changed after seeing held-out results.

## Cost and time at scale

Paid inference was **$0 per catalog and $0 for 20,000**. For budget comparison only, the table assumes $0.15 per GTX 1650 worker-hour and $0.05 per CPU-only worker-hour; hardware, electricity, storage and review were not priced. These are separate projections for 20,000 **Auburn-sized** inputs, not estimates for typical smaller catalogs. The GPU worker uses CPU OCR on scans. Estimate full prose labeling by replacing each measured classifier slice with eligible-block count × observed seconds per block; exclude time waiting for the shared GPU. The CPU-only estimate uses a separate length-stratified 64-block sample of original production prose: 0.225 front-matter and 0.202 program blocks/s with three CPU threads under concurrent load. Keep the measured non-classifier stages in both projections. Actual throughput at scale could differ, particularly for noisier texts, varied lengths and otherwise idle CPUs.

| Input | GTX 1650 worker h/catalog | Compute/catalog | Worker h / 20,000 | Compute / 20,000 | CPU-only worker h/catalog | Compute/catalog | Worker h / 20,000 | Compute / 20,000 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| tagged | 0.86 | $0.13 | 17,274 | $2,591 | 5.25 | $0.26 | 105,034 | $5,252 |
| untagged | 2.04 | $0.31 | 40,753 | $6,113 | 13.53 | $0.68 | 270,569 | $13,528 |
| scan-clean | 2.97 | $0.45 | 59,391 | $8,909 | 8.95 | $0.45 | 178,954 | $8,948 |
| scan-bad | 2.74 | $0.41 | 54,810 | $8,221 | 8.01 | $0.40 | 160,250 | $8,013 |

Scan projections here scale both OCR time and eligible prose from the 221 selected pages by 2,165/221. These are subject- and gold-program-enriched pages, so the projection is not a representative estimate of corpus program/prose density.

Reproduce the full structural comparison with `bash scripts/measure_worst_case.sh`; use `--classifier-pages` only for controlled comparisons. The default CLI labels all eligible prose. `--structure tags|layout|ocr` forces a route; no run in the table used a forced route. No paid or remote inference was used.
