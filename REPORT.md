# Auburn Bulletin 2022–2023 extraction report

**Result:** The full GPU run completed and all 40 gold course titles and credit ranges matched. Program narrative extraction failed the held-out test: **0/55 strict**, with only **1/55 lenient**. Do not use the narrative columns as a complete extraction.

## Run and outputs

The measured run uses Python 3.14, PyMuPDF 1.28.2, PyTorch 2.11.0+cu128, and the GTX 1650 (4 GiB). It reads physical PDF pages 1–2,165. The PDF has 1,013 bookmarks and 1,240 tagged tables; matching marked content to text origins yielded 46,952 tagged cells. The selected local backend is Laya 0.5.13, English, CUDA FP16 autocast, batch size 4, threshold 0.2 plus argmax. It classifies prose; course entries and structural cells are handled deterministically. No paid or remote inference was used.

```bash
export LD_LIBRARY_PATH="$HOME/.local/lib/nvidia-host${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
export HF_HUB_DISABLE_XET=1
python -m catalog_pipeline run 'data/Auburn Catalog 2022-2023.pdf' \
  --classifier laya --device cuda --out output/auburn
python -m catalog_pipeline.evaluate score output/auburn
CATALOG_GOLD_OUTPUT=output/auburn python -m pytest -q
```

CSV outputs, evidence, and per-field counts are in [output/auburn/](output/auburn/). Run logs, benchmark JSON, and detailed gold misses are in [runs/](runs/). The run processed 83,816 source blocks; 3,882 were selected for local prose classification (1,011 front matter and 2,871 program). No page was text-empty.

| Table | Full run | Pilot template | Difference |
|---|---:|---:|---:|
| University-year | 1 | 1 | 0 |
| Program-year | 622 | 395 | +227 |
| Course-year | 6,521 | 3,287 | +3,234 |
| Requirement-year | 19,674 | 28,299 | −8,625 |

The requirements output contains **13,838 resolved memberships**, **227 unresolved course references**, and **5,609 rule-only rows**. That is not directly comparable to the pilot's membership-only count, and the lower count is not evidence of complete curriculum coverage. The 622 programs are candidates, not a verified count of distinct awards.

In Courses of Instruction, the broad census found **6,735 candidate heads / 6,564 distinct codes**. The entry parser accepted **6,520 heads / 6,520 distinct codes** (96.8% of candidate heads), plus one distinct course from outside the official section. Across all pages it accepted **18,735/19,534** candidate occurrences and **6,521/6,570** candidate codes. The broad census includes wrapped code references, so the difference is not a count of confirmed missing courses. Unmatched occurrences are listed in `report.json`.

Full pipeline time: **52m 31s wall, 52m 11s process CPU**. Structure took 85s; inference took 50m 25s (**1.283 blocks/s**). Peak process RSS was **3,420 MiB** and peak PyTorch-reserved VRAM was **2,654 MiB**. All four UTF-8 BOM headers match the templates. The full-output check verified 794,983 page/character spans, all populated raw fields had evidence, and all nonblank link keys resolved to emitted rows. All 17 pytest tests passed against the full output, including the Auburn slice and gold scorer.

## Classifier selection and throughput

| Model/device | Sample | Blocks/s | Peak PyTorch VRAM | Result |
|---|---|---:|---:|---|
| Laya / GTX 1650 | 470 frozen dev blocks | 1.456 | 2,606 MiB | 28/41 lenient; 9/41 strict |
| Laya / CPU | 64 frozen dev blocks | 0.382 | — | Throughput only |
| Laya / CPU | 32 actual Auburn prose blocks (8 front, 24 program) | 0.301 | — | More representative scale estimate |
| GLiNER2.5-Decide / CPU | 8 frozen dev blocks | 0.059 | — | Throughput only; small sample |
| GLiNER2.5-Decide / GTX 1650 | 32 frozen dev blocks | 0.531 | 1,970 MiB | Throughput only |

GLiNER2 (2.2.0) **did not complete** the common 470-block CUDA benchmark within 15 minutes, or the 64-block CPU sample within 12 minutes. The smaller CUDA sample projects a little over two hours even at short-window throughput. GLiNER2 was excluded from the full run under the time budget, not declared less accurate. Laya was the only local backend to complete the common dev test; no held-out data selected the model or thresholds. CPU samples ran with 3 inference threads on 3 cores during CUDA work; all batches were 4. Both CUDA and CPU were actually exercised, with no silent GPU-to-CPU fallback. Laya warns that it clamps an invalid shipped choice temperature; its affected probabilities should not be read as calibrated confidence.

The fixed dev windows include many short table/heading blocks (median 58 characters). Actual program prose plus heading context has a median of about 257 characters, so window throughput is not a full-catalog estimate. The run timings exclude the one-time package and model downloads.

## Gold validation

| Metric | Dev | Held-out |
|---|---:|---:|
| Program fields — lenient | 3/41 | 1/55 |
| Program fields — strict | 2/41 | 0/55 |
| Program passage words recovered in the correct field | 412/4,765 | 4/4,104 |
| Sampled programs with a matching output row | 4/4 | 5/6 |
| Course code coverage | 15/15 | 25/25 |
| Course title | 15/15 | 25/25 |
| Credit minimum | 15/15 | 25/25 |
| Credit maximum | 15/15 | 25/25 |
| Documented prerequisites | 4/4 | 7/7 |

The held-out Pharmaceutics (Non-Thesis) MS did not resolve to a matching output row. The main classification failure was broad: `heading_or_title` was selected on **2,495 of 2,871** program prose blocks. The full-run classifier saw prepended headings and longer prose, unlike the frozen-window benchmark. This is a likely source of the gap, not a validated causal explanation. The 489 populated degree descriptions therefore do not demonstrate recall; some are inherited text shared by many rows.

Program denominators are positive narrative fields in the hand-reviewed `gold.json` on the prescribed splits. The CSV scorer aligns evidence spans to words on the gold pages using contiguous matches of at least four words (or the entire passage if shorter). Lenient credits any aligned source block (description scope variants count); strict requires at least half of the passage's words in the correct field. Missing program rows score zero. Course titles and documented prerequisites are compared after punctuation/whitespace normalization; credit bounds must match numerically. This is recall on a small gold set, not a precision estimate.

For comparison, on the *preselected block windows* the recorded Clef replay reproduces 24/41 lenient and 14/41 strict on dev, 35/55 and 22/55 on held-out. Those are classifier-window scores, not end-to-end CSV scores. The brief's earlier 10/56 result used a different denominator. No Cloudflare request was made; the REST adapter was tested with recorded responses only.

## Cost and scale

**Paid inference: $0 per catalog; $0 for 20,000.** Electricity and hardware were not metered. The table illustrates compute costs at assumed worker rates; these are not provider quotes. It projects 20,000 *Auburn-sized* files at the same throughput, not 20,000 average catalog PDFs.

| Laya workload | Worker hours/catalog | Illustrative rate | Compute/catalog | Worker hours / 20,000 | Compute / 20,000 |
|---|---:|---:|---:|---:|---:|
| CUDA, measured full run | 0.88 | $0.15/h | $0.13 | 17,507 | $2,626 |
| CPU-only, extrapolated from 32 Auburn blocks | 3.60 | $0.05/h | $0.18 | 72,049 | $3,602 |

The CPU estimate is 3,882 blocks at 0.301 blocks/s plus approximately 51s for loading and non-inference stages; it exceeds the two-hour budget and was not attempted on all blocks. The outputs are 195 MB uncompressed, or roughly 3.9 TB at this file size and volume. Neither projection includes provisioning, storage fees, or human review. At both the observed recall and this runtime, further quality and throughput work is needed before batching 20,000 files.

## Remaining gaps

- Narrative recall is not production-ready. Parent text can sit under a separate branch rather than a true ancestor. Award- and option-specific applicability, content outside the program scope, and classifier confusion still cause misses or overly broad attachment. The gold test does not measure how many non-gold fields were mislabeled. The next experiment should benchmark the production input format on dev before another full run, then check on a fresh blind set.
- Program counts are heading-derived candidates, not a verified registrar inventory. Some alternate curricula and parallel records are distinct; aliases and compound offerings can still be over- or under-split. Requirement rows do not fully reconstruct nested choose-N rules, conditional credit allocation, or equivalency pools. Unresolved course references keep their raw item and page with a blank join key.
- Tested on one full born-digital CourseLeaf catalog, a real Auburn slice, and synthetic alternate layouts. No OCR, no validation against a real untagged/multi-column catalog, and no guarantee that unusual tagged encodings or page-spanning cells will resolve. Many template fields remain blank; numeric credits/durations are copied from printed values rather than computed from course memberships.
