# Brief: greenfield university-catalog extraction pipeline

You are building, from scratch, a pipeline that reads a US university catalog PDF and fills four tables. Work in
this repository (`~/work/catalog-pipeline`, inside the `dev` distrobox). This machine has 8 CPU threads, 16 GB RAM,
no GPU, Python 3.14. Read this whole brief before writing code.

## The task (from the requesting professor)

Extract, as completely as possible, from catalogs of many different layouts, at a cost that works for 20,000+ files:

- `01_university_year` (institution, catalog year, mission, policies, credit-hour policy, core curriculum, ...)
- `02_program_year` (every degree, major, option/concentration, minor, certificate: descriptions, outcomes,
  admission, graduation, thesis, clinical, delivery format, credit totals, ...)
- `03_course_year` (every course: code, title, credits min/max, contact hours, prerequisites, corequisites,
  description, repeatability, ...)
- `04_program_course_requirement_year` (program to course links with requirement group, credits, rules)

Templates (column names, one row each) and the schema README are in `data/templates/`. Read `data/templates/README.md`:
blank means not documented, never zero; `_raw` fields are verbatim text, never summaries; every value keeps its page.
Output the exact template columns; leave columns you cannot fill blank. Completeness of the important columns beats
filling all 292.

## What earlier research found (do not re-derive; build on it)

A prior repo (`~/work/college-cataloguer`, read-only reference; do not copy its design) parsed courses well but failed
on program narrative fields: it asked one LLM call per program to list segments for ~23 fields, and recall was 10/56
on held-out gold. Causes: the model under-enumerates wide schemas, and needed text sat outside the unit sent.

Design rules that came out of the research:

1. **Structure first, from the PDF itself.** Read the outline (bookmarks) for the section and heading tree.
   Auburn's PDF is also tagged (StructTreeRoot: 1,240 tables, H1-H5, lists). PyMuPDF 1.28 can return structure with
   `page.get_text("json", flags=pymupdf.TEXTFLAGS_DICT | pymupdf.TEXT_COLLECT_STRUCTURE)`; pikepdf walks the tree
   (5.5 s for 2,165 pages); never use `pdfinfo -struct-text` (4 minutes). Fall back to font-size and bold heading
   detection when a PDF has no outline or tags. Plain `get_text("dict")` for all 2,165 pages takes ~36 s.
2. **Courses deterministically, with a census check.** Count lines that look like course-code heads
   (e.g. `[A-Z]{2,5} \d{3,4}[A-Z]?` at a line start) and compare with parsed entries. Support at least these heads:
   `AERO 2200 AEROSPACE FUNDAMENTALS (2) LEC. 1. LAB. 3. Pr. ...` (Auburn), `CS 101. Intro. 3 Credits.`,
   and `AH 109: Title` with credits on a later `Semester Hours: 3` line (a community college layout that broke the
   old repo). If the parsed count falls well short of the census, report it loudly (and make the entry pattern a
   pluggable, testable piece so a model-written pattern could be added later).
3. **Label every block, don't ask the model to write values.** Split program and front-matter text into blocks
   (ideally sentences or paragraphs), keep each block's page and heading path, and have a classifier assign each
   block one of ~30 labels (mission, learning outcomes, career outcomes, admission requirements, thesis requirement,
   requirement table row, course entry, other, ...). Code then copies the verbatim text and page into the field.
   Shared parent text (college, department overviews) is labeled once and inherited by programs below that heading.
4. **Classifier is pluggable** behind one interface returning a probability per label per block:
   - `gliner2` local: `fastino/GLiNER2.5-Decide` (340M, Apache-2.0, `pip install "gliner2[local]"`,
     `AutoExtractor.from_pretrained(...)`, multi-label via `create_schema().classification(name, {label: description},
     multi_label=True, cls_threshold=0.0)` and `extract(text, schema, include_confidence=True)`).
   - `laya` local: `convaiinnovations/laya` (ModernBERT-large, `pip install laya`, `Router().predict(state,
     questions)` with System One style typed questions; English model reads 512 tokens).
   - `clef` remote: Cloudflare Workers AI `@cf/cloudflare/clef-flash` ($0.038 per 1M input tokens), REST
     `POST https://api.cloudflare.com/client/v4/accounts/{ACCOUNT_ID}/ai/run/@cf/cloudflare/clef-flash` with
     body `{"model":"clef-flash","state":...,"questions":{id:{"type":"choice","instructions":...,"criteria":{label:null}}}}`
     (1-64 questions per call; returns `answers[id].probabilities`). No credentials on this machine: implement it,
     but test it only by replaying the recorded responses in `data/research/run_clef-flash/` (keyed files plus
     `labels.json`). Never make paid calls.
   - Set `HF_HUB_DISABLE_XET=1` before downloading weights (Xet downloads stalled at 0 bytes earlier).
5. **Numbers from text** (credit totals, durations) by regex over labeled blocks; only printed values, never computed.
6. **Requirements (04)** from curriculum tables and course lists inside each program's scope: every course code in a
   requirement table links the program to that course with the table heading as the group; keep footnotes and
   "Select N" rows as rule text.

## Inputs

- `data/Auburn Catalog 2022-2023.pdf`: 2,165 pages, CourseLeaf, tagged, born-digital. Sections (RECON in the old repo
  `docs/RECON.md`): front matter 28-169, undergraduate 170-1386, graduate 1387-1688, courses of instruction 1743-2139.
  About 6,520 distinct course codes in Courses of Instruction.
- `data/templates/`: the four template CSVs (the prior automated extraction: 395 programs, 3,287 courses, useful for
  sanity checks, not ground truth) and README.md.
- `~/work/college-cataloguer/qa/gold/gold.json`: hand-checked gold for 10 programs (dev: History PhD, Horticulture
  ABM, Journalism Sports Production Option, Social Science Education; held-out: BFA Theatre Music Theatre, Biosystems
  Engineering, Professional Flight Management Minor, Pharmaceutics Non-Thesis MS, Wildlife Enterprise Management,
  Automotive Manufacturing Systems Graduate Certificate), 40 courses and the 01 fields. `qa/gold/sample.md` lists splits.
- `data/research/`: `units.json` (the 10 gold programs' PyMuPDF blocks with gold labels), `clef_score.py` (the
  scorer used: lenient = any gold block labeled; strict = >=50% of passage words), `local_cls.py`, `clef_run.py`,
  and recorded Clef-flash labels. Baselines on held-out (55 positives): Clef-flash lenient 35/55, strict 22/55;
  zero-shot embeddings lenient 34/55, strict 15/55; old repo 10/56.

## Deliverables

1. A Python package with one command: `python -m catalog_pipeline run <pdf> --classifier gliner2|laya|clef-replay
   --out output/<slug>` writing the four CSVs (UTF-8 with BOM, exact template columns) plus `evidence.csv`
   (table, row id, column, page, block id, char span) and `report.json` (counts, census vs parsed, timings, cost).
2. Tests (`pytest`):
   - unit tests per parser on small synthetic text fixtures, including the three course-head layouts above;
   - an end-to-end test on a page range of Auburn (e.g. one department's program pages plus its course pages) that
     runs the whole command and asserts on the four tables;
   - a gold test that scores program fields against `gold.json` with the strict and lenient measures, and course
     fields (credits, prerequisites, title) against the gold courses.
3. A full run on all 2,165 pages with the best local classifier, and `REPORT.md` with: counts per table vs the
   template's counts and the census, gold scores (dev and held-out separately, never tune on held-out), run time,
   peak memory, cost per catalog and the projection for 20,000 catalogs, and what is still missing. Report failures
   as failures; do not hide misses.

## Working rules

- Commit early and often with the machine's existing git identity (signed). Never use any v3.cash identity. No remote
  and no pushing.
- Long jobs (model downloads, full runs) in the background with logs under `runs/`; keep the full run under ~2 hours
  of CPU; if a classifier is too slow on all blocks, measure throughput on a sample and say so in the report.
- Keep the code small and readable: a folder per stage, pure functions, tests beside code. No speculative features.
- Do not modify `~/work/college-cataloguer`.
- When finished, print a short summary and the path to REPORT.md.

## Update: there is a GPU (read this before installing torch)

The box has an NVIDIA GeForce GTX 1650 (Turing, compute 7.5, 4 GB VRAM, host driver 610.57). Inside the `dev`
distrobox the device nodes are present but the driver libraries are not on the default path. They are linked into
`~/.local/lib/nvidia-host` (from `/run/host/usr/lib64`). To use the GPU:

- `export LD_LIBRARY_PATH=$HOME/.local/lib/nvidia-host:$LD_LIBRARY_PATH` (put it in the venv activate script or the
  run command); `nvidia-smi` is at `/run/host/usr/bin/nvidia-smi`.
- Install a CUDA build of torch (the PyPI wheel bundles the CUDA runtime) and check `torch.cuda.is_available()`.
- Run GLiNER2.5-Decide and Laya on `cuda` in fp16 where they support it; 4 GB is enough for these 340-421M models,
  but keep batch sizes modest and report peak VRAM. Keep a `--device cpu|cuda` option and report throughput on both
  (blocks per second) in REPORT.md, so the 20,000-catalog projection covers CPU-only and GPU machines.
