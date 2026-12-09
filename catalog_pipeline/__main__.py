import argparse
from collections import Counter
from contextlib import contextmanager
import fcntl
import gc
from hashlib import file_digest
from itertools import batched
import json
from pathlib import Path
import resource
import sys
from time import perf_counter, process_time

from . import programs, university
from .classify import LAYA_FORMAT, load, select
from .classify.labels import PROGRAM, UNIVERSITY
from .courses import parse_courses
from .export import export, template_counts
from .model import ROOT, TABLES
from .requirements import links
from .structure import extract
from .structure.outline import parse_pages
from .structure.triage import ROUTES


def label_batches(classifier, blocks, vocabulary, size, threshold):
    labels = {}
    # Bucket by approximate token length to reduce padding; emission order still
    # comes from the PDF tape, not the order in which blocks are classified.
    ordered = sorted(blocks, key=lambda b: len(b.text) + sum(map(len, b.path[-2:])))
    for offset, batch in enumerate(batched(ordered, size)):
        scores = classifier.predict(list(batch), vocabulary)
        for b, probabilities in zip(batch, scores, strict=True):
            labels[b.id] = select(probabilities, threshold)
        if (offset * size) // 500 < ((offset + 1) * size) // 500:
            print(f'  labeled {len(labels)}/{len(blocks)} blocks in this section', flush=True)
    return labels


def positive_int(value):
    n = int(value)
    if n <= 0:
        raise argparse.ArgumentTypeError('must be positive')
    return n


@contextmanager
def classifier_slot(path):
    if path is None:
        yield
        return
    with path.open('a') as f:
        fcntl.flock(f, fcntl.LOCK_EX)
        yield


def classify(args, front, narrative, timings, document_id):
    count = len(front)+len(narrative)
    print(f'Classifying {count} prose blocks ({len(front)} front matter, {len(narrative)} program) '
          f'with {args.classifier}/{args.device}', flush=True)
    t = perf_counter()
    with classifier_slot(args.classifier_lock):
        timings['classifier_queue_seconds'] = perf_counter()-t if args.classifier_lock else 0.
        t = perf_counter()
        classifier = load(args.classifier, args.device, args.threads, args.laya_format,
                          args.ollama_model, args.ollama_ctx, args.ollama_labels)
        timings['classifier_load_seconds'] = perf_counter()-t
        threshold = args.threshold if args.threshold is not None else getattr(classifier, 'threshold', .2)
        info = ({'input_format': classifier.input_format, 'revision': classifier.revision}
                if args.classifier == 'laya' else
                {'revision': classifier.revision, 'labels_per_block': args.ollama_labels} if args.classifier == 'ollama' else {})
        t = perf_counter()
        front_labels, labels = {}, {}
        if args.reuse_laya_output:
            from .classify.reuse import load_text_only_labels

            known = load_text_only_labels(args.reuse_laya_output, document_id, classifier, threshold)
            front_labels = {b.id: known['front'][b.text] for b in front if b.text in known['front']}
            labels = {b.id: known['program'][b.text] for b in narrative if b.text in known['program']}
            info['reused_front_blocks'], info['reused_program_blocks'] = len(front_labels), len(labels)
            print(f'Reused exact Laya labels for {len(front_labels)+len(labels)}/{count} prose blocks', flush=True)
        front_labels.update(label_batches(classifier, [b for b in front if b.id not in front_labels], UNIVERSITY,
                                          args.batch_size, threshold))
        labels.update(label_batches(classifier, [b for b in narrative if b.id not in labels], PROGRAM,
                                    args.batch_size, threshold))
        vram = 0.
        if args.device == 'cuda':
            classifier.torch.cuda.synchronize()
            vram = classifier.torch.cuda.max_memory_reserved() / 2**20
        timings['classification_seconds'] = perf_counter()-t
        if args.classifier == 'ollama':
            info.update(model_calls=classifier.calls, cached_pages=classifier.cached,
                        input_tokens=classifier.in_tokens, output_tokens=classifier.out_tokens)
        if args.classifier == 'clef-replay':
            info.update(recorded_blocks_matched=classifier.covered, unclassified=classifier.missing,
                        fixture_input_tokens=classifier.recorded_input_tokens)
        if args.classifier_lock and args.device == 'cuda':
            torch = classifier.torch
            del classifier
            gc.collect()
            torch.cuda.empty_cache()
    return front_labels, labels, threshold, vram, info


def run(args):
    started, cpu = perf_counter(), process_time()
    timings = {}
    with args.pdf.open('rb') as f:
        document_id = file_digest(f, 'sha256').hexdigest()
    checkpoint_info = (args.ocr_checkpoint, document_id) if args.ocr_checkpoint else None
    blocks, _, metadata, structure = extract(args.pdf, args.pages, args.structure, args.ocr_backend,
                                             args.ocr_device, args.ocr_workers, checkpoint_info)
    timings['structure_seconds'] = perf_counter()-started
    print(f"Read {structure['pages_read']}/{structure['pdf_pages']} pages: {len(blocks)} blocks, "
          f"{structure['tag_cells']} tagged / {structure['layout_cells']} inferred table cells, "
          f"routes {structure['route_counts']}", flush=True)
    t = perf_counter()
    school = university.identity(blocks, metadata, document_id)
    courses, census = parse_courses(blocks, school.id)
    degree = programs.discover(blocks, school.id, structure['courseleaf'])
    timings['discovery_seconds'] = perf_counter()-t
    warnings = []
    for name, total, parsed in (('course section', census['official_heads'], census['official_parsed_heads']),
                                ('whole-document', census['candidate_heads'], census['parsed_heads'])):
        if total and parsed < .95*total:
            warnings.append(f'{name} course census: parsed only {parsed}/{total} candidate heads; inspect unmatched')
    if not courses:
        warnings.append('No course entries were extracted from the selected pages')
    if not degree:
        warnings.append('No programs were extracted from the selected pages')
    if structure['pages_without_text']:
        warnings.append(f"{len(structure['pages_without_text'])} selected pages have no text after their selected route")
    for warning in warnings:
        print(f'WARNING: {warning}', file=sys.stderr, flush=True)
    for c in courses.values():
        c.inherit(school, 'school_id', 'catalog_year')
    front = university.candidates(blocks, structure['courseleaf'])
    relevant = {b.id for p in degree for b in p.direct if programs.eligible(b)}
    relevant.update(b.id for p in degree for b, _ in p.shared if programs.eligible(b))
    narrative = [b for b in blocks if b.id in relevant]
    eligible_front, eligible_program = len(front), len(narrative)
    if args.classifier_pages:
        selected = set(parse_pages(args.classifier_pages, structure['pdf_pages']))
        front = [b for b in front if b.page in selected]
        narrative = [b for b in narrative if b.page in selected]
        if limited := eligible_front+eligible_program-len(front)-len(narrative):
            warning = f'Classifier page selection left {limited} eligible prose blocks unclassified'
            warnings.append(warning)
            print(f'WARNING: {warning}', file=sys.stderr, flush=True)
    count = len(front)+len(narrative)
    front_labels, labels, threshold, vram, classifier_info = classify(args, front, narrative, timings, document_id)
    t = perf_counter()
    university.materialize(school, [b for b in blocks if university.is_front(b, structure['courseleaf'])], front_labels)
    by_scope = {b.scope[-1]: b for b in blocks if b.kind == 'heading' and b.scope}
    for c in courses.values():
        code_span = c.evidence['course_code_raw'][0]
        prefix = c.values['subject_prefix']
        for sid in reversed(code_span.block.scope):
            heading = by_scope.get(sid)
            if heading and heading.text.rstrip().endswith(' - '+prefix):
                c.raw('course_section_subject_raw', heading.span())
                break
    requirements = []
    for p in degree:
        p.row.inherit(school, 'school_id', 'catalog_year')
        programs.materialize(p, labels, by_scope)
        rs = links(p, courses)
        for row in rs:
            row.inherit(school, 'school_id', 'catalog_year')
        requirements.extend(rs)
    timings['materialization_seconds'] = perf_counter()-t
    t = perf_counter()
    tables = dict(zip(TABLES, ([school], [p.row for p in degree], list(courses.values()), requirements)))
    counts = export(args.out, tables, blocks, front_labels | labels)
    baseline = template_counts(ROOT / 'data/templates')
    timings['export_seconds'] = perf_counter()-t
    timings['total_seconds'] = perf_counter()-started
    timings['cpu_seconds'] = process_time()-cpu
    report = {'pdf': args.pdf.name, 'page_selection': args.pages or 'all', 'structure': structure,
              'counts': counts, 'template_counts': baseline, 'course_census': census,
              'requirements_resolution': dict(Counter(r.values.get('group_link_resolution_status', 'rule_only')
                                                     for r in requirements)),
              'filled_fields': {name: dict(Counter(k for row in rows for k in row.values))
                                for name, rows in tables.items()}, 'warnings': warnings,
              'classifier': {'name': args.classifier, 'device': args.device, 'batch_size': args.batch_size,
                             'cpu_threads': args.threads, 'threshold': threshold, 'front_blocks': len(front),
                             'program_blocks': len(narrative), 'eligible_front_blocks': eligible_front,
                             'eligible_program_blocks': eligible_program,
                             'page_selection': args.classifier_pages or args.pages or 'all',
                             'structural_blocks': sum(b.kind in {'heading', 'artifact', 'cell', 'course'} for b in blocks),
                             'unselected_blocks': len(blocks)-count,
                             'blocks_per_second': (count-classifier_info.get('reused_front_blocks', 0)
                                                   -classifier_info.get('reused_program_blocks', 0))
                                                  / max(timings['classification_seconds'], .000001),
                             **classifier_info},
              'timings': timings, 'peak_rss_mib': resource.getrusage(resource.RUSAGE_SELF).ru_maxrss/1024,
              'peak_child_rss_mib': resource.getrusage(resource.RUSAGE_CHILDREN).ru_maxrss/1024,
              'peak_reserved_vram_mib': vram,
              'cost': {'paid_requests': 0, 'api_usd': 0., 'compute_cost_included': False}}
    if args.classifier == 'clef-replay' and classifier_info['unclassified']:
        warning = f"Clef replay has no recorded result for {classifier_info['unclassified']}/{count} prose blocks"
        report['warnings'].append(warning)
        print(f'WARNING: {warning}', file=sys.stderr, flush=True)
    (args.out/'report.json').write_text(json.dumps(report, indent=2) + '\n', encoding='utf-8')
    print(f'Wrote {args.out} ({", ".join(str(n) for n in counts.values())} rows)', flush=True)
    return report


def main(argv=None):
    parser = argparse.ArgumentParser(prog='python -m catalog_pipeline')
    command = parser.add_subparsers(dest='command', required=True)
    r = command.add_parser('run')
    r.add_argument('pdf', type=Path)
    r.add_argument('--classifier', choices=('gliner2', 'laya', 'clef-replay', 'ollama'), default='laya')
    r.add_argument('--device', choices=('cpu', 'cuda'), default='cpu')
    r.add_argument('--structure', choices=ROUTES, default='auto')
    r.add_argument('--ocr-backend', choices=('tesseract', 'rapidocr'), default='tesseract',
                   help='OCR engine used only on OCR-routed pages')
    r.add_argument('--ocr-device', choices=('cpu', 'cuda'), default='cpu')
    r.add_argument('--ocr-workers', type=positive_int, default=1, help='parallel OCR processes (CPU only)')
    r.add_argument('--ocr-checkpoint', type=Path, help='resume OCR pages from a local SQLite checkpoint')
    r.add_argument('--laya-format', choices=('legacy', 'text-only', 'prose'), default=LAYA_FORMAT)
    r.add_argument('--classifier-pages', help='limit prose inference only, leaving structural extraction on --pages')
    r.add_argument('--classifier-lock', type=Path, help='serialize the classifier stage of concurrent jobs')
    r.add_argument('--reuse-laya-output', type=Path, help='reuse exact text-only decisions from the same PDF')
    r.add_argument('--ollama-model', default='qwen3.5:4b', help='model on the local Ollama server')
    r.add_argument('--ollama-ctx', type=positive_int, default=4096)
    r.add_argument('--ollama-labels', type=positive_int, default=1, help='most labels the model may give one block')
    r.add_argument('--out', type=Path, required=True)
    r.add_argument('--pages', help='1-based PDF pages: 28,46,606-607,1789-1791')
    r.add_argument('--batch-size', type=positive_int, default=4)
    r.add_argument('--threads', type=positive_int, default=4)
    r.add_argument('--threshold', type=float)
    args = parser.parse_args(argv)
    if args.threshold is not None and not 0 < args.threshold <= 1:
        parser.error('--threshold must be in (0, 1]')
    if args.classifier == 'clef-replay' and args.device != 'cpu':
        parser.error('Clef replay does not use CUDA')
    if args.reuse_laya_output and (args.classifier != 'laya' or args.laya_format != 'text-only'):
        parser.error('--reuse-laya-output requires text-only Laya')
    if args.ocr_device == 'cuda' and args.ocr_workers > 1:
        parser.error('parallel OCR workers are CPU only')
    if args.ocr_device == 'cuda' and args.ocr_backend == 'tesseract':
        parser.error('Tesseract is CPU only')
    run(args)


if __name__ == '__main__':
    main()
