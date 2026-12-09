"""Local OCR only. Both engines return line boxes in unrotated PDF points.

RapidOCR provides detected text regions, not document layout, column reading
order or table cells. The downstream layout stage interprets the geometry.
"""
from collections import defaultdict
import csv
from dataclasses import dataclass
import io
import os
import shutil
import subprocess
from time import perf_counter
from typing import Protocol, TYPE_CHECKING

import pymupdf

from ..model import ROOT

if TYPE_CHECKING:
    from .layout import PageLines

BBox = tuple[float, float, float, float]


@dataclass(frozen=True, slots=True)
class OCRLine:
    text: str
    bbox: BBox
    confidence: float
    block: int | None = None
    words: tuple[tuple[str, BBox], ...] = ()


class OCREngine(Protocol):
    status: dict

    def lines(self, page: pymupdf.Page) -> list[OCRLine]: ...

    def page_lines(self, page: pymupdf.Page) -> 'PageLines': ...


class OCRError(RuntimeError):
    pass


_worker_pdf = _worker_engine = None


def _worker_start(path, name, device):
    global _worker_pdf, _worker_engine
    _worker_pdf = pymupdf.open(path)
    _worker_engine = make_ocr_engine(name, device)


def _worker_recognize(number):
    return _worker_engine.page_lines(_worker_pdf[number-1])


def parallel_pages(path, pages, backend, workers):
    """CPU only: PyMuPDF workers own distinct documents; never share pages in threads."""
    from concurrent.futures import ProcessPoolExecutor

    with ProcessPoolExecutor(max_workers=workers, initializer=_worker_start,
                             initargs=(path, backend, 'cpu')) as pool:
        yield from pool.map(_worker_recognize, pages, chunksize=4)


def make_ocr_engine(name: str, device: str | None = None, *, dpi: int = 200) -> OCREngine:
    """Create a reusable engine; defaults are Tesseract/CPU and RapidOCR/CUDA.

    Install optional RapidOCR dependencies and weights with scripts/install-ocr.sh.

    ``engine.status`` is JSON-serializable. ``engine.lines(page)`` returns
    backend-ordered line segments (or [] for no recognized text). For layout,
    ``engine.page_lines(page)`` wraps them in a PageLines. Startup and inference
    failures raise OCRError rather than switching OCR backends.
    """
    if dpi < 1:
        raise ValueError('OCR dpi must be positive')
    if name == 'tesseract':
        if device not in (None, 'cpu'):
            raise ValueError('Tesseract is CPU-only; select device="cpu"')
        return _Tesseract(dpi)
    if name == 'rapidocr':
        if device not in (None, 'cpu', 'cuda'):
            raise ValueError('RapidOCR device must be "cpu" or "cuda"')
        return _RapidOCR(device or 'cuda', dpi)
    raise ValueError(f'Unknown OCR engine {name!r}; expected tesseract or rapidocr')


# Both engines operate on a full visible page raster. Map from raster pixels
# back to the (unrotated) coordinate system used by Page.get_text('dict').
def _page_box(page, pix, dpi, coords):
    x0, y0, x1, y1 = coords
    scale = 72.0 / dpi
    rect = pymupdf.Rect((pix.x + x0) * scale, (pix.y + y0) * scale,
                        (pix.x + x1) * scale, (pix.y + y1) * scale)
    return tuple((rect & page.rect) * page.derotation_matrix)


class _Engine:
    def __init__(self, name, device, dpi):
        self.dpi = dpi
        self.status = dict(backend=name, device=device, dpi=dpi, pages_processed=0)

    def lines(self, page):
        started = perf_counter()
        try:
            lines = self._lines(page)
        except Exception as exc:
            raise OCRError(f'{self.status["backend"]}/{self.status["device"]} OCR failed '
                           f'on PDF page {page.number + 1}: {exc}') from exc
        self.status.update(pages_processed=self.status['pages_processed'] + 1,
                           last_page_seconds=perf_counter() - started,
                           last_page_lines=len(lines))
        return lines

    def page_lines(self, page):
        from .layout import Line, PageLines, Word

        rect = page.rect * page.derotation_matrix
        lines = [Line(item.text, item.bbox, block=item.block,
                      words=tuple(Word(text, box) for text, box in item.words))
                 for item in self.lines(page)]
        return PageLines(page.number + 1, rect.width, rect.height, lines)


class _Tesseract(_Engine):
    def __init__(self, dpi):
        super().__init__('tesseract', 'cpu', dpi)
        self.command = shutil.which('tesseract')
        if not self.command:
            raise OCRError('Tesseract not found; install tesseract and tesseract-langpack-eng in dev')
        try:
            version = subprocess.run([self.command, '--version'], capture_output=True, text=True,
                                     timeout=10, check=True).stdout.splitlines()[0]
            languages = subprocess.run([self.command, '--list-langs'], capture_output=True, text=True,
                                       timeout=10, check=True).stdout.splitlines()
        except (OSError, subprocess.SubprocessError) as exc:
            raise OCRError(f'Tesseract startup failed: {getattr(exc, "stderr", None) or exc}') from exc
        if 'eng' not in languages:
            raise OCRError('Tesseract English (eng) data missing; install tesseract-langpack-eng')
        self.status.update(version=version, language='eng', psm=3)

    def _lines(self, page):
        pix = page.get_pixmap(dpi=self.dpi, colorspace=pymupdf.csGRAY, alpha=False)
        env = os.environ.copy()
        env.setdefault('OMP_THREAD_LIMIT', '1')
        result = subprocess.run([self.command, 'stdin', 'stdout', '-l', 'eng', '--psm', '3',
                                 '--dpi', str(self.dpi), 'tsv'], input=pix.tobytes('pnm'),
                                capture_output=True, env=env, timeout=120)
        if result.returncode:
            raise OCRError(f'Tesseract exit {result.returncode}: {result.stderr.decode(errors="replace").strip()}')
        groups = defaultdict(list)
        rows = csv.DictReader(io.StringIO(result.stdout.decode('utf-8')), delimiter='\t', quoting=csv.QUOTE_NONE)
        if rows.fieldnames is None or 'text' not in rows.fieldnames:
            raise OCRError('Tesseract did not emit TSV word rows')
        for row in rows:
            if row['level'] != '5' or not (text := row['text'].strip()):
                continue
            x, y, w, h = (int(row[key]) for key in ('left', 'top', 'width', 'height'))
            groups[(row['block_num'], row['par_num'], row['line_num'])].append(
                (text, x, y, x + w, y + h, float(row['conf']) / 100))
        lines = []
        for (block, _, _), words in groups.items():
            text, x0, y0, x1, y1, scores = zip(*words, strict=True)
            coords = (min(x0), min(y0), max(x1), max(y1))
            word_boxes = tuple((word, _page_box(page, pix, self.dpi, (a, b, c, d)))
                               for word, a, b, c, d, _ in words)
            lines.append(OCRLine(' '.join(text), _page_box(page, pix, self.dpi, coords),
                                 sum(scores) / len(scores), int(block), word_boxes))
        return lines


class _RapidOCR(_Engine):
    def __init__(self, device, dpi):
        super().__init__('rapidocr', device, dpi)
        try:
            import cv2
            import numpy as np
            import onnxruntime as ort
            from rapidocr import LangRec, ModelType, OCRVersion, RapidOCR
        except ImportError as exc:
            raise OCRError(f'RapidOCR dependency missing: {exc}; see requirements-ocr.txt') from exc

        model_dir = ROOT / 'runs' / 'ocr-models'
        detector = model_dir / 'ch_PP-OCRv5_det_mobile.onnx'
        recognizer = model_dir / 'en_PP-OCRv5_rec_mobile.onnx'
        for path in (detector, recognizer):
            if not path.is_file():
                raise OCRError(f'Missing RapidOCR weights {path}; run bash scripts/install-ocr.sh')

        cuda = device == 'cuda'
        expected = 'CUDAExecutionProvider' if cuda else 'CPUExecutionProvider'
        try:
            if expected not in ort.get_available_providers():
                raise OCRError(f'Expected {expected}; available: {ort.get_available_providers()}')
            if cuda:
                # Use the existing CUDA 12/cuDNN 9 wheels from the torch env.
                # libcuda itself comes from the host driver (see BRIEF.md).
                ort.preload_dlls(directory='')
            self.model = RapidOCR(params={
                'Global.use_cls': False,
                'Global.log_level': 'warning',
                'Det.ocr_version': OCRVersion.PPOCRV5,
                'Det.model_type': ModelType.MOBILE,
                'Det.model_path': str(detector),
                'Rec.ocr_version': OCRVersion.PPOCRV5,
                'Rec.model_type': ModelType.MOBILE,
                'Rec.lang_type': LangRec.EN,
                'Rec.model_path': str(recognizer),
                'EngineConfig.onnxruntime.use_cuda': cuda,
                'EngineConfig.onnxruntime.intra_op_num_threads': 2,
                'EngineConfig.onnxruntime.inter_op_num_threads': 1,
                'EngineConfig.onnxruntime.cuda_ep_cfg.cudnn_conv_algo_search': 'HEURISTIC',
                'EngineConfig.onnxruntime.cuda_ep_cfg.cudnn_conv_use_max_workspace': '0',
            })
            # RapidOCR 3.10.1 lazily creates the two ORT sessions. Load now so
            # callers can log devices before inference and catch setup errors.
            self.sessions = {
                'detector': self.model._load_det_model().session.session,
                'recognizer': self.model._load_rec_model().session.session,
            }
            self._check_providers(expected)
            for session in self.sessions.values():
                session.disable_fallback()
        except Exception as exc:
            hint = (' Check onnxruntime-gpu and CUDA 12/cuDNN 9 wheels; export '
                    'LD_LIBRARY_PATH=$HOME/.local/lib/nvidia-host:$LD_LIBRARY_PATH.' if cuda else '')
            raise OCRError(f'RapidOCR/{device} startup failed: {exc}.{hint}') from exc

        self.np, self.cv2, self.expected = np, cv2, expected
        self.status.update(model='PP-OCRv5 mobile detector + English mobile recognizer',
                           onnxruntime=ort.__version__, primary_provider=expected,
                           providers=self._check_providers(expected),
                           session_fallback=False, layout_model=False, max_image_side=2000)

    def _check_providers(self, expected):
        registered = {name: session.get_providers() for name, session in self.sessions.items()}
        for name, providers in registered.items():
            if not providers or providers[0] != expected:
                raise OCRError(f'{name} expected {expected}, got {providers}; refusing device fallback')
        return registered

    def _lines(self, page):
        pix = page.get_pixmap(dpi=self.dpi, colorspace=pymupdf.csRGB, alpha=False)
        rgb = self.np.frombuffer(pix.samples_mv, dtype=self.np.uint8).reshape(pix.height, pix.width, 3)
        out = self.model(self.cv2.cvtColor(rgb, self.cv2.COLOR_RGB2BGR))
        self._check_providers(self.expected)
        if out.txts is None:
            return []
        lines = []
        for box, text, score in zip(out.boxes, out.txts, out.scores, strict=True):
            x, y = box.T
            coords = (float(x.min()), float(y.min()), float(x.max()), float(y.max()))
            lines.append(OCRLine(text, _page_box(page, pix, self.dpi, coords), float(score)))
        return lines
