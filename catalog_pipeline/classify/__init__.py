"""Backends share one contract: one mapping of label -> probability per block."""
from importlib.metadata import version
import os
from typing import Protocol

from ..model import Block
from .clef import ClefReplay
from .ollama import Ollama

GLINER_MODEL = 'fastino/GLiNER2.5-Decide'
LAYA_FORMAT = 'text-only'


class Classifier(Protocol):
    def predict(self, blocks: list[Block], labels: dict[str, str]) -> list[dict[str, float]]: ...


def context(block):
    # Context can influence a label but is never part of the copied passage.
    return ('Heading: '+ ' > '.join(block.path[-2:]) + '\n\n' if block.path else '') + block.text


def torch_device(device, threads):
    os.environ['HF_HUB_DISABLE_XET'] = '1'
    os.environ.setdefault('TOKENIZERS_PARALLELISM', 'false')
    import torch
    torch.set_num_threads(threads)
    if device == 'cuda' and not torch.cuda.is_available():
        raise RuntimeError('CUDA requested but unavailable; check torch build and driver library path')
    return torch


class GLiNER:
    threshold = .5

    def __init__(self, device, threads):
        self.torch = torch_device(device, threads)
        from gliner2 import AutoExtractor
        self.model = AutoExtractor.from_pretrained(GLINER_MODEL, quantize=device == 'cuda').to(device).eval()
        self.schemas = {}

    def predict(self, blocks, labels):
        key = tuple(labels)
        if key not in self.schemas:
            self.schemas[key] = self.model.create_schema().classification(
                'kind', labels, multi_label=True, cls_threshold=0.0)
        with self.torch.inference_mode():
            rows = self.model.batch_extract([context(b) for b in blocks], self.schemas[key],
                                            batch_size=len(blocks), include_confidence=True)
        return [dict.fromkeys(labels, 0.) | {x['label']: float(x['confidence']) for x in row['kind']}
                for row in rows]


class Laya:
    threshold = .2

    def __init__(self, device, threads, input_format=LAYA_FORMAT):
        self.torch = torch_device(device, threads)
        from laya import Router
        if device == 'cuda':
            os.environ['LAYA_CUDA_AMP'] = 'fp16'
        self.router = Router(device=device, vega=False, max_loaded=1)
        self.agent = self.router.load('english')
        self.device = device
        self.input_format = input_format
        self.revision = (self.agent.model_id, self.agent.revision, version('laya'), self.torch.__version__)
        if self.agent.device.type != device:
            raise RuntimeError(f'Laya loaded on {self.agent.device}, expected {device}')

    def predict(self, blocks, labels):
        return self.predict_format(blocks, labels, self.input_format)

    def predict_format(self, blocks, labels, mode):
        criteria = labels
        instructions = 'What kind of university catalog text is this?'
        if mode == 'prose':
            criteria = {k: v for k, v in labels.items()
                        if k not in {'heading_or_title', 'requirement_table_row', 'course_description_entry'}}
            instructions = 'Classify the content of this university catalog passage. Choose other if none apply.'
        questions = {'kind': {'type': 'choice', 'instructions': instructions, 'criteria': criteria}}
        requests = [{'state': context(b) if mode == 'legacy' else b.text,
                     'questions': questions, 'model': 'english'} for b in blocks]
        fallback = self.agent.cpu_fallback_count
        rows = self.router.predict_batch(requests, batch_size=len(blocks))
        if self.agent.device.type != self.device or self.agent.cpu_fallback_count != fallback:
            raise RuntimeError('Laya unexpectedly fell back to CPU')
        return [dict.fromkeys(labels, 0.) | row['answers']['kind']['probabilities'] for row in rows]


def load(kind, device='cpu', threads=4, laya_format=LAYA_FORMAT, ollama_model=None, ollama_ctx=4096, ollama_labels=1):
    if kind == 'ollama':
        return Ollama(ollama_model or 'qwen3.5:4b', ollama_ctx, ollama_labels)
    if kind == 'clef-replay':
        return ClefReplay()
    if kind == 'laya':
        return Laya(device, threads, laya_format)
    return GLiNER(device, threads)


def select(scores, threshold):
    if not scores or not any(scores.values()):
        return set()
    return {max(scores, key=scores.get)} | {label for label, prob in scores.items() if prob >= threshold}
