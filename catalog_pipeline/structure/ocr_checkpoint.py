"""Durable per-page OCR geometry for resuming a long local PDF run."""
from contextlib import contextmanager
import json
import os
import sqlite3
import zlib

import pymupdf

from .layout import Line, PageLines, Word


class Checkpoint:
    def __init__(self, db, document_id, backend):
        self.db = db
        self.key = json.dumps([1, document_id, pymupdf.__version__, backend, os.getenv('TESSDATA_PREFIX')],
                              sort_keys=True)

    def read(self, number):
        result = self.db.execute('SELECT data FROM ocr WHERE config = ? AND page = ?', (self.key, number)).fetchone()
        if not result:
            return None
        width, height, raw = json.loads(zlib.decompress(result[0]))
        lines = [Line(text, tuple(box), block=block, words=tuple(Word(w, tuple(b)) for w, b in words))
                 for text, box, block, words in raw]
        return PageLines(number, width, height, lines)

    def write(self, page):
        raw = [[line.text, line.bbox, line.block, [[w.text, w.bbox] for w in line.words]] for line in page.lines]
        data = zlib.compress(json.dumps([page.width, page.height, raw], ensure_ascii=False).encode(), 1)
        with self.db:
            self.db.execute('INSERT OR REPLACE INTO ocr VALUES (?, ?, ?)', (self.key, page.page, data))


@contextmanager
def checkpoint(path, document_id, backend):
    db = sqlite3.connect(path)
    try:
        db.execute('CREATE TABLE IF NOT EXISTS ocr (config TEXT, page INTEGER, data BLOB, PRIMARY KEY(config, page))')
        yield Checkpoint(db, document_id, backend)
    finally:
        db.close()
