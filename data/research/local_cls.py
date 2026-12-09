"""Score every block against the 30 labels with a local zero-shot classifier. args: units.json kind model_id out_dir"""
import json, sys, os, time, re
units, kind, mid, out = json.load(open(sys.argv[1])), sys.argv[2], sys.argv[3], sys.argv[4]
src = open(os.path.join(os.path.dirname(__file__), "clef_run.py")).read()
LABELS = eval(re.search(r"LABELS = (\{.*?\n\})", src, re.S).group(1))
os.makedirs(out, exist_ok=True)
blocks = [(u["program"], b["id"], b["text"]) for u in units for b in u["blocks"]]
t0 = time.time(); labels = {}
if kind == "gliner2":
    from gliner2 import AutoExtractor
    m = AutoExtractor.from_pretrained(mid)
    schema = m.create_schema().classification("kind", dict(LABELS), multi_label=True, cls_threshold=0.0)
    for prog, bid, text in blocks:
        r = m.extract(text, schema, include_confidence=True)["kind"]
        p = {k: 0.0 for k in LABELS}
        for x in r: p[x["label"]] = float(x["confidence"])
        labels.setdefault(prog, {})[bid] = p
elif kind == "gliclass":
    from gliclass import GLiClassModel, ZeroShotClassificationPipeline
    from transformers import AutoTokenizer
    m = GLiClassModel.from_pretrained(mid); tok = AutoTokenizer.from_pretrained(mid, add_prefix_space=True)
    pipe = ZeroShotClassificationPipeline(m, tok, classification_type="multi-label", device="cpu", max_classes=32, max_length=1024)
    names = {f"{k.replace('_', ' ')}: {v}": k for k, v in LABELS.items()}
    texts = [t for _, _, t in blocks]
    res = pipe(texts, list(names), threshold=0.0, batch_size=8)
    for (prog, bid, _), r in zip(blocks, res):
        p = {k: 0.0 for k in LABELS}
        for x in r: p[names[x["label"]]] = float(x["score"])
        labels.setdefault(prog, {})[bid] = p
json.dump(labels, open(os.path.join(out, "labels.json"), "w"))
print(f"{mid}: {len(blocks)} blocks in {time.time() - t0:.0f}s on CPU")
