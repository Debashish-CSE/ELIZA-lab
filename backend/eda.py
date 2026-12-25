"""Automatic data exploration: findings a researcher should know before choosing a model."""
import base64, io, re
from collections import Counter
import numpy as np
from fastapi import APIRouter, HTTPException
from PIL import Image
from sklearn.feature_extraction.text import ENGLISH_STOP_WORDS as SW
from . import engine as E

router = APIRouter(prefix="/api/datasets")
def _hist(v, bins=10):
    h, e = np.histogram(v, bins=bins); f = ".0f" if e[-1] - e[0] >= bins else ".1f"; return [{"range": f"{e[i]:{f}}-{e[i + 1]:{f}}", "count": int(h[i])} for i in range(len(h))]

def text(X, y, find):
    L = np.array([len(t.split()) for t in X]); cls = sorted(set(y)); tok = [set(re.findall(r"[a-z']{3,}", t.lower())) - SW for t in X]
    df = Counter(w for s in tok for w in s); per = {c: Counter(w for s, l in zip(tok, y) if l == c for w in s) for c in cls}
    pure = sorted(((w, n, max(cls, key=lambda c: per[c][w])) for w, n in df.items() if n >= max(8, 0.02 * len(X)) and max(per[c][w] for c in cls) == n), key=lambda t: -t[1])[:8]
    if pure: find("info", "Words that appear only in one class: " + ", ".join(f"'{w}' ({c})" for w, _, c in pure) + ". Fine if they are the real signal; a problem if they are artefacts such as source names or boilerplate.")
    if np.median(L) < 5: find("info", f"Texts are very short (median {int(np.median(L))} words); character n-grams or a pretrained model usually help.")
    if np.percentile(L, 90) > 300: find("info", f"10% of texts exceed {int(np.percentile(L, 90))} words; transformer models will truncate them. Consider chunking or a long-context model.")
    if (L == 0).any(): find("warn", f"{int((L == 0).sum())} empty texts.")
    return {"histogram": _hist(L), "hist_label": "Words per text", "top_words": {c: [{"word": w, "count": n} for w, n in per[c].most_common(10)] for c in cls},
            "samples": [{"text": t[:220], "label": str(l)} for t, l in list(zip(X, y))[:6]], "vocabulary": len(df)}

def table(d, X, y, find):
    X = np.asarray(X, float); cols = (d.get("schema") or {}).get("columns") or [f"f{i}" for i in range(X.shape[1])]; yi = np.unique(y, return_inverse=True)[1].astype(float)
    sd = X.std(0); ok = sd > 0
    if (~ok).any(): find("warn", f"{int((~ok).sum())} constant columns carry no information: " + ", ".join(np.array(cols)[~ok][:6]))
    Z = (X[:, ok] - X[:, ok].mean(0)) / sd[ok]; names = np.array(cols)[ok]; r = Z.T @ ((yi - yi.mean()) / max(yi.std(), 1e-12)) / len(yi)
    top = sorted(zip(names, r), key=lambda t: -abs(t[1]))[:10]
    if top and abs(top[0][1]) > 0.95: find("warn", f"'{top[0][0]}' correlates {top[0][1]:.2f} with the label: possible target leakage.")
    pairs = []
    if 1 < len(names) <= 300:
        C = np.corrcoef(Z.T); i, j = np.where(np.triu(np.abs(C), 1) > 0.95); pairs = [{"a": names[a], "b": names[b], "r": round(float(C[a, b]), 3)} for a, b in list(zip(i, j))[:10]]
        if pairs: find("info", f"{len(pairs)} near-duplicate column pairs (|r| > 0.95); linear models may be unstable, trees are fine.")
    out = (np.abs(Z) > 4).mean(0); worst = [(n, o) for n, o in sorted(zip(names, out), key=lambda t: -t[1])[:3] if o > 0.01]
    if worst: find("info", "Many extreme values in " + ", ".join(f"{n} ({o:.0%})" for n, o in worst) + ": consider robust scaling or tree models.")
    return {"label_correlation": [{"column": n, "r": round(float(v), 3)} for n, v in top], "correlated_pairs": pairs, "columns": len(cols),
            "samples": [{c: round(float(v), 3) for c, v in zip(cols[:10], row[:10])} for row in X[:6]]}

def images(X, y, find):
    rng = np.random.default_rng(0); idx = rng.choice(len(X), min(8, len(X)), replace=False); shapes = Counter(tuple(x.shape) for x in X)
    flat = sum(float(x.std()) < 5 for x in X)
    if flat: find("warn", f"{flat} images are almost uniform (very low contrast); they may be blank or corrupt.")
    if min(min(s[:2]) for s in shapes) < 32: find("info", "Some images are smaller than 32 px; fine detail is lost, so prefer pretrained models with upscaling.")
    br = {c: float(np.mean([x.mean() for x, l in zip(X, y) if l == c])) for c in sorted(set(y))}
    if max(br.values()) - min(br.values()) > 40: find("warn", "Average brightness differs strongly between classes; a model may learn lighting, not content.")
    thumbs = []
    for i in idx:
        b = io.BytesIO(); Image.fromarray(np.asarray(X[i], np.uint8)).save(b, "PNG"); thumbs.append({"label": str(y[i]), "src": "data:image/png;base64," + base64.b64encode(b.getvalue()).decode()})
    return {"brightness": {c: round(v, 1) for c, v in br.items()}, "shapes": [{"shape": list(s), "count": n} for s, n in shapes.most_common(5)], "thumbnails": thumbs}

@router.get("/{i}/eda")
def eda(i: str):
    if not E._idx_read().get(i): raise HTTPException(404, "unknown dataset")
    d = E.load_ds(i); X, y = d["X"], np.asarray(d["y"]).astype(str); F = []; find = lambda lvl, t: F.append({"level": lvl, "text": t})
    cls = Counter(y); big, small = max(cls.values()), min(cls.values())
    if big / max(small, 1) > 3: find("warn", f"Classes are imbalanced ({big / max(small, 1):.1f}:1). Report macro-F1, and try class weights or resampling.")
    if small < 10: find("warn", f"The smallest class has {small} samples; use cross-validation and expect unstable scores.")
    if len(y) < 200: find("info", f"Only {len(y)} samples: prefer k-fold validation and simple models.")
    dom = d["domain"]; out = text(X, y, find) if dom == "nlp" else images(X, y, find) if dom == "cv" else table(d, X, y, find)
    for w in d["meta"].get("warnings", []): find("warn", w)
    return {"id": i, "domain": dom, "name": d["name"], "n": len(y), "classes": dict(cls), "findings": F, **out}
