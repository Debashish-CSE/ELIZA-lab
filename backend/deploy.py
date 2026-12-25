"""Deployment package: a model plus a small prediction server, runnable anywhere Python (or Docker) runs."""
import collections, json, os, re, shutil, tempfile, zipfile
import numpy as np
from pathlib import Path
from fastapi import APIRouter, HTTPException
from fastapi.responses import FileResponse
from starlette.background import BackgroundTask
from . import engine as E, plugins as PL

router = APIRouter(prefix="/api/models")
HERE = Path(__file__).resolve().parent

SERVE = '''"""Prediction server for one ELIZA Lab model.   Run:  python -m uvicorn serve:app --host 127.0.0.1 --port 8000"""
import base64, hmac, io, json, os, sys
HERE = os.path.dirname(os.path.abspath(__file__)); os.environ["AIRS_DATA"] = HERE; sys.path.insert(0, HERE)
import numpy as np
from fastapi import FastAPI, Header, HTTPException
from backend import engine as E
from backend import plugins  # noqa: loads bundled plugins, if the model uses any
MID = os.listdir(os.path.join(HERE, "workspace", "models"))[0]
META = json.load(open(os.path.join(HERE, "workspace", "models", MID, "meta.json"), encoding="utf-8"))
_rp = os.path.join(HERE, "workspace", "reference.json"); REF = json.load(open(_rp, encoding="utf-8")) if os.path.exists(_rp) else None
VOCAB = set(REF["vocab"]) if REF and "vocab" in REF else set()
from collections import deque
PRED = {}; TRUTH = {}; _N = [0]     # prediction id -> label, and labels you send back later
OBS = deque(maxlen=5000)       # summary numbers only (length, unknown-word share, column values, brightness, predicted label); raw inputs are never stored
KEY = os.environ.get("ELIZA_API_KEY", "")
if os.environ.get("ELIZA_REQUIRE_KEY") == "1" and not KEY: raise SystemExit("Set ELIZA_API_KEY before starting this server.")
app = FastAPI(title="ELIZA Lab model: " + META["name"])
def _auth(k):
    if KEY and not hmac.compare_digest(k, KEY): raise HTTPException(401, "Missing or wrong X-API-Key")
@app.get("/health")
def health(): return {"ok": True}
@app.get("/info")
def info(x_api_key: str = Header("")):
    _auth(x_api_key); return {"name": META["name"], "domain": META["domain"], "classes": META["classes"], "macro_f1": META.get("f1"), "spec": META["spec"]}
def _psi(edges, exp, vals):
    a = np.clip(np.bincount(np.searchsorted(edges, vals), minlength=len(edges) + 1) / max(len(vals), 1), 1e-4, None); e = np.clip(np.array(exp), 1e-4, None); return float(np.sum((a - e) * np.log(a / e)))
def _lvl(p, lo=0.1, hi=0.25): return "stable" if p < lo else ("moderate shift" if p < hi else "significant shift")
@app.get("/drift")
def drift(x_api_key: str = Header("")):
    _auth(x_api_key); n = len(OBS)
    if not REF: return {"n": n, "status": "no reference: the training dataset was not available when this package was built", "signals": []}
    if n < 30: return {"n": n, "status": "need at least 30 predictions", "signals": []}
    O = list(OBS); sig = []; preds = [o["label"] for o in O]; pr = REF["prior"]
    a = {c: max(preds.count(c) / n, 1e-4) for c in pr}; p = sum((a[c] - max(pr[c], 1e-4)) * np.log(a[c] / max(pr[c], 1e-4)) for c in pr); sig.append({"signal": "predicted class mix vs training labels", "value": round(float(p), 3), "status": _lvl(p)})
    if "len_edges" in REF:
        p = _psi(REF["len_edges"], REF["len_exp"], [o["len"] for o in O]); sig.append({"signal": "text length", "value": round(p, 3), "status": _lvl(p)})
        d = float(np.mean([o["oov"] for o in O])) - REF["oov"]; sig.append({"signal": "share of unfamiliar words (increase)", "value": round(d, 3), "status": _lvl(d, 0.05, 0.15)})
    if "b_edges" in REF:
        p = _psi(REF["b_edges"], REF["b_exp"], [o["b"] for o in O]); sig.append({"signal": "image brightness", "value": round(p, 3), "status": _lvl(p)})
    if "mean" in REF:
        R = np.array([o["row"] for o in O]); z = np.abs(R.mean(0) - np.array(REF["mean"])) / np.maximum(np.array(REF["std"]), 1e-9)
        for i in np.argsort(-z)[:5]: sig.append({"signal": f"column {i} mean shift (in training std units)", "value": round(float(z[i]), 3), "status": _lvl(z[i], 0.5, 1.0)})
    order = ["stable", "moderate shift", "significant shift"]; return {"n": n, "status": max((s["status"] for s in sig), key=order.index), "signals": sig}
@app.post("/feedback")
def feedback(body: dict, x_api_key: str = Header("")):
    _auth(x_api_key); labels = body.get("labels") or {}; ok = 0
    for i, t in labels.items():
        if i in PRED: TRUTH[i] = str(t); ok += 1
    return {"accepted": ok, "unknown_ids": len(labels) - ok}
@app.get("/performance")
def performance(x_api_key: str = Header("")):
    _auth(x_api_key); pairs = [(TRUTH[i], PRED[i]) for i in TRUTH if i in PRED]; n = len(pairs)
    if n < 30: return {"n_labeled": n, "status": "need at least 30 labelled predictions"}
    from sklearn.metrics import f1_score
    y = np.array([p[0] for p in pairs]); q = np.array([p[1] for p in pairs]); f1 = float(f1_score(y, q, average="macro", zero_division=0)); rng = np.random.default_rng(0)
    bs = [f1_score(y[ix], q[ix], average="macro", zero_division=0) for ix in (rng.integers(0, n, n) for _ in range(200))]; lo, hi = (float(v) for v in np.percentile(bs, [2.5, 97.5])); ref = META.get("f1")
    return {"n_labeled": n, "accuracy": round(float((y == q).mean()), 4), "macro_f1": round(f1, 4), "macro_f1_ci95": [round(lo, 4), round(hi, 4)], "research_macro_f1": ref,
            "status": "consistent with the research split" if ref is None or hi >= ref else "significantly lower than the research split"}
@app.post("/predict")
def predict(body: dict, x_api_key: str = Header("")):
    _auth(x_api_key); dom = META["domain"]
    try:
        if dom == "nlp": X = [str(t) for t in body["texts"]]
        elif dom == "cv":
            from PIL import Image
            X = [np.asarray(Image.open(io.BytesIO(base64.b64decode(b))).convert("RGB")) for b in body["images"]]
        elif "records" in body:
            import pandas as pd; X = E.prep_tabular(pd.DataFrame(body["records"]), META.get("schema"))
        else: X = np.asarray(body["rows"], float)
        if len(X) > 1000: raise HTTPException(400, "At most 1000 items per request")
        out = E.predict_items(MID, X)
        for x, o in zip(X, out):
            if dom == "nlp": w = x.lower().split(); OBS.append({"len": len(w), "oov": (sum(t not in VOCAB for t in w) / len(w)) if w else 1.0, "label": str(o["label"])})
            elif dom == "cv": OBS.append({"b": float(np.mean(x)), "label": str(o["label"])})
            else: OBS.append({"row": [float(v) for v in np.asarray(x).ravel()], "label": str(o["label"])})
        ids = []
        for o in out:
            _N[0] += 1; ids.append("p%d" % _N[0]); PRED[ids[-1]] = str(o["label"])
            if len(PRED) > 5000: PRED.pop(next(iter(PRED)))
        return {"predictions": out, "ids": ids}
    except HTTPException: raise
    except Exception as e: raise HTTPException(400, f"Prediction failed: {e}")
'''
DOCKER = '''FROM python:3.12-slim
WORKDIR /app
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt
COPY . .
ENV ELIZA_REQUIRE_KEY=1
EXPOSE 8000
CMD ["python", "-m", "uvicorn", "serve:app", "--host", "0.0.0.0", "--port", "8000"]
'''
FALLBACK_REQ = "fastapi\nuvicorn\nnumpy\npandas\nscipy\nscikit-learn\ncloudpickle\nPillow\nscikit-image\nnltk\nvaderSentiment\nafinn\n"

def _bins(key, v):
    """Decile edges (ties merged) and the training data's own share in each bin: drift is measured against these."""
    e = np.unique(np.percentile(v, range(10, 100, 10))); return {key + "_edges": e.tolist(), key + "_exp": (np.bincount(np.searchsorted(e, v), minlength=len(e) + 1) / len(v)).tolist()}

def reference(meta):
    """Training-data statistics the server compares live inputs against (numbers only, no raw data)."""
    try: d = E.load_ds(meta["spec"]["train_id"])
    except Exception: return None
    X, y = d["X"], [str(v) for v in d["y"]]; ref = {"domain": d["domain"], "prior": {c: y.count(c) / len(y) for c in set(y)}}
    if d["domain"] == "nlp":
        V = {w for w, _ in collections.Counter(w for t in X for w in t.lower().split()).most_common(5000)}; L = [len(t.split()) for t in X]
        ref.update(**_bins("len", L), vocab=sorted(V), oov=float(np.mean([(sum(w not in V for w in t.lower().split()) / max(len(t.split()), 1)) for t in X])))
    elif d["domain"] == "cv": ref.update(**_bins("b", [float(np.mean(x)) for x in X]))
    else: A = np.asarray(X, float); ref.update(mean=A.mean(0).tolist(), std=A.std(0).tolist())
    return ref

@router.get("/{mid}/deploy")
def package(mid: str):
    if not re.fullmatch(r"[0-9a-f]{8}", mid) or not (E.ROOT / "models" / mid / "meta.json").exists(): raise HTTPException(404, "unknown model")
    meta = json.loads((E.ROOT / "models" / mid / "meta.json").read_text()); sp = meta["spec"]
    used = {s["name"] for s in sp.get("preprocess", []) + sp.get("features", [])} | {sp["model"]["name"]}
    plug = [f for f, i in PL.LOADED.items() if used & set(i["steps"]) and not i["error"]]
    req = HERE.parent / "requirements.txt"; fd, tmp = tempfile.mkstemp(suffix=".zip"); os.close(fd)
    with zipfile.ZipFile(tmp, "w", zipfile.ZIP_DEFLATED) as z:
        for p in HERE.glob("*.py"):
            if p.name != "app.py": z.write(p, f"backend/{p.name}")
        for f in (E.ROOT / "models" / mid).rglob("*"):
            if f.is_file(): z.write(f, f"workspace/models/{mid}/{f.relative_to(E.ROOT / 'models' / mid).as_posix()}")
        for f in plug: z.write(PL.DIR / f, f"workspace/plugins/{f}")
        ref = reference(meta)
        if ref: z.writestr("workspace/reference.json", json.dumps(ref))
        z.writestr("serve.py", SERVE); z.writestr("Dockerfile", DOCKER); z.writestr("requirements.txt", req.read_text() if req.exists() else FALLBACK_REQ)
        z.writestr("README.md", f"""# {meta['name']} ({meta['domain']}) - ELIZA Lab deployment package

Macro-F1 on the original test data: {meta.get('f1', 0):.3f}. Classes: {', '.join(map(str, meta['classes']))}.
Model file SHA-256: {meta.get('sha256')}.  Plugins bundled: {', '.join(plug) or 'none'}.

    pip install -r requirements.txt
    python -m uvicorn serve:app --host 127.0.0.1 --port 8000
    curl -s localhost:8000/predict -H "Content-Type: application/json" -d '{{"texts": ["example"]}}'

Docker: `docker build -t model .` then `docker run -p 8000:8000 -e ELIZA_API_KEY=choose-a-secret model` (clients send X-API-Key).
GET `/drift` (with the same key) compares recent inputs and predicted classes with the training data (needs 30+ predictions). It keeps summary numbers in memory only, never raw inputs, and resets on restart.
`/predict` also returns an `id` per prediction. Later send `POST /feedback` with `{{"labels": {{"p1": "true label"}}}}`, and `GET /performance` reports accuracy and macro-F1 with a 95% interval against the research result (30+ labels needed; kept in memory only). Labels you send are only as good as your labelling, and a biased subset gives a biased answer.
Inputs: NLP `texts`, tabular `rows` (numbers) or `records` (column names), images `images` (base64 PNG/JPEG).

Before exposing this to a network: set ELIZA_API_KEY, put it behind HTTPS, and note that the model file is a Python pickle, so only run packages you built yourself.
The metric above comes from the research split; it is not a production guarantee. Monitor real inputs for drift.
""")
    return FileResponse(tmp, filename=f"{meta['name']}_{mid}_deploy.zip", media_type="application/zip", background=BackgroundTask(os.unlink, tmp))
