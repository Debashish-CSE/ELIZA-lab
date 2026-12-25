import os, json, re, math, platform, threading
import numpy as np, pandas as pd
from pathlib import Path
from fastapi import FastAPI, UploadFile, File, Form, HTTPException, Request
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse, JSONResponse, PlainTextResponse, Response
from pydantic import BaseModel
from . import engine as E, assistant as A, notebook as NB, runner as RN, nbimport, workspace, rag, paper, capsule, eda, plugins, advisor, deploy, resources, environment

def _clean(o):
    if isinstance(o, float): return o if math.isfinite(o) else None
    if isinstance(o, dict): return {k: _clean(v) for k, v in o.items()}
    if isinstance(o, (list, tuple)): return [_clean(v) for v in o]
    return o
class SafeJSON(JSONResponse):      # NaN/inf (e.g. undefined p-values) become null instead of a 500 error
    def render(self, content): return json.dumps(_clean(content), ensure_ascii=False, separators=(",", ":")).encode()

app = FastAPI(title="ELIZA Lab", default_response_class=SafeJSON)
ALLOWED = ["tauri://localhost", "http://tauri.localhost", "https://tauri.localhost", "http://localhost:5173", "http://127.0.0.1:5173"]
app.add_middleware(CORSMiddleware, allow_origins=ALLOWED, allow_methods=["*"], allow_headers=["*"])

@app.middleware("http")
async def origin_guard(request: Request, call_next):   # a local API must not be drivable from arbitrary websites
    o = request.headers.get("origin")
    if o and o not in ALLOWED: return JSONResponse({"detail": "origin not allowed"}, status_code=403)
    h = (request.headers.get("host") or "").lower(); name = h[:h.index("]") + 1] if h.startswith("[") and "]" in h else h.split(":")[0]
    # Host check stops DNS rebinding: a page on evil.com that resolves to 127.0.0.1 sends no Origin on same-origin GETs, but its Host is not ours
    if name not in ("127.0.0.1", "localhost", "[::1]") and not (name == "testserver" and os.environ.get("ELIZA_TESTING") == "1"): return JSONResponse({"detail": "host not allowed"}, status_code=403)
    return await call_next(request)

def vid(x):
    if not re.fullmatch(r"[0-9a-f]{8}", x): raise HTTPException(400, "bad id")
    return x

app.include_router(nbimport.router)
app.include_router(workspace.router)
app.include_router(rag.router)
app.include_router(paper.router)
app.include_router(capsule.router)
app.include_router(eda.router)
app.include_router(plugins.router)
app.include_router(advisor.router)
app.include_router(deploy.router)
app.include_router(resources.router)
app.include_router(environment.router)

@app.get("/api/health")
def health(): return {"ok": True}

@app.get("/api/system")
def system():
    from .transformers_ml import device_info
    return {"python": platform.python_version(), "os": platform.platform(), "cpus": os.cpu_count(), **device_info()}

def _warm():
    """Importing PyTorch takes seconds (about 30 s on a cold disk). Do it in the background shortly after start, so the Settings page and the first deep-learning run do not wait for it."""
    try:
        from .transformers_ml import device_info; device_info()
    except Exception: pass

@app.on_event("startup")
def _warm_later():
    t = threading.Timer(5.0, _warm); t.daemon = True; t.start()

@app.get("/api/catalog")
def catalog(): return E.catalog()

@app.get("/api/datasets")
def datasets(): return E.list_ds()

@app.post("/api/datasets")
async def upload(file: UploadFile = File(...), domain: str = Form(...), role: str = Form("train"), name: str = Form(""), col1: str = Form(""), col2: str = Form(""), max_side: int = Form(128)):
    try: d = E.build_ds(domain, name or file.filename, role, file.filename, await file.read(), col1, col2, max_side)
    except Exception as e: raise HTTPException(400, f"Could not read dataset: {e}")
    return {"id": d["id"], "meta": d["meta"], "deduplicated": bool(d.get("deduplicated"))}

@app.post("/api/datasets/demo/{domain}")
def demo(domain: str):
    if domain not in E.DOMAINS: raise HTTPException(400, "unknown domain")
    d = E.demo(domain); return {"id": d["id"], "meta": d["meta"]}

@app.get("/api/datasets/{i}")
def inspect(i: str):
    d = E.load_ds(vid(i)); return {"id": i, "name": d["name"], "domain": d["domain"], "role": d["role"], "meta": d["meta"]}

@app.post("/api/run")
def run(spec: dict):
    if spec.get("domain") not in E.DOMAINS or not spec.get("train_id"): raise HTTPException(400, "domain and train_id are required")
    for k in ("train_id", "test_id"):
        if spec.get(k): vid(str(spec[k]))      # ids become file paths of pickles
    return {"run_id": RN.start(spec)}

@app.get("/api/runs")
def runs(limit: int = 300): return [{k: v for k, v in r.items() if k != "log"} for r in RN.all_runs(max(1, min(limit, 5000)))]

@app.get("/api/runs/{rid}")
def run_status(rid: str):
    r = RN.get_run(vid(rid))
    if not r: raise HTTPException(404, "unknown run")
    return r

@app.post("/api/runs/{rid}/cancel")
def cancel(rid: str):
    if vid(rid) in RN.RUNS: RN.RUNS[rid]["cancel"] = True
    return {"ok": True}

@app.post("/api/runs/{rid}/rerun")
def rerun(rid: str, body: dict | None = None):
    R = RN.get_run(vid(rid))
    if not R: raise HTTPException(404, "unknown run")
    spec = json.loads(json.dumps(R["spec"])); spec.pop("resume", None)
    if (body or {}).get("resume") and R.get("resumable"): spec["resume"] = rid          # continue from the last finished epoch
    return {"run_id": RN.start(spec)}

@app.post("/api/runs/{rid}/note")
def note(rid: str, body: dict):
    if not RN.get_run(vid(rid)): raise HTTPException(404, "unknown run")
    RN.set_note(rid, str(body.get("note", ""))[:5000]); return {"ok": True}

@app.get("/api/runs/{rid}/report", response_class=PlainTextResponse)
def report(rid: str):
    r = RN.get_run(vid(rid))
    if not r: raise HTTPException(404, "unknown run")
    s, x = r["spec"], r.get("result"); pr = s.get("protocol") or {"type": "holdout"}
    L = [f"# Experiment {rid}", "", f"- Domain: {s['domain']}  - Seed: {s.get('seed', 42)}  - Protocol: `{json.dumps(pr)}`", f"- Preprocessing: {' -> '.join(p['name'] for p in s.get('preprocess', [])) or 'none'}",
         f"- Features: {', '.join(f['name'] for f in s.get('features', [])) or 'n/a'}", f"- Model: {s['model']['name']}  params: `{json.dumps(s['model'].get('params', {}))}`", f"- Optimization: {s.get('hpo', {}).get('method', 'none')}", f"- Training time: {r.get('train_seconds')} s  - GPU peak: {r.get('gpu_peak_mb')} MB", ""]
    if r.get("note"): L += ["## Notes", "", r["note"], ""]
    if x:
        ms = ("accuracy", "balanced_accuracy", "precision", "recall", "f1", "mcc", "kappa", "roc_auc", "ece", "brier"); fm = lambda k: f"{x[k]:.4f}" + (f" ± {x['std'][k]:.4f}" if x.get("std") else "")
        L += ["## Metrics", "", "| metric | value |", "|---|---|"] + [f"| {k} | {fm(k)} |" for k in ms if k in x]
        if x.get("ci95") and not x.get("std"): L += ["", "95% bootstrap CI: " + ", ".join(f"{k} [{v[0]:.3f}, {v[1]:.3f}]" for k, v in x["ci95"].items())]
        L += ["", "## Per-class", "", "| class | precision | recall | F1 | support |", "|---|---|---|---|---|"] + [f"| {c['label']} | {c['precision']:.3f} | {c['recall']:.3f} | {c['f1']:.3f} | {c['support']} |" for c in x["per_class"]]
        L += ["", "## Confusion matrix", "", "| true \\ pred | " + " | ".join(x["labels"]) + " |", "|---" * (len(x["labels"]) + 1) + "|"] + [f"| {l} | " + " | ".join(map(str, row)) + " |" for l, row in zip(x["labels"], x["confusion"])]
    for w in r.get("warnings") or []: L += ["", f"> WARNING: {w}"]
    if r.get("analysis"): L += ["", f"## Analysis: {r['analysis']['type']}", "", "```", *[json.dumps(row) for row in r["analysis"]["rows"]], "```"]
    if r.get("hpo"): L += ["", "## Hyper-parameter search", "", f"Best: `{json.dumps(r['hpo']['best_params'])}` (score {r['hpo']['best_cv_f1']:.4f})"]
    L += ["", "## Environment", "", "```", json.dumps(r.get("env", {}), indent=1), "```", "", "## Reproduce", "", "```json", json.dumps(s, indent=1), "```", "", "## Log", "", "```", *r.get("log", []), "```"]
    return "\n".join(L)

@app.get("/api/runs/{rid}/spec")
def spec_of(rid: str):
    r = RN.get_run(vid(rid))
    if not r: raise HTTPException(404, "unknown run")
    return r["spec"]

@app.get("/api/runs/{rid}/{what}")
def download(rid: str, what: str):
    f = E.RUN_DIR / {"features": f"{rid}_features.tsv", "featuremap": f"{rid}_feature_map.txt", "json": f"{rid}.json"}.get(what, "x")
    if not f.exists(): raise HTTPException(404, "not available")
    return FileResponse(f, filename=f.name)

@app.get("/api/compare")
def compare(a: str, b: str): return RN.compare(vid(a), vid(b))

def _ids(ids): return [vid(i) for i in ids.split(",") if i] or [r["id"] for r in RN.all_runs() if r.get("result")]

@app.get("/api/export/latex", response_class=PlainTextResponse)
def export_latex(ids: str = ""): return RN.latex(_ids(ids))

@app.get("/api/export/csv")
def export_csv(ids: str = ""): return Response(RN.csv_table(_ids(ids)), media_type="text/csv", headers={"Content-Disposition": 'attachment; filename="eliza_lab_results.csv"'})

@app.get("/api/notebook")
def notebook(ids: str = ""):
    runs = [RN.get_run(i) for i in _ids(ids)]; runs = [r for r in runs if r and r.get("result")]
    try: nb = NB.build(runs)
    except Exception as e: raise HTTPException(400, str(e))
    return Response(json.dumps(nb, indent=1), media_type="application/x-ipynb+json", headers={"Content-Disposition": 'attachment; filename="eliza_lab_research.ipynb"'})

@app.get("/api/models")
def models(): return E.list_models()

def _images(name, raw):
    import io, zipfile
    from PIL import Image
    ms = 128
    def load(b): im = Image.open(io.BytesIO(b)).convert("RGB"); im.thumbnail((ms, ms)); return np.asarray(im)
    if name.lower().endswith(".zip"):
        z = zipfile.ZipFile(io.BytesIO(raw)); n = [x for x in z.namelist() if x.lower().endswith((".png", ".jpg", ".jpeg", ".bmp"))]
        return n, [load(z.read(x)) for x in n]
    return [name], [load(raw)]

def _out(names, preds): return {"n": len(preds), "predictions": [{"name": n, **p} for n, p in zip(names, preds)]}

@app.post("/api/models/{mid}/predict")
def predict(mid: str, body: dict):
    try:
        vid(mid)
        if "texts" in body: X = [str(t) for t in body["texts"]]; names = [t[:60] for t in X]
        else: X = np.asarray(body["rows"], float); names = [f"row {i}" for i in range(len(X))]
        return _out(names, E.predict_items(mid, X))
    except HTTPException: raise
    except Exception as e: raise HTTPException(400, f"Prediction failed: {e}")

@app.post("/api/models/{mid}/predict_file")
async def predict_file(mid: str, file: UploadFile = File(...), col: str = Form("")):
    try:
        vid(mid); meta = json.loads((E.ROOT / "models" / mid / "meta.json").read_text()); dom = meta["domain"]; raw = await file.read()
        if dom == "cv": names, X = _images(file.filename, raw)
        else:
            df = E.read_table(file.filename, raw)
            if dom == "nlp":
                c = col if col in df.columns else E.guess(list(df.columns), ["text", "content", "sentence"], df.columns[0]); X = df[c].fillna("").astype(str).tolist(); names = [t[:60] for t in X]
            else:
                if col in df.columns: df = df.drop(columns=[col])
                X = E.prep_tabular(df, meta.get("schema")); names = [f"row {i}" for i in range(len(X))]
        return _out(names, E.predict_items(mid, X))
    except HTTPException: raise
    except Exception as e: raise HTTPException(400, f"Prediction failed: {e}")

class Chat(BaseModel):
    message: str
    context: dict = {}

@app.get("/api/chat/suggestions")
def chat_suggestions(domain: str = "nlp", runs: int = 0, datasets: int = 0): return A.suggestions(domain, runs, datasets)

@app.post("/api/chat")
def chat(c: Chat): return A.chat(c.message, c.context)

@app.get("/api/assistant")
def assistant_get():
    c = A.get_cfg(); return {"provider": c["provider"], "model": c["model"], "base_url": c["base_url"], "has_key": bool(c["api_key"]), "state": A.STATE, "builtin_models": A.BUILTIN_MODELS}

@app.post("/api/assistant")
def assistant_set(body: dict):
    c = A.set_cfg(body)
    if c["provider"] == "builtin": A.start_builtin(c["model"])
    return assistant_get()

@app.post("/api/assistant/models")
def assistant_models(body: dict):
    cfg = A.get_cfg(); base = str(body.get("base_url") or cfg["base_url"]).strip(); prov = body.get("provider") or cfg["provider"]
    if prov not in ("openai", "ollama") or not base.startswith(("http://", "https://")): raise HTTPException(400, "Choose an API or Ollama provider first")
    same = base.rstrip("/") == str(cfg["base_url"]).rstrip("/")
    key = body.get("api_key") or (cfg["api_key"] if same else "")          # a saved key is only ever sent to the address it was saved for
    try: return A.list_models(prov, base, key)
    except RuntimeError as e: raise HTTPException(400, str(e))

@app.post("/api/assistant/test")
def assistant_test():
    c = A.get_cfg()
    if c["provider"] == "rules": return {"ok": True, "reply": "Basic mode needs no setup."}
    try: return {"ok": True, "reply": A.llm(c, [{"role": "user", "content": "Reply with the single word: ok"}])[:200]}
    except A.Loading as e: return {"ok": False, "reply": str(e)}
    except Exception as e: return {"ok": False, "reply": str(e)}
