"""Projects, folder / synced-Drive import, and recommended settings."""
import io, json, os, time, uuid, zipfile
from pathlib import Path
from fastapi import APIRouter, HTTPException
from . import engine as E, nbimport

router = APIRouter(prefix="/api")
PF = E.ROOT / "projects.json"; EXT = (".csv", ".tsv", ".txt", ".json", ".jsonl", ".zip", ".ipynb"); IMG = (".png", ".jpg", ".jpeg", ".bmp"); LIMIT = 500_000_000

def _projects(): return json.loads(PF.read_text(encoding="utf-8")) if PF.exists() else []

@router.get("/storage")
def storage(): return {"dir": str(E.ROOT.parent)}

@router.post("/storage")
def set_storage(body: dict):
    d = Path(str(body.get("dir", ""))).expanduser()
    if not d.is_absolute(): raise HTTPException(400, "Enter a full path, such as D:/ElizaData")
    try: d.mkdir(parents=True, exist_ok=True); (d / ".write").write_text("ok"); (d / ".write").unlink()
    except OSError as e: raise HTTPException(400, f"Cannot write there: {e}")
    (E._home() / "storage.json").write_text(json.dumps({"dir": str(d)}), encoding="utf-8"); return {"ok": True}

@router.get("/projects")
def projects(): return _projects()

@router.post("/projects")
def create(body: dict):
    name = str(body.get("name", "")).strip()[:80]
    if not name: raise HTTPException(400, "Give the project a name")
    p = {"id": uuid.uuid4().hex[:8], "name": name, "goal": str(body.get("goal", ""))[:1000], "created": time.time()}
    PF.write_text(json.dumps(_projects() + [p]), encoding="utf-8"); return p

@router.delete("/projects/{i}")
def delete(i: str):
    PF.write_text(json.dumps([p for p in _projects() if p["id"] != i]), encoding="utf-8"); return {"ok": True}

def _roots():
    h = Path.home(); c = [h / "Google Drive", h / "OneDrive", h / "Dropbox", h]
    c += list((h / "Library" / "CloudStorage").glob("*"))
    if os.name == "nt": c = [Path(f"{d}:/My Drive") for d in "DEFGHIJKLMNOPQRSTUVWXYZ"] + c
    return [str(p) for p in c if p.is_dir()]

@router.get("/folders")
def browse(path: str = ""):
    d = Path(path or Path.home()).expanduser()
    if not d.is_dir(): raise HTTPException(400, "Folder not found")
    try: items = sorted(d.iterdir(), key=lambda p: (p.is_file(), p.name.lower()))
    except OSError as e: raise HTTPException(400, f"Cannot open folder: {e}")
    return {"path": str(d), "parent": str(d.parent), "roots": _roots(),
            "items": [{"name": p.name, "path": str(p), "dir": p.is_dir()} for p in items if not p.name.startswith(".") and (p.is_dir() or p.suffix.lower() in EXT)][:500]}

@router.post("/folders/import")
def load(body: dict):
    p = Path(str(body.get("path", ""))); dom = body.get("domain")
    if dom not in E.DOMAINS: raise HTTPException(400, "unknown domain")
    try:
        if p.is_dir():
            if dom != "cv": raise ValueError("Whole folders are imported only for Computer Vision (one sub-folder per class)")
            files = [f for f in sorted(p.glob("*/*")) if f.suffix.lower() in IMG]
        elif p.is_file() and p.suffix.lower() in EXT: files = [p]
        else: raise ValueError("Unsupported file type")
        if sum(f.stat().st_size for f in files) > LIMIT: raise ValueError("Larger than 500 MB")
        if p.suffix.lower() == ".ipynb": return {"kind": "notebook", "name": nbimport.save(p.name, p.read_bytes())["name"]}
        if p.is_dir():
            b = io.BytesIO()
            with zipfile.ZipFile(b, "w") as z:
                for f in files: z.write(f, f"{f.parent.name}/{f.name}")
            d = E.build_ds(dom, p.name, "train", "folder.zip", b.getvalue())
        else: d = E.build_ds(dom, p.name, "train", p.name, p.read_bytes())
    except HTTPException: raise
    except Exception as e: raise HTTPException(400, f"Could not import: {e}")
    return {"kind": "dataset", "id": d["id"], "name": d["name"]}

@router.get("/recommend/{ds}")
def recommend(ds: str, model: str = ""):
    info = E._idx_read().get(ds)
    if not info: raise HTTPException(404, "unknown dataset")
    d = E.load_ds(ds); m = d["meta"]; dom = d["domain"]; n = m["n"]; small = min(m["classes"].values()); skew = max(m["classes"].values()) / max(small, 1)
    why, pre, feats, params = [], [], [], {}
    if model not in E.DOMAIN_MODELS[dom]: model = {"nlp": "linear_svc", "cv": "logreg", "tabular": "rf"}[dom]; why.append(f"{model}: a fast, strong baseline to beat first.")
    tf = model in E.TF_NAMES
    if tf:
        params = {"epochs": 3 if n < 20000 else 2, "batch_size": 16, "lr": 2e-5 if dom == "nlp" else 5e-5, "class_weights": skew > 2}
        if dom == "nlp":
            params["max_length"] = int(min(512, max(64, -(-m["max_words"] * 1.4 // 32) * 32))); why.append(f"max_length {params['max_length']} from the longest text ({m['max_words']} words).")
        if skew > 2: why.append(f"Class weights on: imbalance is {skew:.1f}:1.")
    elif dom == "nlp":
        pre = [{"name": "lowercase"}, {"name": "normalize_urls"}]
        feats = [{"name": "tfidf", "params": {"ngram": "1,2", "min_df": 2 if n > 1000 else 1}}]; why.append("TF-IDF with word 1-2 grams suits classic text models.")
    elif dom == "cv":
        pre = [{"name": "resize", "params": {"size": 64}}]; feats = [{"name": "hog"}]; why.append("Resize to 64 px so HOG features have one length.")
    else:
        feats = [{"name": "standard"}]; why.append("Standardised columns keep scale-sensitive models fair.")
        if model == "rf": params = {"n_estimators": 300}
    if n < 2000 and small >= 2: k = min(5, small); protocol = {"type": "kfold", "k": k}; why.append(f"{k}-fold CV: {n} samples are too few for one reliable split.")
    else: protocol = {"type": "holdout"}; why.append("A single hold-out split is adequate at this size.")
    hpo = "none" if tf or small < 5 else "grid"
    if hpo == "grid": why.append("Small grid search, tuned inside the training data only.")
    return {"spec": {"preprocess": pre, "features": feats, "model": {"name": model, "params": params}, "protocol": protocol, "hpo": {"method": hpo}}, "why": why}

# ---- Dataset export / import (.npz, plain arrays, no pickle) ----
import zipfile
import numpy as np
from fastapi import UploadFile, File
from fastapi.responses import FileResponse

@router.get("/datasets/{i}/export")
def export_ds(i: str):
    if i not in E._idx_read(): raise HTTPException(404, "unknown dataset")
    E.load_ds(i)                                              # converts an old pickle file first, if needed
    p = E._npz(i)
    if not p.exists(): raise HTTPException(400, "This dataset cannot be stored in the safe format, so it cannot be exported")
    return FileResponse(p, filename=f"{E.load_ds(i)['name']}.eliza-dataset.npz".replace("/", "_"), media_type="application/octet-stream")

@router.post("/datasets/import")
async def import_ds(file: UploadFile = File(...)):
    raw = await file.read()
    if len(raw) > LIMIT: raise HTTPException(413, "Larger than 500 MB")
    try:
        if sum(x.file_size for x in zipfile.ZipFile(io.BytesIO(raw)).infolist()) > 2_000_000_000: raise ValueError("expands to more than 2 GB")
        with np.load(io.BytesIO(raw), allow_pickle=False) as z: d = E.unpack_ds(z)
        assert d["domain"] in E.DOMAINS and d["role"] in ("train", "test") and int(d["meta"]["n"]) == len(d["y"]) == len(d["X"]) and str(d["name"])
        if E.dhash(d["X"], d["y"]) != d.get("hash"): raise ValueError("the content does not match its fingerprint (damaged or edited)")
    except Exception as e: raise HTTPException(400, f"Not a valid ELIZA Lab dataset file: {e}")
    for k, v in E._idx_read().items():
        if v.get("hash") == d["hash"] and v["domain"] == d["domain"] and v["role"] == d["role"] and E.has_ds(k): return {"id": k, "name": v["name"], "deduplicated": True}
    d.pop("id", None); return {"id": E.save_ds(d), "name": d["name"], "deduplicated": False}
