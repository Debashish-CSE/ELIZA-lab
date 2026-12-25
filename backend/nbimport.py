"""Import .ipynb notebooks into searchable records. Code is parsed statically and never executed.
'recorded' = read from saved outputs; 'inferred' = deduced from source code."""
import ast, json, re, time, uuid
from fastapi import APIRouter, UploadFile, File, HTTPException
from fastapi.responses import FileResponse
from . import engine as E, paper as PP

DIR = E.ROOT / "notebooks"; DIR.mkdir(parents=True, exist_ok=True)
router = APIRouter(prefix="/api/notebooks")
HP = re.compile(r"(lr|learning_rate|epochs?|batch|seed|random_state|dropout|weight_decay|max_len|max_length|n_estimators|max_depth|hidden|layers|test_size|warmup|optimizer|momentum|alpha|gamma|^C$|^k$|^r$|folds?|splits|model_name|model_id|checkpoint|image_size|img_size|num_)", re.I)
METRIC = re.compile(r"\b((?:train|val|valid|validation|test|eval)?[ _-]?(?:accuracy|acc|loss|f1(?:[ _-]score)?|precision|recall|auc|roc[_ -]auc|rmse|mae|mse|r2|bleu|rouge[\w-]*|map|iou|dice|perplexity))['\"]?\s*[:=]\s*(-?\d+(?:\.\d+)?(?:e-?\d+)?)\s*(%?)", re.I)
LOADERS = ("read_csv", "read_json", "read_excel", "read_parquet", "load_dataset", "ImageFolder", "image_dataset_from_directory")
PREP = re.compile(r"(dropna|fillna|drop_duplicates|train_test_split|Scaler|Encoder|Vectorizer|Tokenizer|Resize|Normalize|Crop|Flip|Rotation|SMOTE|PCA|lower$|map$|get_dummies)")
MODEL = re.compile(r"(Classifier|Regressor|Regression|SVC|SVM|NB$|ForSequence|ForCausal|ForImage|ForToken|AutoModel|Sequential|Conv\dd|LSTM|GRU|Transformer|ResNet|resnet\d|YOLO|LoraConfig|TrainingArguments)")

def _s(x): return "".join(x) if isinstance(x, list) else str(x or "")
def _name(f): return f.id if isinstance(f, ast.Name) else f"{_name(f.value)}.{f.attr}" if isinstance(f, ast.Attribute) else ""
def _lit(v):
    try: return ast.literal_eval(v)
    except Exception: return None
def _uniq(rows): return list({json.dumps(r, default=str, sort_keys=True): r for r in rows}.values())

def scan(src, n, R):
    clean = "\n".join(re.sub(r"^(\s*)[%!].*", r"\1pass", l) for l in src.split("\n"))
    try: tree = ast.parse(clean)
    except SyntaxError as e: R["warnings"].append(f"Cell {n}: could not parse code ({e.msg})"); return
    def param(k, v):
        val = _lit(v)
        if HP.search(k) and isinstance(val, (int, float, str, bool, list, tuple)): R["params"].append({"name": k, "value": val, "cell": n})
    for node in ast.walk(tree):
        if isinstance(node, (ast.Import, ast.ImportFrom)):
            mods = [node.module or ""] if isinstance(node, ast.ImportFrom) else [a.name for a in node.names]
            R["libraries"] += [m.split(".")[0] for m in mods if m]
        elif isinstance(node, ast.Assign):
            for t in node.targets:
                if isinstance(t, ast.Name): param(t.id, node.value)
            if isinstance(node.value, ast.Dict):
                for k, v in zip(node.value.keys, node.value.values):
                    if isinstance(_lit(k), str): param(_lit(k), v)
        elif isinstance(node, ast.Call):
            full = _name(node.func); last = full.split(".")[-1]
            for k in node.keywords:
                if k.arg: param(k.arg, k.value)
            code = (ast.get_source_segment(clean, node) or full)[:240]; item = {"name": last, "code": code, "cell": n}
            if last in LOADERS or (last == "from_pretrained" and "Model" not in full): R["datasets" if last in LOADERS else "preprocessing"].append(item)
            elif PREP.search(last): R["preprocessing"].append(item)
            if MODEL.search(full): R["models"].append(item)

def extract(nb):
    cells = nb.get("cells") or [c for w in nb.get("worksheets", []) for c in w.get("cells", [])]
    R = {k: [] for k in ("cells", "params", "libraries", "datasets", "preprocessing", "models", "metrics", "errors", "warnings")}
    for n, c in enumerate(cells, 1):
        src = _s(c.get("source", c.get("input"))); kind = c.get("cell_type"); count = c.get("execution_count"); outs = []
        if kind == "code":
            scan(src, n, R)
            for o in c.get("outputs", []):
                if o.get("output_type") == "error":
                    R["errors"].append({"cell": n, "name": o.get("ename"), "message": str(o.get("evalue"))[:500]}); continue
                d = o.get("data", {}); text = _s(o.get("text", d.get("text/plain")))
                img = next((f"data:{m};base64,{_s(d[m]).strip()}" for m in ("image/png", "image/jpeg") if m in d), None)
                if img: outs.append({"image": img})
                if text:
                    outs.append({"text": text[:6000], "table": "text/html" in d and "<table" in _s(d["text/html"])})
                    for m in METRIC.finditer(text):
                        R["metrics"].append({"name": m[1].strip().lower(), "value": float(m[2]), "percent": bool(m[3]), "cell": n})
        R["cells"].append({"n": n, "type": kind, "count": count, "source": src, "outputs": outs})
    ran = [c["count"] for c in R["cells"] if c["count"]]
    if ran != sorted(ran): R["warnings"].append("Cells were run out of order, so a top-to-bottom rerun may give different results.")
    if any(c["type"] == "code" and c["source"].strip() and not c["count"] for c in R["cells"]): R["warnings"].append("Some code cells have no execution count (never run, or counts were cleared).")
    for k in ("params", "datasets", "preprocessing", "models"): R[k] = _uniq(R[k])
    R["libraries"] = sorted(set(R["libraries"]))
    return R

def _path(i, ext="json"):
    if not re.fullmatch(r"[0-9a-f]{8}", i): raise HTTPException(400, "bad id")
    p = DIR / f"{i}.{ext}"
    if not p.exists(): raise HTTPException(404, "unknown notebook")
    return p

@router.post("")
async def upload(file: UploadFile = File(...)):
    return save(file.filename, await file.read())

def save(name, raw):
    if len(raw) > 50_000_000: raise HTTPException(413, "Notebook is larger than 50 MB")
    try: R = extract(json.loads(raw.decode("utf-8-sig")))
    except Exception as e: raise HTTPException(400, f"Not a readable .ipynb file: {e}")
    if not R["cells"]: raise HTTPException(400, "The notebook has no cells")
    i = uuid.uuid4().hex[:8]; R.update(id=i, name=name, created=time.time())
    (DIR / f"{i}.ipynb").write_bytes(raw); (DIR / f"{i}.json").write_text(json.dumps(R), encoding="utf-8")
    return R

@router.get("")
def listing(q: str = ""):
    out = []
    for p in DIR.glob("*.json"):
        R = json.loads(p.read_text(encoding="utf-8"))
        hay = " ".join([R["name"], *R["libraries"], *(c["source"] for c in R["cells"]), *(f"{x['name']}={x['value']}" for x in R["params"])]).lower()
        if q.lower() in hay: out.append({"id": R["id"], "name": R["name"], "created": R["created"], **{k: len(R[k]) for k in ("cells", "metrics", "errors")}})
    return sorted(out, key=lambda r: -r["created"])

@router.get("/{i}")
def one(i: str): return json.loads(_path(i).read_text(encoding="utf-8"))

@router.get("/{i}/original")
def original(i: str): return FileResponse(_path(i, "ipynb"), filename=one(i)["name"])

@router.delete("/{i}")
def remove(i: str):
    _path(i).unlink(); (DIR / f"{i}.ipynb").unlink(missing_ok=True); return {"ok": True}

# ---- Reproduce a notebook: build a workflow from its code, compare a run with its recorded metrics ----
def _text(R): return "\n".join(c["source"] for c in R["cells"] if c["source"].strip())

@router.post("/{i}/plan")
def plan(i: str, body: dict): return PP.make_plan(_text(one(i)), body.get("domain", "nlp"))

@router.post("/{i}/claims")
def claims(i: str):
    out = []
    for m in one(i)["metrics"]:
        if m["name"].startswith("train"): continue          # training-set scores are not what a reproduction should match
        q = f"recorded in cell {m['cell']}: {m['name']} = {m['value']}{'%' if m['percent'] else ''}"; c = PP._claim(m["name"], m["value"], m["percent"], q, q)
        if c: out.append(c)
    seen = set(); return {"source": "recorded outputs", "claims": [c for c in out if (c["key"], c["value"]) not in seen and not seen.add((c["key"], c["value"]))][:30]}

@router.post("/{i}/scorecard")
def scorecard(i: str, body: dict): _path(i); return PP.score(body.get("run_id"), body.get("claims", []))
