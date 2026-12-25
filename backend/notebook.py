"""Export runs as a self-contained, executable Jupyter notebook (the full pipeline code is embedded)."""
import ast, json, pprint, time, uuid
from pathlib import Path
from . import engine as E, plugins as PL

SKIP_FN = {"pack_ds", "unpack_ds", "_ps", "_us", "_jd", "_npz", "has_ds", "_home", "_data_root", "save_ds", "load_ds", "list_ds", "build_ds", "finish", "demo", "save_model", "list_models", "predict_items", "_idx_read", "_idx_write", "dhash", "prep_tabular"}
SKIP_VAR = {"ROOT", "RUNS", "DS_DIR", "RUN_DIR", "IDX"}

def toolkit_source():
    src = Path(E.__file__).read_text(); out = []
    for n in ast.parse(src).body:
        seg = ast.get_source_segment(src, n)
        if isinstance(n, ast.Expr): continue
        if isinstance(n, ast.FunctionDef) and n.name in SKIP_FN: continue
        if isinstance(n, ast.Assign):
            names = {t.id for t in n.targets if isinstance(t, ast.Name)} | {e.id for t in n.targets if isinstance(t, ast.Tuple) for e in t.elts}
            if names & SKIP_VAR: continue
        if isinstance(n, ast.Import): seg = seg.replace("cloudpickle, ", "")
        out.append(seg)
    return "\n\n".join(out)

def module_source(path):
    src = Path(path).read_text(); out = []
    for n in ast.parse(src).body:
        if isinstance(n, ast.Expr) or (isinstance(n, ast.ImportFrom) and n.level > 0): continue
        out.append(ast.get_source_segment(src, n))
    return "\n\n".join(out)

PLUGIN_REG = '''import re as _re
class _Feat:
    def __init__(self, inner): self.inner = inner
    def fit(self, X, y=None): self.inner.fit(X, y); return self
    def transform(self, X):
        o = self.inner.transform(X)
        if not hasattr(o, "shape"): o = np.asarray(o, float)
        return o.reshape(-1, 1) if o.ndim == 1 else o
    def names(self): return list(self.inner.names()) if hasattr(self.inner, "names") else []
def _plugin_register(steps):
    for s in steps:
        dom, kind, sid = s["domain"], s["kind"], "x_" + _re.sub(r"\\W", "_", str(s["id"]))
        p = {k: P(v["type"], v["default"], v.get("help", ""), v.get("choices")) for k, v in (s.get("params") or {}).items()}; head = (str(s["label"]), str(s.get("help", "")))
        if kind == "model": MODELS[sid] = (*head, s["builder"], p, s.get("grid") or {}); DOMAIN_MODELS[dom].append(sid)
        else: DOMAINS[dom][{"preprocess": 1, "augment": 2, "feature": 3}[kind]][sid] = (*head, s["fn"] if kind != "feature" else (lambda f=s["factory"], **kw: _Feat(f(**kw))), p)'''

def plugin_cells(runs):
    """Plugin steps are not part of the toolkit, so the notebook carries the plugin code itself."""
    used = {s["name"] for r in runs for s in r["spec"].get("preprocess", []) + r["spec"].get("features", [])} | {r["spec"]["model"]["name"] for r in runs}
    files = [f for f, i in PL.LOADED.items() if used & set(i["steps"]) and not i["error"]]; known = {s for i in PL.LOADED.values() for s in i["steps"]}; cells = []
    missing = sorted(u for u in used if u.startswith("x_") and u not in known)
    if files or missing:
        cells.append(md("## 2b. Plugins\nThese experiments use plugin steps. **Plugin code runs with full access to your computer: read each cell before running it.**" + (f"\n\n> Not exported, the plugin is no longer installed: {', '.join(missing)}. Experiments using them will fail." if missing else "")))
    if files: cells.append(code(PLUGIN_REG, hidden=True))
    for f in files: cells.append(code(f"# Plugin file: {f}  (sha256 {PL.LOADED[f]['sha256'][:16]}...)\n" + (PL.DIR / f).read_text(encoding="utf-8") + "\n\n_plugin_register(STEPS)"))
    return cells

def md(t): return {"id": uuid.uuid4().hex[:12], "cell_type": "markdown", "metadata": {}, "source": t.splitlines(True)}
def code(t, hidden=False):
    return {"id": uuid.uuid4().hex[:12], "cell_type": "code", "metadata": ({"jupyter": {"source_hidden": True}} if hidden else {}), "execution_count": None, "outputs": [], "source": t.splitlines(True)}

DATA_CELL = '''\
# ---- Datasets used by the experiments (edit the paths for your own files) ----
DATASETS = %s

def load_dataset(key):
    c = DATASETS[key]
    if c["demo"] == "nlp":
        rng = np.random.RandomState(0)
        pos = ["this is a great and wonderful result", "I love the amazing support", "fantastic quality, very happy", "excellent work and brilliant ideas"]
        neg = ["this is a terrible and awful result", "I hate the horrible service", "bad quality, very upset", "poor work and dreadful ideas"]
        X, y = [], []
        for i in range(120):
            b = rng.choice(["!!!", "", " #TestTag", " http://x.com"]); lab = i %% 2
            X.append(str(rng.choice(pos if lab else neg)) + str(b)); y.append("Yes" if lab else "No")
        return X, np.array(y)
    if c["demo"] == "cv":
        from sklearn.datasets import load_digits
        D = load_digits(); return [np.stack([(im * 16).astype(np.uint8)] * 3, -1) for im in D.images], D.target.astype(str)
    if c["demo"] == "tabular":
        from sklearn.datasets import load_wine
        D = load_wine(); return D.data, D.target.astype(str)
    raw = open(c["path"], "rb").read(); d = c["domain"]
    if d == "nlp":
        df = read_table(c["path"], raw); return df[c["text_col"]].fillna("").astype(str).tolist(), df[c["label_col"]].astype(str).values
    if d == "cv":    # ZIP of class folders: cat/1.png, dog/2.png ...
        z = zipfile.ZipFile(io.BytesIO(raw)); X, y = [], []
        for n in z.namelist():
            parts = [p for p in n.split("/") if p]
            if len(parts) >= 2 and n.lower().endswith((".png", ".jpg", ".jpeg", ".bmp")):
                im = Image.open(io.BytesIO(z.read(n))).convert("RGB"); im.thumbnail((c.get("max_side", 128),) * 2); X.append(np.asarray(im)); y.append(parts[-2])
        return X, np.array(y)
    df = read_table(c["path"], raw); lc = c.get("label_col") or df.columns[-1]; F = df.drop(columns=[lc])
    F = pd.get_dummies(F.drop(columns=[k for k in F.select_dtypes(exclude="number").columns if F[k].nunique() > 30]), dtype=float)   # one-hot, as in the app
    return F.fillna(F.median(numeric_only=True).fillna(0)).values.astype(float), df[lc].astype(str).values
'''

RUN_CELL = '''\
def run_experiment(spec, verbose=True):
    """Runs the experiment exactly as ELIZA Lab did: protocol, leakage-safe preprocessing/features, model, HPO and statistics."""
    log = print if verbose else (lambda *a: None)
    f = {"ablation": ablation, "learning_curve": learning_curve}.get(spec.get("analysis", "none"), evaluate)
    return f(spec, load_dataset, log, want_model=True)

def show_result(res):
    import matplotlib.pyplot as plt
    r = res["result"]; ks = [k for k in ("accuracy", "balanced_accuracy", "precision", "recall", "f1", "mcc", "kappa", "roc_auc", "ece", "brier") if k in r]
    print({k: (f"{r[k]:.4f} ± {r['std'][k]:.4f}" if r.get("std") else round(r[k], 4)) for k in ks})
    if r.get("ci95") and not r.get("std"): print("95% bootstrap CI:", {k: [round(x, 4) for x in v] for k, v in r["ci95"].items()})
    for w in res.get("warnings") or []: print("WARNING:", w)
    if res.get("hpo"): print("best hyper-parameters:", res["hpo"]["best_params"])
    an = res.get("analysis"); hist = res.get("history")
    if an: display(pd.DataFrame(an["rows"]).round(4))
    n = 1 + bool(hist) + bool(an); fig, ax = plt.subplots(1, n, figsize=(5 * n, 4)); ax = np.atleast_1d(ax)
    cm = np.array(r["confusion"]); lb = r["labels"]; ax[0].imshow(cm, cmap="Blues"); ax[0].set_title("Confusion matrix"); ax[0].set_xticks(range(len(lb)), lb, rotation=45); ax[0].set_yticks(range(len(lb)), lb)
    for (i, j), v in np.ndenumerate(cm): ax[0].text(j, i, v, ha="center", va="center")
    k = 1
    if hist: hd = pd.DataFrame(hist); ax[k].plot(hd["epoch"], hd["train_loss"], label="train loss"); ax[k].plot(hd["epoch"], hd["val_f1"], label="val F1"); ax[k].legend(); ax[k].set_title("Training curve"); k += 1
    if an:
        rows = pd.DataFrame(an["rows"])
        if an["type"] == "ablation": ax[k].barh(rows["variant"], rows["delta_f1"]); ax[k].set_title("Δ macro-F1 vs full pipeline")
        else: ax[k].errorbar(rows["n_train"], rows["f1"], yerr=rows["std"], marker="o"); ax[k].set_title("Learning curve"); ax[k].set_xlabel("training samples"); ax[k].set_ylabel("macro-F1")
    plt.tight_layout(); plt.show()
'''

def methods_text(spec, cat):
    c = cat[spec["domain"]]; pre = [f"{c['preprocess'][s['name']]['label']}" for s in spec.get("preprocess", []) if s["name"] in c["preprocess"]]
    feats = [c["features"][s["name"]]["label"] for s in spec.get("features", []) if s["name"] in c["features"]]
    mi = c["models"][spec["model"]["name"]]; h = spec.get("hpo") or {}
    t = f"- **Preprocessing (in order):** {' → '.join(pre) or 'none'}\n- **Features:** {', '.join(feats) or 'n/a (end-to-end transformer)'}\n- **Model:** {mi['label']} — parameters `{json.dumps(spec['model'].get('params', {}))}`\n"
    t += f"- **Hyper-parameter search:** {h.get('method', 'none')}" + (f" over `{json.dumps(h.get('grid'))}`" if h.get("method", "none") != "none" else "") + "\n"
    pr = spec.get("protocol") or {"type": "holdout"}; pt = {"holdout": "single hold-out split", "kfold": f"stratified {pr.get('k', 5)}-fold cross-validation (preprocessing/features refit inside every fold)", "seeds": f"{pr.get('n_seeds', 5)} repeated random splits"}[pr["type"]]
    return t + f"- **Evaluation:** {pt}; {'separate test set' if spec.get('test_id') else 'test fraction ' + str(spec.get('test_size', .2))}; seed {spec.get('seed', 42)}" + (f"; analysis: **{spec['analysis']}**" if spec.get("analysis", "none") != "none" else "") + "\n"

def build(runs):
    if not runs: raise ValueError("No finished runs to export")
    cat = E.catalog(); specs = {r["id"]: r["spec"] for r in runs}
    rec = {r["id"]: {k: round(r["result"][k], 4) for k in ("accuracy", "precision", "recall", "f1")} for r in runs}
    ds = {}
    for r in runs:
        for k in (r["spec"].get("train_id"), r["spec"].get("test_id")):
            if k and k not in ds:
                try: d = E.load_ds(k); n = d["name"]; dom = d["domain"]
                except Exception: n, dom = f"dataset_{k}", r["spec"]["domain"]
                ds[k] = {"max_side": (d.get("max_side", 128) if "d" in dir() and isinstance(d, dict) else 128), "name": n, "domain": dom, "demo": dom if n.startswith("demo-") else None, "path": "" if n.startswith("demo-") else n, "text_col": "text", "label_col": "label" if dom == "nlp" else None}
    feats = {s["name"] for r in runs for s in r["spec"].get("features", [])}; tf = any(r["spec"]["model"]["name"] in E.TF_NAMES for r in runs)
    pkgs = ["numpy", "pandas", "scipy", "scikit-learn", "pillow", "scikit-image", "nltk", "matplotlib"] + (["transformers", "sentencepiece", "protobuf", "torch  # install the CUDA build from pytorch.org for GPU"] if (tf or "hf_embed" in feats or "pos_stanza" in feats) else []) + (["vaderSentiment"] if "vader" in feats else []) + (["afinn"] if "afinn" in feats else []) + (["stanza"] if "pos_stanza" in feats else [])
    doms = sorted({r["spec"]["domain"] for r in runs})
    cells = [md(f"# ELIZA Lab research notebook\n_Exported {time.strftime('%Y-%m-%d %H:%M')} · domain(s): {', '.join(doms)} · {len(runs)} experiment(s)_\n\nThis notebook is **self-contained and executable**: it embeds the exact preprocessing, feature-extraction, model and evaluation code ELIZA Lab used, so every experiment below can be re-run, modified and extended without the app.\n\n**How to use:** run the cells top to bottom. For your own data, edit the `path` / column names in the *Datasets* cell. Demo datasets regenerate automatically."),
             code("# Install dependencies (once)\n%pip install -q " + " ".join(p.split("  #")[0] for p in pkgs) + ("\n# GPU: pip install torch torchvision --index-url https://download.pytorch.org/whl/cu124" if tf else "")),
             md("## 1. Toolkit\nPreprocessing functions, feature extractors and model registry (collapsed – expand to read or edit)."),
             code(toolkit_source(), hidden=True)]
    if tf or True:
        cells += [md("## 2. Evaluation engine\nMetrics and statistics (bootstrap CIs, calibration), Hugging Face fine-tuning loop, and the experiment core (hold-out / k-fold / repeated seeds, ablation, learning curves)."), code("\n\n".join(module_source(Path(E.__file__).parent / f) for f in ("stats.py", "transformers_ml.py", "core.py")), hidden=True)]
    cells += plugin_cells(runs)
    cells += [md("## 3. Datasets"), code(DATA_CELL % pprint.pformat(ds, width=110, sort_dicts=False)),
              md("## 4. Experiment runner"), code(RUN_CELL),
              md("## 5. Experiments"), code("SPECS = " + pprint.pformat(specs, width=110, sort_dicts=False) + "\n\n# metrics recorded by ELIZA Lab when the experiments were run\nRECORDED = " + pprint.pformat(rec, width=110, sort_dicts=False) + "\nresults = {}")]
    for r in runs:
        i = r["id"]; x = rec[i]
        cells += [md(f"### Experiment `{i}` — {cat[r['spec']['domain']]['models'][r['spec']['model']['name']]['label']}\n{methods_text(r['spec'], cat)}\n**Recorded in ELIZA Lab:** accuracy {x['accuracy']}, macro-precision {x['precision']}, macro-recall {x['recall']}, macro-F1 {x['f1']}"),
                  code(f'results["{i}"] = run_experiment(SPECS["{i}"])\nshow_result(results["{i}"])')]
    cells += [md("## 6. Comparison"), code("summary = pd.DataFrame({i: (results[i]['result'] if i in results else RECORDED[i]) for i in SPECS}).T[['accuracy', 'precision', 'recall', 'f1']].astype(float).round(4)\nsummary.insert(0, 'model', [SPECS[i]['model']['name'] for i in summary.index])\ndisplay(summary.sort_values('f1', ascending=False))\nsummary[['accuracy', 'f1']].plot.bar(figsize=(8, 3.5), ylim=(0, 1), title='Experiment comparison'); import matplotlib.pyplot as plt; plt.tight_layout(); plt.show()"),
              md("## 7. Predict on new data\nFor classic pipelines the fitted objects are in `results[id]`:"),
              code("def predict(res, X):\n    for s in res['spec'].get('preprocess', []):\n        pre = DOMAINS[res['spec']['domain']][1]\n        if s['name'] in pre: X = [pre[s['name']][2](x, **fill(s, pre[s['name']])) for x in X]\n    parts = [t.transform(X) for t in res['model']['features']]\n    F = sparse.hstack(parts).tocsr() if any(sparse.issparse(p) for p in parts) else np.hstack(parts)\n    return res['model']['est'].predict(F)\n\n# example (NLP): predict(results['<run id>'], ['an example sentence'])"),
              md("## 8. Environment"), code("import sys, platform, sklearn\nprint(sys.version.split()[0], platform.platform(), 'scikit-learn', sklearn.__version__)\ntry:\n    import torch; print('torch', torch.__version__, 'CUDA', torch.cuda.is_available())\nexcept ImportError: pass")]
    return {"cells": cells, "metadata": {"kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"}, "language_info": {"name": "python"}}, "nbformat": 4, "nbformat_minor": 5}
