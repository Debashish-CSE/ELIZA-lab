"""Experiment core: protocols (hold-out / k-fold / repeated seeds), leakage-safe fit+evaluate, ablation, learning curve.
Pure functions: used by the app (runner.py) AND embedded verbatim in exported notebooks."""
import copy, hashlib, json, time
import numpy as np
from scipy import sparse
from sklearn.model_selection import train_test_split, StratifiedKFold, KFold, GridSearchCV, RandomizedSearchCV
from .engine import DOMAINS, MODELS, TF_NAMES, fill, cast
from .stats import compute_result, aggregate, paired_bootstrap_diff
from .transformers_ml import run_transformer

def _hash(o): return hashlib.sha1(json.dumps(o, sort_keys=True, default=str).encode()).hexdigest()[:16]
def _k(x): return x if isinstance(x, str) else hashlib.md5(np.ascontiguousarray(x).tobytes()).hexdigest()
def _take(X, idx): return X[idx] if isinstance(X, np.ndarray) else [X[i] for i in idx]

def make_splits(spec, X, y, Xt, yt, seed):
    """Returns [(Xtr, ytr, Xte, yte, seed)]. Preprocessing/features are fitted inside each split (no leakage)."""
    p = spec.get("protocol") or {}; t = p.get("type", "holdout"); ts = float(spec.get("test_size", .2)); y = np.asarray(y)
    if Xt is not None and t != "kfold":
        return [(X, y, Xt, np.asarray(yt), seed + i) for i in range(int(p.get("n_seeds", 1)) if t == "seeds" else 1)]
    if t == "kfold":
        k = int(p.get("k", 5)); ys = y.astype(str)
        try: sp = list(StratifiedKFold(k, shuffle=True, random_state=seed).split(np.zeros(len(ys)), ys))
        except ValueError: sp = list(KFold(k, shuffle=True, random_state=seed).split(np.zeros(len(ys))))
        return [(_take(X, a), y[a], _take(X, b), y[b], seed) for a, b in sp]
    out = []
    for i in range(int(p.get("n_seeds", 5)) if t == "seeds" else 1):
        s = seed + i
        try: a, b, c, d = train_test_split(X, y, test_size=ts, stratify=y, random_state=s)
        except ValueError: a, b, c, d = train_test_split(X, y, test_size=ts, random_state=s)
        out.append((a, c, b, d, s))
    return out

def _top_features(est, names, classes, k=15):
    try:
        if hasattr(est, "coef_"):
            W = np.atleast_2d(est.coef_)
            if W.shape[1] != len(names): return None
            rows = [(classes[1], W[0])] if W.shape[0] == 1 else list(zip(classes, W))[:12]; out = {}
            for c, w in rows:
                o = np.argsort(w); out[str(c)] = {"pos": [[names[i], round(float(w[i]), 4)] for i in o[::-1][:k]], "neg": [[names[i], round(float(w[i]), 4)] for i in o[:k]]}
            return {"kind": "coef", "by_class": out}
        if hasattr(est, "feature_importances_") and len(est.feature_importances_) == len(names):
            o = np.argsort(est.feature_importances_)[::-1][:20]; return {"kind": "importance", "top": [[names[i], round(float(est.feature_importances_[i]), 4)] for i in o]}
    except Exception: pass
    return None

def _errors(yte, yp, conf, raw, limit=30):
    yte, yp = np.asarray(yte).astype(str), np.asarray(yp).astype(str); w = np.where(yte != yp)[0]
    if not len(w): return []
    o = w[np.argsort(-conf[w])][:limit] if conf is not None else w[:limit]
    return [{"index": int(i), "true": yte[i], "pred": yp[i], "confidence": None if conf is None else round(float(conf[i]), 3), "text": raw[i][:240] if raw is not None else None} for i in o]

def fit_eval(spec, Xtr, ytr, Xte, yte, seed, log, R, labels, cols=None, cache=None, ckey=None, out_dir=None, fit_only=False, extras=False):
    dom = spec["domain"]; _, PRE, AUG, FEAT = DOMAINS[dom]; m = spec["model"]; mn = m["name"]; warns = []; ytr = np.asarray(ytr)
    frac = float(spec.get("train_fraction") or 1)
    if frac < 1:
        try: Xtr, _, ytr, _ = train_test_split(Xtr, ytr, train_size=frac, stratify=ytr, random_state=seed)
        except ValueError: Xtr, _, ytr, _ = train_test_split(Xtr, ytr, train_size=frac, random_state=seed)
    n_train = len(ytr); raw = list(Xte) if (dom == "nlp" and extras) else None
    if not fit_only and len(Xte):
        ks = {_k(x) for x in Xtr}; leak = sum(_k(x) in ks for x in Xte)
        if leak: warns.append(f"{leak} of {len(Xte)} test items also appear in the training set (possible leakage; results may be optimistic).")

    def preprocess(Xtr, Xte, ytr):
        for s in spec.get("preprocess", []):
            n = s["name"]
            if n in AUG:
                f = AUG[n][2]; kw = fill(s, AUG[n]); ex = [(v, l) for x, l in zip(Xtr, ytr) for v in f(x, **kw)]
                Xtr = list(Xtr) + [e[0] for e in ex]; ytr = np.concatenate([ytr, [e[1] for e in ex]])
            else: f = PRE[n][2]; kw = fill(s, PRE[n]); Xtr = [f(x, **kw) for x in Xtr]; Xte = [f(x, **kw) for x in Xte]
        return Xtr, Xte, ytr

    if mn in TF_NAMES:   # ---- transformer fine-tuning ----
        Xtr, Xte, ytr = preprocess(Xtr, Xte, ytr); kw = fill(m, MODELS[mn]); kw["save_model"] = bool(out_dir)
        t0 = time.time(); yp, hpo, probs, tcls = run_transformer(R, log, dom, Xtr, ytr, Xte if len(Xte) else Xtr[:1], kw, spec.get("hpo"), seed, out_dir)
        if fit_only: return {"classes": tcls, "tf_params": kw, "train_seconds": time.time() - t0}
        res = compute_result(yte, yp, labels, probs, tcls, True, seed)
        return {"result": res, "y": np.asarray(yte).astype(str), "p": yp, "hpo": hpo, "n_train": n_train, "warnings": warns, "tf_params": kw, "classes": tcls, "train_seconds": time.time() - t0,
                "errors": _errors(yte, yp, probs.max(1), raw) if extras else None}

    # ---- classic: features (cached) -> model (+HPO) ----
    hit = cache.get(ckey) if (cache is not None and ckey and not fit_only) else None
    if hit: Ftr, Fte, ytr, names, fitted, dense_idx = hit; log("features: cache hit")
    else:
        Xtr, Xte, ytr = preprocess(Xtr, Xte, ytr); fitted, ptr, pte, names, dense = [], [], [], [], []
        if not spec.get("features"): raise ValueError("Add at least one feature extractor.")
        for s in spec["features"]:
            t = FEAT[s["name"]][2](**fill(s, FEAT[s["name"]])); a = t.fit(Xtr, ytr).transform(Xtr); fitted.append(t); ptr.append(a)
            if len(Xte): pte.append(t.transform(Xte))
            nm = t.names(); names += nm if len(nm) == a.shape[1] else [f"{s['name']}_{i}" for i in range(a.shape[1])]; dense += [not sparse.issparse(a)] * a.shape[1]
            log("features:", s["name"], "->", a.shape[1], "dims")
        sp = any(sparse.issparse(p) for p in ptr); stack = (lambda L: sparse.hstack(L).tocsr()) if sp else np.hstack
        Ftr = stack(ptr); Fte = stack(pte) if pte else None; dense_idx = np.where(dense)[0]
        if cache is not None and ckey and not fit_only: cache.put(ckey, (Ftr, Fte, ytr, names, fitted, dense_idx))
    if dom == "tabular" and cols and len(cols) == Ftr.shape[1] and all(s["name"] in ("standard", "minmax") for s in spec["features"]): names = list(cols)
    est = MODELS[mn][2](**fill(m, MODELS[mn]))
    if "random_state" in est.get_params(): est.set_params(random_state=seed)
    h = spec.get("hpo") or {}; grid = dict(h.get("grid") or {}); hpo = None; t0 = time.time()
    if h.get("method", "none") != "none" and grid:
        if mn == "rf" and "max_depth" in grid: grid["max_depth"] = [None if int(v) == 0 else int(v) for v in grid["max_depth"]]
        if mn == "mlp" and "hidden_layer_sizes" in grid: grid["hidden_layer_sizes"] = [tuple(int(i) for i in str(v).split(",")) for v in grid["hidden_layer_sizes"]]
        cnt = np.unique(ytr, return_counts=True)[1]; cv = max(2, min(int(h.get("cv", 3)), int(cnt.min())))
        S = (GridSearchCV(est, grid, cv=cv, scoring="f1_macro", n_jobs=-1) if h["method"] == "grid" else
             RandomizedSearchCV(est, grid, n_iter=int(h.get("n_iter", 10)), cv=cv, scoring="f1_macro", n_jobs=-1, random_state=seed))
        S.fit(Ftr, ytr); est = S.best_estimator_
        hpo = {"best_params": {k: str(v) for k, v in S.best_params_.items()}, "best_cv_f1": float(S.best_score_), "cv": cv,
               "top": [{"params": {k: str(v) for k, v in p.items()}, "f1": float(s)} for p, s in sorted(zip(S.cv_results_["params"], S.cv_results_["mean_test_score"]), key=lambda t: -t[1])[:10]]}
    else: est.fit(Ftr, ytr)
    secs = time.time() - t0; classes = [str(c) for c in est.classes_]
    if fit_only: return {"model": {"features": fitted, "est": est}, "classes": classes, "train_seconds": secs}
    yp = est.predict(Fte); scores, ok = None, False
    if hasattr(est, "predict_proba"): scores, ok = est.predict_proba(Fte), True
    elif hasattr(est, "decision_function"): scores = est.decision_function(Fte)
    out = {"result": compute_result(yte, yp, labels, scores, classes, ok, seed), "y": np.asarray(yte).astype(str), "p": np.asarray(yp).astype(str), "hpo": hpo, "n_train": n_train,
           "warnings": warns, "model": {"features": fitted, "est": est}, "classes": classes, "train_seconds": secs}
    if extras:
        out["errors"] = _errors(yte, yp, scores.max(1) if ok else None, raw); out["top_features"] = _top_features(est, names, classes)
        if len(dense_idx): out["export"] = {"names": [names[i] for i in dense_idx[:500]], "matrix": (Ftr[:2000][:, dense_idx[:500]].toarray() if sparse.issparse(Ftr) else Ftr[:2000][:, dense_idx[:500]])}
    return out

def evaluate(spec, loader, log=print, R=None, cache=None, want_model=False, out_dir=None, cols=None):
    """Runs the chosen protocol and returns aggregated results. loader(key) -> (X, y)."""
    R = R if R is not None else {"history": [], "progress": 0, "cancel": False}; seed = int(spec.get("seed", 42))
    X, y = loader(spec["train_id"]); Xt, yt = loader(spec["test_id"]) if spec.get("test_id") else (None, None)
    labels = sorted(set(map(str, y)) | (set(map(str, yt)) if yt is not None else set()))
    splits = make_splits(spec, X, y, Xt, yt, seed); n = len(splits); p0, pw = R.get("_p0", 0), R.get("_pw", 100); outs = []
    base = {k: spec.get(k) for k in ("preprocess", "features", "train_id", "test_id", "test_size", "protocol", "train_fraction")}
    log(f"protocol: {(spec.get('protocol') or {}).get('type', 'holdout')} ({n} split{'s' if n > 1 else ''})")
    for i, (a, b, c, d, s) in enumerate(splits):
        if R.get("cancel"): raise RuntimeError("Cancelled by user")
        R["_p0"], R["_pw"] = p0 + pw * i / n, pw / n; R["progress"] = int(R["_p0"])
        ck = _hash(["v1", base, i, s]) + "-" + _hash(spec["model"]["name"] in TF_NAMES)
        o = fit_eval(spec, a, b, c, d, s, log, R, labels, cols, cache, ck, out_dir=out_dir if (want_model and n == 1) else None, extras=(i == 0)); outs.append(o)
        log(f"split {i+1}/{n}: macro-F1 {o['result']['f1']:.4f}  acc {o['result']['accuracy']:.4f}  ({o['train_seconds']:.1f}s)")
    R["_p0"], R["_pw"] = p0, pw
    res = {"spec": spec, "result": aggregate([o["result"] for o in outs]), "preds": {"y": np.concatenate([o["y"] for o in outs]), "p": np.concatenate([o["p"] for o in outs])},
           "hpo": outs[0].get("hpo"), "errors": outs[0].get("errors"), "top_features": outs[0].get("top_features"), "export": outs[0].get("export"), "classes": outs[0]["classes"],
           "warnings": list(dict.fromkeys(w for o in outs for w in o["warnings"])), "train_seconds": sum(o["train_seconds"] for o in outs), "n_train": outs[0]["n_train"],
           "history": R.get("history", []), "tf_params": outs[0].get("tf_params")}
    if want_model:
        if n == 1: res["model"] = outs[0].get("model")
        elif spec["model"]["name"] not in TF_NAMES or out_dir:
            R["_p0"], R["_pw"] = p0 + pw * .95, pw * .05
            f = fit_eval(spec, X, y, [], [], seed, log, R, labels, cols, out_dir=out_dir, fit_only=True); res["model"] = f.get("model"); res["classes"] = f["classes"]; res["tf_params"] = f.get("tf_params")
            R["_p0"], R["_pw"] = p0, pw
    return res

def _sub(spec, **kw): s = copy.deepcopy(spec); s.update(kw); s["analysis"] = "none"; return s

def ablation(spec, loader, log=print, R=None, cache=None, want_model=False, out_dir=None, cols=None):
    """Leave-one-out ablation: re-evaluates the same protocol with each component removed/disabled."""
    R = R if R is not None else {"history": [], "progress": 0, "cancel": False}; m = spec["model"]; V = [("full pipeline", _sub(spec))]
    for i, s in enumerate(spec.get("preprocess", [])): v = _sub(spec); del v["preprocess"][i]; V.append((f"− preprocess: {s['name']}", v))
    if len(spec.get("features", [])) > 1:
        for i, s in enumerate(spec["features"]): v = _sub(spec); del v["features"][i]; V.append((f"− features: {s['name']}", v))
    for k, d in MODELS[m["name"]][3].items():
        cur = (m.get("params") or {}).get(k, d["default"])
        if d["type"] == "bool" and k not in ("fp16", "save_model") and cast("bool", cur): v = _sub(spec); v["model"]["params"] = {**m.get("params", {}), k: False}; V.append((f"− {k}", v))
        if k == "label_smoothing" and float(cur) > 0: v = _sub(spec); v["model"]["params"] = {**m.get("params", {}), k: 0.0}; V.append(("− label_smoothing", v))
    if (spec.get("hpo") or {}).get("method", "none") != "none": v = _sub(spec); v["hpo"] = {**spec["hpo"], "method": "none"}; V.append(("− hyper-parameter search", v))
    rows, base, p0, pw = [], None, R.get("_p0", 0), R.get("_pw", 100)
    for j, (name, v) in enumerate(V):
        R["_p0"], R["_pw"] = p0 + pw * j / len(V), pw / len(V); log(f"ablation variant: {name}")
        r = evaluate(v, loader, log, R, cache, want_model and j == 0, out_dir if j == 0 else None, cols); base = base or r
        row = {"variant": name, "f1": r["result"]["f1"], "std": r["result"].get("std", {}).get("f1", 0.0), "accuracy": r["result"]["accuracy"], "delta_f1": r["result"]["f1"] - base["result"]["f1"]}
        if j and len(r["preds"]["y"]) == len(base["preds"]["y"]) and np.array_equal(r["preds"]["y"], base["preds"]["y"]) and (spec.get("protocol") or {}).get("type", "holdout") != "seeds":
            d = paired_bootstrap_diff(base["preds"]["y"], base["preds"]["p"], r["preds"]["p"], base["result"]["labels"]); row["ci95_drop"] = d["ci95"]; row["p"] = d["p_bootstrap"]
        rows.append(row)
    R["_p0"], R["_pw"] = p0, pw; base["analysis"] = {"type": "ablation", "rows": rows}; base["spec"] = spec; return base

def learning_curve(spec, loader, log=print, R=None, cache=None, want_model=False, out_dir=None, cols=None, fractions=(.1, .25, .5, .75, 1.0)):
    R = R if R is not None else {"history": [], "progress": 0, "cancel": False}; rows, last, p0, pw = [], None, R.get("_p0", 0), R.get("_pw", 100)
    for j, f in enumerate(fractions):
        R["_p0"], R["_pw"] = p0 + pw * j / len(fractions), pw / len(fractions); log(f"learning curve: {int(f*100)}% of training data")
        r = evaluate(_sub(spec, train_fraction=f), loader, log, R, cache, want_model and f == 1, out_dir if f == 1 else None, cols); last = r
        rows.append({"fraction": f, "n_train": r["n_train"], "f1": r["result"]["f1"], "std": r["result"].get("std", {}).get("f1", 0.0), "accuracy": r["result"]["accuracy"]})
    R["_p0"], R["_pw"] = p0, pw; last["analysis"] = {"type": "learning_curve", "rows": rows}; last["spec"] = spec; return last
