"""Job runner: single-worker queue (GPU/CPU safe), feature cache, persistence, comparison & exports."""
import json, os, platform, queue, re, shutil, sys, threading, time, uuid
import cloudpickle, numpy as np, pandas as pd
from . import engine as E, core, stats

RUNS, JOBS = {}, queue.Queue()

class FeatureCache:
    """Disk cache of fitted features (keyed by dataset+split+preprocess+features): model sweeps / HPO / ablations reuse them."""
    def __init__(s, d, max_files=24, max_bytes=3e9): s.d, s.mf, s.mb = d, max_files, max_bytes; d.mkdir(parents=True, exist_ok=True)
    def get(s, k):
        p = s.d / f"{k}.pkl"
        try:
            if p.exists(): v = cloudpickle.loads(p.read_bytes()); p.touch(); return v
        except Exception: pass
    def put(s, k, v):
        try:
            (s.d / f"{k}.pkl").write_bytes(cloudpickle.dumps(v)); fs = sorted(s.d.glob("*.pkl"), key=lambda f: f.stat().st_mtime); tot = sum(f.stat().st_size for f in fs)
            while fs and (len(fs) > s.mf or tot > s.mb): f = fs.pop(0); tot -= f.stat().st_size; f.unlink()
        except Exception: pass
CACHE = FeatureCache(E.ROOT / "cache")

def _j(o):
    if isinstance(o, np.integer): return int(o)
    if isinstance(o, np.floating): return float(o)
    if isinstance(o, np.ndarray): return o.tolist()
    return str(o)

def env_info():
    d = {"python": platform.python_version(), "os": platform.platform(), "numpy": np.__version__}
    import sklearn, scipy; d.update(scikit_learn=sklearn.__version__, scipy=scipy.__version__)
    t = sys.modules.get("torch")
    if t: d.update(torch=t.__version__, cuda=bool(t.cuda.is_available()), gpu=t.cuda.get_device_name(0) if t.cuda.is_available() else None)
    tf = sys.modules.get("transformers")
    if tf: d["transformers"] = tf.__version__
    return d

def _save(R):
    """Atomic write: a crash or power cut mid-save can no longer leave a half-written run file."""
    p = E.RUN_DIR / f"{R['id']}.json"; t = p.with_suffix(".tmp")
    t.write_text(json.dumps({k: v for k, v in R.items() if not k.startswith("_")}, default=_j)); os.replace(t, p)

_MEM = {}
def _read(p):
    """Parse a run file once per change (keyed by modification time); unreadable files are skipped instead of breaking the whole list."""
    try:
        st = p.stat(); k = (st.st_mtime_ns, st.st_size)
        if _MEM.get(p, (None,))[0] != k: _MEM[p] = (k, json.loads(p.read_text()))
        return _MEM[p][1]
    except Exception: return None

def recover():
    """Runs still marked queued/running belong to a previous session that ended unexpectedly."""
    for p in E.RUN_DIR.glob("*.json"):
        R = _read(p) if "_" not in p.stem else None
        if R and R.get("status") in ("queued", "running"):
            R["resumable"] = (E.ROOT / "checkpoints" / R["id"]).exists(); R.update(status="interrupted", error="The app closed before this run finished. Use Re-run to start it again."); R.setdefault("log", []).append("INTERRUPTED: app closed"); _save(R)
recover()

def get_run(rid):
    if rid in RUNS: return RUNS[rid]
    return _read(E.RUN_DIR / f"{rid}.json")

def all_runs(limit=None):
    """Newest-first by file time; with a limit, only that many files are opened (the list screen never needs thousands)."""
    files = sorted((e for e in os.scandir(E.RUN_DIR) if e.name.endswith(".json") and "_" not in e.name), key=lambda e: e.stat().st_mtime_ns, reverse=True)
    out = {e.name[:-5]: R for e in (files[:limit] if limit else files) if (R := _read(E.RUN_DIR / e.name))}; out.update(RUNS)
    return sorted(out.values(), key=lambda r: r.get("created", 0))

def _sample(stop, peak):
    """Peak memory of this process during a run (sampled twice a second)."""
    try: import psutil; p = psutil.Process()
    except Exception: return
    peak["v"] = p.memory_info().rss
    while not stop.wait(0.5): peak["v"] = max(peak["v"], p.memory_info().rss)
    peak["v"] = max(peak["v"], p.memory_info().rss)       # final reading, so even very short runs have a value

def _run(rid):
    R = RUNS[rid]; spec = R["spec"]
    if R.get("cancel"): R["status"] = "cancelled"; _save(R); return
    R["status"] = "running"; t0 = time.time(); _save(R); _stop, _peak = threading.Event(), {"v": 0}; _th = threading.Thread(target=_sample, args=(_stop, _peak), daemon=True); _th.start()
    ck_dir = E.ROOT / "checkpoints" / (spec["resume"] if re.fullmatch(r"[0-9a-f]{8}", str(spec.get("resume", ""))) else rid); E._CK.dir = ck_dir; E._CK.n = 0     # a run resumed from an earlier one continues in its checkpoint folder
    def log(*a): R["log"].append(f"[{time.strftime('%H:%M:%S')}] " + " ".join(map(str, a)))
    try:
        memo = {}
        def loader(k):
            if k not in memo: d = E.load_ds(k); memo[k] = (d["X"], d["y"])
            return memo[k]
        d0 = E.load_ds(spec["train_id"]); cols = (d0.get("schema") or {}).get("columns")
        want = bool(spec.get("save_model")); out = E.ROOT / "models" / rid if want else None
        an = spec.get("analysis", "none"); fn = {"ablation": core.ablation, "learning_curve": core.learning_curve}.get(an, core.evaluate)
        res = fn(spec, loader, log, R, CACHE, want, out, cols)
        R.update(result=res["result"], hpo=res["hpo"], errors=res["errors"], top_features=res["top_features"], warnings=res["warnings"], analysis=res.get("analysis"), n_train=res["n_train"], train_seconds=round(res["train_seconds"], 2))
        np.savez_compressed(E.RUN_DIR / f"{rid}_preds.npz", y=res["preds"]["y"].astype(str), p=res["preds"]["p"].astype(str))
        ex = res.get("export")
        if ex is not None:
            (E.RUN_DIR / f"{rid}_feature_map.txt").write_text("\n".join(f"f{i+1} = {n}" for i, n in enumerate(ex["names"])) + "\n")
            pd.DataFrame(ex["matrix"], columns=[f"f{i+1}" for i in range(ex["matrix"].shape[1])]).to_csv(E.RUN_DIR / f"{rid}_features.tsv", sep="\t", index=False); R["has_features"] = True
        if want:
            if spec["model"]["name"] in E.TF_NAMES: E.save_model(rid, spec, "transformer", None, res["classes"], res["result"], {"params": res.get("tf_params") or {}}); log("Model saved")
            elif res.get("model"): E.save_model(rid, spec, "classic", res["model"], res["classes"], res["result"], {"schema": d0.get("schema")}); log(f"Model saved (id {rid})")
        R["status"], R["progress"] = "done", 100; log("Done")
    except Exception as e:
        R["status"] = "cancelled" if "Cancelled" in str(e) else "error"; R["error"] = f"{type(e).__name__}: {e}"; log("ERROR " + R["error"])
    E._CK.dir = None
    if R["status"] == "done":
        shutil.rmtree(ck_dir, ignore_errors=True)          # finished: checkpoints are no longer needed, free the disk
        old = get_run(ck_dir.name) if ck_dir.name != rid else None
        if old: old["resumable"] = False; _save(old)
    else: R["resumable"] = ck_dir.exists() and any(ck_dir.glob("*.pt"))
    _stop.set(); _th.join(2); R["duration_s"] = round(time.time() - t0, 1); R["env"] = env_info(); R["peak_mem_mb"] = round(_peak["v"] / 2 ** 20) if _peak["v"] else None; t = sys.modules.get("torch")
    if t and t.cuda.is_available(): R["gpu_peak_mb"] = round(t.cuda.max_memory_allocated() / 2 ** 20); t.cuda.reset_peak_memory_stats()
    _save(R)

def _worker():
    while True:
        rid = JOBS.get()
        try: _run(rid)
        except Exception as e: RUNS[rid].update(status="error", error=str(e)); _save(RUNS[rid])
threading.Thread(target=_worker, daemon=True).start()

def start(spec):
    rid = uuid.uuid4().hex[:8]
    RUNS[rid] = {"id": rid, "status": "queued", "progress": 0, "log": [], "history": [], "spec": spec, "created": time.time()}; _save(RUNS[rid]); JOBS.put(rid); return rid

def set_note(rid, text):
    R = get_run(rid); R["note"] = text; _save(R)
    if rid in RUNS: RUNS[rid]["note"] = text

def _preds(rid):
    p = E.RUN_DIR / f"{rid}_preds.npz"
    if not p.exists(): return None
    z = np.load(p); return {"y": z["y"], "p": z["p"]}

def compare(a, b):
    ra, rb = get_run(a), get_run(b); out = {"a": a, "b": b}
    if not (ra and rb and ra.get("result") and rb.get("result")): return {**out, "note": "Both runs must be finished."}
    sa, sb = ra["spec"], rb["spec"]; same = all(sa.get(k) == sb.get(k) for k in ("train_id", "test_id", "test_size", "seed", "protocol", "train_fraction"))
    if not same: out["note"] = "These runs used different data/split/protocol settings, so a paired test is not valid."; return out
    pa, pb = _preds(a), _preds(b); typ = (sa.get("protocol") or {}).get("type", "holdout")
    if pa and pb and len(pa["y"]) == len(pb["y"]) and np.array_equal(pa["y"], pb["y"]) and typ != "seeds":
        labels = ra["result"]["labels"]; out["paired_predictions"] = {**stats.paired_bootstrap_diff(pa["y"], pa["p"], pb["p"], labels), "mcnemar": stats.mcnemar(pa["y"], pa["p"], pb["p"])}
    xa, xb = (ra["result"].get("per_split") or {}).get("f1"), (rb["result"].get("per_split") or {}).get("f1")
    if xa and xb and len(xa) == len(xb) >= 3: out["per_split"] = stats.paired_tests(xa, xb)
    if len(out) == 2: out["note"] = "No paired test available (need a shared test set or >=3 matched splits)."
    return out

def _tex(s): return str(s).replace("\\", "").replace("_", "\\_").replace("&", "\\&").replace("%", "\\%").replace("→", "$\\rightarrow$")
def label(spec): return " → ".join([s["name"] for s in spec.get("preprocess", [])] + [s["name"] for s in spec.get("features", [])] + [spec["model"]["name"]])
def latex(ids):
    rows = []
    for i in ids:
        r = get_run(i)
        if not (r and r.get("result")): continue
        x = r["result"]; f = lambda k: (f"{x[k]:.3f}" + (f" $\\pm$ {x['std'][k]:.3f}" if x.get("std") else "")) if k in x else "--"
        rows.append(f"{_tex(i)} & {_tex(label(r['spec']))} & {f('accuracy')} & {f('f1')} & {f('mcc')} \\\\")
    return ("\\begin{table}[t]\n\\centering\n\\small\n\\begin{tabular}{llccc}\n\\toprule\nRun & Pipeline & Accuracy & Macro-F1 & MCC \\\\\n\\midrule\n" + "\n".join(rows) +
            "\n\\bottomrule\n\\end{tabular}\n\\caption{Experiment results (mean $\\pm$ std over splits where applicable).}\n\\label{tab:results}\n\\end{table}\n")

def csv_table(ids):
    rows = []
    for i in ids:
        r = get_run(i)
        if not (r and r.get("result")): continue
        x = r["result"]; rows.append({"run": i, "domain": r["spec"]["domain"], "pipeline": label(r["spec"]), "protocol": json.dumps(r["spec"].get("protocol") or {"type": "holdout"}), "seed": r["spec"].get("seed", 42),
            **{k: x.get(k) for k in ("accuracy", "balanced_accuracy", "precision", "recall", "f1", "mcc", "kappa", "roc_auc", "ece", "brier")}, "f1_std": (x.get("std") or {}).get("f1"), "train_seconds": r.get("train_seconds"), "gpu_peak_mb": r.get("gpu_peak_mb")})
    return pd.DataFrame(rows).to_csv(index=False)
