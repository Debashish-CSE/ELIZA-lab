"""Research capsules: a zip with everything needed to understand and re-run experiments, plus a reproduction check."""
import copy, io, json, re, time, uuid, zipfile
from fastapi import APIRouter, UploadFile, File, HTTPException
from fastapi.responses import Response
from . import engine as E, runner as RN, notebook as NB, plugins as PL

router = APIRouter(prefix="/api")
DIR = E.ROOT / "capsules"; DIR.mkdir(parents=True, exist_ok=True); ID = re.compile(r"[0-9a-f]{8}")
def _id(i):
    if not ID.fullmatch(str(i)): raise HTTPException(400, "bad id")
    return str(i)

def _dsinfo(i):
    d = E._idx_read().get(i) if i else None
    return {"id": i, **{k: d.get(k) for k in ("name", "domain", "n", "hash")}} if d else None

@router.get("/capsule")
def export(ids: str):
    runs = [R for R in (RN.get_run(_id(i)) for i in ids.split(",") if i) if R and R.get("result")]
    if not runs: raise HTTPException(400, "Choose finished runs to export")
    man = {"format": 1, "created": time.time(), "runs": [{"id": R["id"], "spec": R["spec"], "result": R["result"], "env": R.get("env"), "duration_s": R.get("duration_s"),
           "dataset": {"train": _dsinfo(R["spec"].get("train_id")), "test": _dsinfo(R["spec"].get("test_id"))}} for R in runs]}
    used = {n for R in runs for n in [s["name"] for s in R["spec"].get("preprocess", []) + R["spec"].get("features", [])] + [R["spec"]["model"]["name"]]}
    plug = [{"file": f, "sha256": i["sha256"], "steps": [s for s in i["steps"] if s in used]} for f, i in PL.LOADED.items() if used & set(i["steps"])]; man["plugins"] = plug
    b = io.BytesIO()
    with zipfile.ZipFile(b, "w", zipfile.ZIP_DEFLATED) as z:
        for p in plug: z.writestr("plugins/" + p["file"], (PL.DIR / p["file"]).read_bytes())
        z.writestr("manifest.json", json.dumps(man, default=RN._j, indent=1)); z.writestr("results.csv", RN.csv_table([R["id"] for R in runs]))
        try: z.writestr("research.ipynb", json.dumps(NB.build(runs)))
        except Exception: pass
        z.writestr("README.txt", "ELIZA Lab research capsule.\nmanifest.json holds every spec, seed, result, environment and a fingerprint (hash) of each dataset. Data itself is NOT included.\n"
                   "To verify: ELIZA Lab > Experiments > Research capsules > Import, choose your copy of the dataset (its hash should match), and re-run.\nresearch.ipynb is a runnable notebook of the same runs.\n")
    return Response(b.getvalue(), media_type="application/zip", headers={"Content-Disposition": 'attachment; filename="eliza_capsule.zip"'})

@router.post("/capsules")
async def import_(file: UploadFile = File(...)):
    raw = await file.read()
    try:
        with zipfile.ZipFile(io.BytesIO(raw)) as z:
            info = z.getinfo("manifest.json")
            if info.file_size > 30_000_000: raise ValueError("manifest too large")
            man = json.loads(z.read(info))                     # only manifest.json is ever read: nothing is extracted to disk
        assert man.get("format") == 1 and isinstance(man["runs"], list) and 0 < len(man["runs"]) <= 200
        for r in man["runs"]: _id(r["id"]); assert isinstance(r["spec"], dict) and r["spec"]["domain"] in E.DOMAINS and "name" in r["spec"]["model"] and isinstance(r["result"], dict)
    except HTTPException: raise
    except Exception as e: raise HTTPException(400, f"Not a valid capsule ({type(e).__name__})")
    man["cid"] = uuid.uuid4().hex[:8]; (DIR / f"{man['cid']}.json").write_text(json.dumps(man)); return _view(man)

def _view(man):
    idx = E._idx_read()
    for r in man["runs"]:
        h = (r["dataset"]["train"] or {}).get("hash"); r["matches"] = [{"id": k, "name": v["name"]} for k, v in idx.items() if h and v.get("hash") == h]
        r["needs_test"] = bool(r["spec"].get("test_id"))
    return man

def _load(cid):
    p = DIR / f"{_id(cid)}.json"
    if not p.exists(): raise HTTPException(404, "unknown capsule")
    return json.loads(p.read_text())

@router.get("/capsules")
def listing(): return [{"cid": m["cid"], "runs": len(m["runs"]), "created": m["created"]} for m in (json.loads(p.read_text()) for p in DIR.glob("*.json"))]

@router.get("/capsules/{cid}")
def one(cid: str): return _view(_load(cid))

@router.post("/capsules/{cid}/verify")
def verify(cid: str, body: dict):
    r = next((x for x in _load(cid)["runs"] if x["id"] == body.get("run")), None)
    if not r: raise HTTPException(404, "run not in capsule")
    need = [p for p in _load(cid).get("plugins", []) if any(s in str(r["spec"]) for s in p["steps"])]
    for p in need:
        if p["file"] not in PL.LOADED: raise HTTPException(400, f"This run needs the plugin {p['file']}. It is inside the capsule zip under plugins/. Read it, and if you trust it, install it in Settings > Plugins.")
        if PL.LOADED[p["file"]]["sha256"] != p["sha256"]: raise HTTPException(400, f"Your installed {p['file']} differs from the one used in the capsule, so the result may not reproduce.")
    spec = copy.deepcopy(r["spec"]); spec["train_id"] = _id(body.get("dataset_id"))
    if r["spec"].get("test_id"): spec["test_id"] = _id(body.get("test_id", ""))
    spec.pop("project", None); spec["save_model"] = False; spec["capsule"] = {"cid": cid, "run": r["id"]}
    if spec["train_id"] not in E._idx_read(): raise HTTPException(400, "unknown dataset")
    return {"run_id": RN.start(spec)}

@router.get("/capsules/{cid}/check/{rid}")
def check(cid: str, rid: str):
    R = RN.get_run(_id(rid)); cap = (R or {}).get("spec", {}).get("capsule")
    if not cap or cap["cid"] != cid: raise HTTPException(404, "not a verification run of this capsule")
    if not R.get("result"): return {"status": R["status"], "error": R.get("error")}
    o = next(x for x in _load(cid)["runs"] if x["id"] == cap["run"]); ks = [k for k in ("f1", "accuracy", "mcc") if k in o["result"] and k in R["result"]]
    d = {k: R["result"][k] - o["result"][k] for k in ks}; worst = max(abs(v) for v in d.values()); env = {k: [(o.get("env") or {}).get(k), v] for k, v in (R.get("env") or {}).items() if (o.get("env") or {}).get(k) != v and k in ("python", "scikit_learn", "numpy", "torch", "transformers", "gpu")}
    verdict = "reproduced exactly" if worst < 1e-9 else ("reproduced within 0.01" if worst <= 0.01 else "not reproduced")
    return {"status": "done", "verdict": verdict, "diff": d, "original": {k: o["result"][k] for k in ks}, "now": {k: R["result"][k] for k in ks}, "env_changes": env}
