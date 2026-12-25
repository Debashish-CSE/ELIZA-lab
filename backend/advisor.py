"""Next-experiment advisor. Every suggestion cites the evidence from your run and nothing starts until you approve it.
Rules are deterministic and explainable; this is guidance to test, not a promise of improvement."""
import copy, re
from fastapi import APIRouter, HTTPException
from . import engine as E, runner as RN

router = APIRouter(prefix="/api/advisor")
LADDER = {"nlp": ["mnb", "logreg", "linear_svc", "voting", "tf_nlp"], "cv": ["logreg", "linear_svc", "voting", "tf_cv"], "tabular": ["logreg", "rf", "gb", "stacking"]}
CHEAP = "Seconds to minutes on CPU."; COSTLY = "Minutes to hours; uses the GPU if present, and may download a model on first use."

def suggest(R):
    spec, res, dom = R["spec"], R["result"], R["spec"]["domain"]; cat = E.catalog()[dom]; mn = spec["model"]["name"]; out = []; classic = mn not in E.TF_NAMES
    def add(sid, title, why, patch=None, cost=CHEAP, prio=5):
        s = None
        if patch is not None:
            s = copy.deepcopy(spec); s.pop("capsule", None); s["parent_run"] = R["id"]; patch(s)
        out.append({"id": sid, "title": title, "why": why, "spec": s, "cost": cost, "prio": prio})
    leak = [w for w in R.get("warnings") or [] if "leak" in w.lower()]
    if leak: add("leakage", "Remove duplicated items before trusting this score", leak[0] + " Deduplicate the datasets, then re-run.", prio=0)
    lo, hi = (res.get("ci95") or {}).get("f1", (None, None))
    if (hi is not None and hi - lo > 0.15) or res.get("n_test", 999) < 50:
        add("cv", "Use 5-fold cross-validation", f"Only {res.get('n_test')} test items" + (f" and the 95% interval for macro-F1 is {lo:.2f} to {hi:.2f}" if hi is not None else "") + ", so one split is too noisy to rank models.", lambda s: s.__setitem__("protocol", {"type": "kfold", "k": 5}), prio=1)
    pc = res.get("per_class") or []
    if len(pc) > 1:
        w = min(pc, key=lambda x: x["f1"])
        if w["f1"] < res["f1"] - 0.15: add("weak", f"Investigate class '{w['label']}'", f"Its F1 is {w['f1']:.2f} (precision {w['precision']:.2f}, recall {w['recall']:.2f}, {w['support']} test items) against macro-F1 {res['f1']:.2f}. Look at its errors in the run detail, and check Explore data for label noise or too few examples.", prio=2)
    if res.get("ece", 0) > 0.1: add("calibration", "Do not use raw probabilities as confidences", f"Calibration error is {res['ece']:.2f}. If you threshold or rank by probability, calibrate first.", prio=6)
    if classic and (spec.get("hpo") or {}).get("method", "none") == "none" and cat["models"][mn].get("grid"):
        add("hpo", "Tune hyper-parameters with grid search", f"{mn} ran with defaults. The built-in grid is small and is tuned inside the training data only.", lambda s: s.__setitem__("hpo", {"method": "grid"}), prio=3)
    names = [f["name"] for f in spec.get("features", [])]
    if dom == "nlp" and classic and "char_tfidf" in cat["features"] and "char_tfidf" not in names and "token_ids" not in names:
        add("char", "Add character n-grams", "Character n-grams catch misspellings, hashtags and morphology that word features miss; cheap to test.", lambda s: s.setdefault("features", []).append({"name": "char_tfidf"}), prio=4)
    lad = [m for m in LADDER[dom] if m in cat["models"]]
    if mn in lad:
        for nxt in lad[lad.index(mn) + 1:lad.index(mn) + 2]:
            tf = nxt in E.TF_NAMES
            add("model_" + nxt, f"Try {cat['models'][nxt]['label']}", f"Next step up from {mn}. Compare it with this run on the same split before drawing conclusions.", lambda s, n=nxt, tf=tf: (s.__setitem__("model", {"name": n, "params": {}}), tf and s.__setitem__("features", [])), COSTLY if tf else CHEAP, 5)
    return sorted(out, key=lambda x: x["prio"])

def _run(rid):
    R = RN.get_run(rid) if re.fullmatch(r"[0-9a-f]{8}", rid) else None
    if not R or not R.get("result"): raise HTTPException(400, "Choose a finished run")
    return R

@router.get("/{rid}")
def advise(rid: str): return [{k: v for k, v in s.items() if k != "spec"} | {"runnable": s["spec"] is not None} for s in suggest(_run(rid))]

@router.post("/{rid}/run")
def approve(rid: str, body: dict):
    s = next((x for x in suggest(_run(rid)) if x["id"] == body.get("id")), None)
    if not s or not s["spec"]: raise HTTPException(400, "This suggestion cannot be run")
    return {"run_id": RN.start(s["spec"])}          # the spec is rebuilt on the server: the client cannot inject one
