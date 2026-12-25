"""ELIZA Lab assistant: natural language -> experiment settings. Free providers only:
   rules (built-in keyword parser, no setup) | builtin (local Hugging Face LLM on your GPU) | ollama (local) | openai (any OpenAI-compatible endpoint, e.g. Groq/OpenRouter/Gemini free tiers, LM Studio)."""
import json, re, threading, urllib.request, urllib.error
from . import engine as E

CFG = E.ROOT / "assistant.json"
DEFAULT = {"provider": "rules", "model": "", "base_url": "", "api_key": ""}
BUILTIN_MODELS = ["Qwen/Qwen2.5-1.5B-Instruct", "Qwen/Qwen2.5-3B-Instruct", "Qwen/Qwen2.5-0.5B-Instruct", "microsoft/Phi-3.5-mini-instruct"]
STATE = {"state": "idle", "msg": ""}
_LLM = {}

class Loading(Exception): pass

def _key_get():
    try: import keyring; return keyring.get_password("eliza-lab", "assistant_api_key") or ""
    except Exception: return ""
def _key_set(v):
    """Store the API key in the OS credential store (Windows Credential Manager). False if none is available."""
    try: import keyring; keyring.set_password("eliza-lab", "assistant_api_key", v); return True
    except Exception: return False
def _write(c):
    CFG.write_text(json.dumps(c))
    try: CFG.chmod(0o600)          # fallback copy readable by the owner only
    except OSError: pass
def get_cfg():
    try: c = {**DEFAULT, **json.loads(CFG.read_text())}
    except Exception: c = dict(DEFAULT)
    if c["api_key"] and _key_set(c["api_key"]): _write({k: v for k, v in c.items() if k != "api_key"})     # move an old plain-text key into the credential store
    elif not c["api_key"]: c["api_key"] = _key_get()
    return c
def set_cfg(c):
    cur = get_cfg()
    for k in DEFAULT:
        if c.get(k) is not None: cur[k] = c[k]
    _write({k: v for k, v in cur.items() if k != "api_key"} if _key_set(cur["api_key"]) else cur); return cur

# ---------------- rule-based parser (always available) ----------------
KEYS = {"preprocess": {"lowercase": "lowercase", "url": "normalize_urls", "hashtag": "segment_hashtags", "stopword": "remove_stopwords", "stem": "stem", "special": "remove_special", "resize": "resize", "gray": "grayscale", "equaliz": "equalize", "blur": "blur", "flip": "aug_flip", "rotat": "aug_rotate"},
        "features": {"tf-idf": "tfidf", "tfidf": "tfidf", "bag of words": "bow", "char": "char_tfidf", "handcrafted": "handcrafted", "stylometric": "handcrafted", "vader": "vader", "afinn": "afinn", "pos": "pos_stanza", "stanza": "pos_stanza", "readab": "readability", "embedding": "hf_embed", "hog": "hog", "pixel": "pixels", "histogram": "color_hist", "pca": "pca", "scal": "standard"},
        "model": {"bert": "tf_nlp", "transformer": "tf_nlp", "vit": "tf_cv", "svm": "linear_svc", "svc": "svc", "logistic": "logreg", "naive bayes": "mnb", "random forest": "rf", "knn": "knn", "neighbo": "knn", "boost": "gb", "mlp": "mlp", "neural": "mlp", "sgd": "sgd"}}

# Newer models and synonyms (checked before the older keys, so "bilstm" is never read as "lstm" and "stop words" works)
KEYS["model"] = {"cnn-bilstm": "cnn_bilstm", "cnn bilstm": "cnn_bilstm", "cnn_bilstm": "cnn_bilstm", "bi-lstm": "bilstm", "bilstm": "bilstm", "bi lstm": "bilstm", "lstm": "lstm", "stacking": "stacking", "voting": "voting",
                 "blending": "blending", "bagging": "bagging", "adaboost": "adaboost", "extra trees": "extra_trees", "extratrees": "extra_trees", "xgboost": "gb", "lightgbm": "gb", **KEYS["model"]}
KEYS["preprocess"] = {"stop word": "remove_stopwords", **KEYS["preprocess"]}
NOTES = {"xgboost": "XGBoost is not built in, so I used scikit-learn gradient boosting.", "lightgbm": "LightGBM is not built in, so I used scikit-learn gradient boosting."}
ALIAS = {"lr": ["learning rate", "lr"], "batch_size": ["batch size", "batch"], "epochs": ["epochs", "epoch"], "n_estimators": ["estimators", "trees"], "max_length": ["max length", "sequence length"],
         "n_neighbors": ["neighbors", "neighbours", "k"], "C": ["c"], "hidden": ["hidden units", "hidden"], "embed": ["embedding size", "embed"], "max_depth": ["max depth", "depth"], "weight_decay": ["weight decay"]}
NUM = r"(-?\d+\.?\d*(?:e-?\d+)?)"

def find_params(m, params):
    """'C=10', 'learning rate 2e-5', 'batch size 16', '3 epochs', '300 trees' -> {param: value}."""
    out = {}
    for k in params:
        for a in dict.fromkeys(ALIAS.get(k, []) + [k, k.replace("_", " ")]):
            g = re.search(r"\b" + re.escape(a.lower()) + r"s?\s*(?:=|:|of|to|is|at)?\s*" + NUM, m)
            if not g and a in ("epochs", "epoch", "trees", "estimators", "neighbors"): g = re.search(NUM + r"\s*" + re.escape(a) + r"\b", m)
            if g: out[k] = g.group(1); break
    return out

SEQ = ("lstm", "bilstm", "cnn_bilstm")
def fix_spec(spec, c):
    """Keep the pipeline runnable: LSTM models need the 'Word sequences' feature step and nothing else."""
    if spec.get("model") in SEQ and "token_ids" in c["features"] and spec.get("features") != ["token_ids"]:
        spec["features"] = ["token_ids"]; return " LSTM models need the 'Word sequences' feature step, so I set it."
    return ""

def describe(spec, c):
    lab = lambda lane, n: c[lane][n]["label"] if n in c[lane] else n
    p = []
    if spec.get("preprocess"): p.append("Preprocessing: " + ", ".join(lab("preprocess", n) for n in spec["preprocess"]))
    if spec.get("features"): p.append("Features: " + ", ".join(lab("features", n) for n in spec["features"]))
    mp = ", ".join(f"{k}={v}" for k, v in (spec.get("model_params") or {}).items())
    if spec.get("model"): p.append("Model: " + lab("models", spec["model"]) + (f" ({mp})" if mp else ""))
    elif mp: p.append("Model settings: " + mp)
    if spec.get("hpo") and spec["hpo"] != "none": p.append("Search: " + spec["hpo"] + " search")
    pr = spec.get("protocol")
    if pr: p.append("Evaluation: " + (f"{pr['k']}-fold cross-validation" if pr["type"] == "kfold" else f"{pr['n_seeds']} random seeds" if pr["type"] == "seeds" else "hold-out split"))
    if spec.get("analysis") and spec["analysis"] != "none": p.append("Analysis: " + spec["analysis"].replace("_", " "))
    return ". ".join(p)

def advisor_note(ctx, limit=3):
    """The app's rule-based advisor, applied to the best finished run (so answers about 'what next' are grounded, not invented)."""
    runs = ctx.get("runs") or []
    if not runs: return ""
    try:
        from . import advisor, runner
        R = runner.get_run(max(runs, key=lambda r: r["f1"])["id"])
        if not R or not R.get("result"): return ""
        return " ".join(f"{i + 1}. {s['title']}: {s['why']}" for i, s in enumerate(advisor.suggest(R)[:limit]))
    except Exception: return ""

GUIDE = ("The quickest path: 1) Datasets: click 'Use demo data' (or upload your own CSV). 2) Workflow: click steps on the left to build your pipeline, click a box to edit its settings, "
         "then press 'Run experiment'. 3) Experiments: open your run to see results, and use 'Suggested next experiments'. You can also just tell me what you want, e.g. 'lowercase, TF-IDF, logistic regression, 5-fold cross validation'.")

def rules(msg, ctx, c):
    m = msg.lower().strip(); dom = ctx.get("domain", "nlp")
    spec = {}
    for lane in ("preprocess", "features"):
        hits = [v for k, v in KEYS[lane].items() if k in m and v in c[lane]]
        if hits: spec[lane] = list(dict.fromkeys(hits))
    note = ""
    for k, v in KEYS["model"].items():
        if re.search(r"\b" + re.escape(k), m) and v in c["models"]: spec["model"] = v; note = NOTES.get(k, ""); break
    if "grid" in m: spec["hpo"] = "grid"
    elif "random search" in m or "randomized" in m: spec["hpo"] = "random"
    mn = spec.get("model") or ctx.get("model")
    if mn in c["models"]:
        mp = find_params(m, c["models"][mn]["params"])
        if mp: spec["model_params"] = mp
    g = re.search(r"(\d+)[- ]fold", m)
    if g: spec["protocol"] = {"type": "kfold", "k": int(g.group(1))}
    g = re.search(r"(\d+)\s*(?:random )?seeds", m)
    if g: spec["protocol"] = {"type": "seeds", "n_seeds": int(g.group(1))}
    if "ablation" in m: spec["analysis"] = "ablation"
    elif "learning curve" in m: spec["analysis"] = "learning_curve"
    wants_run = bool(re.search(r"\b(run|start|train|execute)\b", m))
    question = m.endswith("?") or re.match(r"(why|explain|what|how|which|compare|who|where|can you|could you|tell me)\b", m)
    acts = re.search(r"\b(use|set|add|apply|switch|change|select|try|with)\b", m)
    if spec and not (question and not acts):
        note = (note + fix_spec(spec, c)).strip()
        if wants_run: spec["run"] = True
        reply = describe({k: v for k, v in spec.items() if k != "run"}, c) + "."
        reply += (" " + note if note else "") + (" Nothing has started: press 'Run now' below when you are ready." if wants_run else " Review the pipeline on the canvas, then press Run.")
        return {"reply": reply.strip(), "spec": spec}
    if wants_run and not question: return {"reply": "Ready to run the current pipeline. Nothing has started: press 'Run now' below to confirm.", "spec": {"run": True}}
    if re.search(r"\b(next|improve|better|suggest|recommend|should i|ideas?)\b", m):
        n = advisor_note(ctx)
        return {"reply": ("Based on your best run, here is what I would test next: " + n + " Open Experiments, select the run and use 'Approve and run' on any suggestion.") if n else "Run a baseline first (for example 'lowercase, TF-IDF, logistic regression, run'); then I can suggest follow-ups from its results.", "spec": {}}
    if any(w in m for w in ("explain", "result", "best", "why", "compare", "score", "performance")):
        runs = ctx.get("runs", [])
        if not runs: return {"reply": "No finished runs yet. Run an experiment first.", "spec": {}}
        b = max(runs, key=lambda r: r["f1"])
        return {"reply": f"Best so far: run {b['id']} ({b['model']}) with macro-F1 {b['f1']:.3f} and accuracy {b['accuracy']:.3f}. Open Experiments, tick runs and compare them. Ask 'what should I try next?' for follow-ups.", "spec": {}}
    if re.search(r"\b(help|how do i|how to|get started|getting started|what can you do|tutorial|where do i|start here)\b", m) or not m:
        return {"reply": GUIDE, "spec": {}}
    if re.match(r"(hi|hello|hey|good (morning|afternoon|evening))\b", m): return {"reply": "Hello! Tell me the experiment you want in plain English and I will set it up on the canvas. Try one of the suggestions below, or ask 'how do I get started?'.", "spec": {}}
    return {"reply": "I could not map that to steps. Try something like 'lowercase, remove stopwords, TF-IDF, linear SVM with grid search', 'BiLSTM with 5 epochs', or ask 'how do I get started?'.", "spec": {}}

SUGGESTIONS = {
    "nlp": [("Quick baseline", "lowercase, TF-IDF, logistic regression"), ("Tuned linear SVM", "lowercase, remove stopwords, TF-IDF, linear SVM with grid search"), ("Fine-tune BERT", "fine-tune BERT for 3 epochs with batch size 16"),
            ("Sequence model", "BiLSTM with 5 epochs"), ("Ensemble", "stacking ensemble with 5-fold cross validation"), ("Which parts matter?", "do an ablation study")],
    "cv": [("Quick baseline", "resize, grayscale, HOG features, logistic regression"), ("Linear SVM", "resize, HOG features, linear SVM with grid search"), ("Fine-tune a ViT", "fine-tune ViT for 3 epochs"),
           ("Cross-validate", "random forest with 5-fold cross validation"), ("Does more data help?", "show me a learning curve")],
    "tabular": [("Quick baseline", "standard scaling, logistic regression"), ("Random forest", "random forest with n_estimators 300"), ("Boosting with search", "gradient boosting with random search"),
                ("Ensemble", "stacking ensemble with 5-fold cross validation"), ("Stable estimate", "logistic regression with 10 seeds")]}

def suggestions(domain, n_runs=0, n_datasets=0):
    out = [{"label": l, "prompt": p} for l, p in SUGGESTIONS.get(domain, SUGGESTIONS["nlp"])]
    if n_runs: out = [{"label": "Explain my results", "prompt": "explain my results"}, {"label": "What should I try next?", "prompt": "what should I try next?"}] + out[:4]
    if not n_datasets: out = [{"label": "How do I get started?", "prompt": "how do I get started?"}] + out[:4]
    return out[:6]

# ---------------- LLM plumbing ----------------
def system_prompt(c, ctx):
    pm = lambda d: ", ".join(f"{k}({','.join(v['params'])})" for k, v in d.items())
    runs = "; ".join(f"{r['id']}:{r['model']} F1={r['f1']:.3f}" for r in ctx.get("runs", [])[-5:]) or "none"
    return ("You are the assistant inside ELIZA Lab, a machine-learning research app. Convert the user's request into experiment settings. "
            'Reply with ONE JSON object and nothing else: {"reply": "<short friendly answer>", "spec": {"preprocess": [names in order], "features": [names], "model": "<name>", "hpo": "none|grid|random", "model_params": {"param": value}, "protocol": {"type": "holdout|kfold|seeds", "k": 5}, "analysis": "none|ablation|learning_curve", "run": false}}. '
            "Include only the spec keys the user asked for. Use ONLY these names. "
            f"preprocess: {', '.join(c['preprocess'])}. features: {', '.join(c['features'])}. models (with params): {pm(c['models'])}. "
            f"Current model: {ctx.get('model')}. Recent runs: {runs}. App advisor suggestions for the best run: {advisor_note(ctx) or 'none'}. If the user asks a question, answer in 'reply' and leave spec empty. Never claim a run has started: runs only start after the user confirms.")
SHOT = [{"role": "user", "content": "lowercase, remove stopwords, tf-idf, linear svm with C=10, grid search, then run it"},
        {"role": "assistant", "content": '{"reply": "Done - pipeline set. Press Run now when you are ready.", "spec": {"preprocess": ["lowercase", "remove_stopwords"], "features": ["tfidf"], "model": "linear_svc", "hpo": "grid", "model_params": {"C": 10}, "run": true}}'}]

def _post(url, body, key=""):
    h = {"Content-Type": "application/json", **({"Authorization": "Bearer " + key} if key else {})}
    try:
        with urllib.request.urlopen(urllib.request.Request(url, json.dumps(body).encode(), h), timeout=180) as r: return json.loads(r.read())
    except urllib.error.HTTPError as e: raise RuntimeError(f"HTTP {e.code}: {e.read().decode()[:200]}")
    except urllib.error.URLError as e: raise RuntimeError(f"cannot reach {url} ({e.reason}). Is the server running?")

def _load_builtin(model):
    try:
        STATE.update(state="loading", msg=f"Loading {model} (first time downloads it from Hugging Face)...")
        import torch
        from transformers import AutoTokenizer, AutoModelForCausalLM
        dev = "cuda" if torch.cuda.is_available() else "cpu"
        tok = AutoTokenizer.from_pretrained(model)
        m = AutoModelForCausalLM.from_pretrained(model, torch_dtype=torch.float16 if dev == "cuda" else torch.float32).to(dev).eval()
        _LLM.clear(); _LLM.update(key=model, tok=tok, m=m, dev=dev); STATE.update(state="ready", msg=f"{model} ready on {dev}")
    except Exception as e: STATE.update(state="error", msg=f"{type(e).__name__}: {e}")

def start_builtin(model):
    model = model or BUILTIN_MODELS[0]
    if _LLM.get("key") == model or STATE["state"] == "loading": return
    threading.Thread(target=_load_builtin, args=(model,), daemon=True).start()

def _llm(cfg, messages, json_mode=True):
    p = cfg["provider"]
    if p == "ollama":
        r = _post((cfg["base_url"] or "http://localhost:11434").rstrip("/") + "/api/chat", {"model": cfg["model"] or "qwen2.5:3b", "messages": messages, "stream": False, **({"format": "json"} if json_mode else {}), "options": {"temperature": 0}})
        return r["message"]["content"]
    if p == "openai":
        r = _post(cfg["base_url"].rstrip("/") + "/chat/completions", {"model": cfg["model"], "messages": messages, "temperature": 0}, cfg["api_key"])
        return r["choices"][0]["message"]["content"]
    model = cfg["model"] or BUILTIN_MODELS[0]
    if _LLM.get("key") != model: start_builtin(model); raise Loading(STATE["msg"] or "Local model is loading")
    import torch
    tok, m, dev = _LLM["tok"], _LLM["m"], _LLM["dev"]
    enc = tok(tok.apply_chat_template(messages, tokenize=False, add_generation_prompt=True), return_tensors="pt").to(dev)
    with torch.no_grad(): out = m.generate(**enc, max_new_tokens=300, do_sample=False)
    return tok.decode(out[0][enc["input_ids"].shape[1]:], skip_special_tokens=True)

def sanitize(spec, c, ctx):
    out = {}
    for lane in ("preprocess", "features"):
        v = spec.get(lane)
        if isinstance(v, list):
            names = [x.get("name") if isinstance(x, dict) else x for x in v]
            names = [n for n in names if n in c[lane]]
            if names: out[lane] = list(dict.fromkeys(names))
    if spec.get("model") in c["models"]: out["model"] = spec["model"]
    if spec.get("hpo") in ("none", "grid", "random"): out["hpo"] = spec["hpo"]
    mn = out.get("model") or ctx.get("model"); mp = spec.get("model_params")
    if isinstance(mp, dict) and mn in c["models"]:
        ps = c["models"][mn]["params"]; good = {}
        for k, v in mp.items():
            if k in ps:
                try: good[k] = (v if isinstance(v, bool) else str(v).lower() in ("1", "true")) if ps[k]["type"] == "bool" else {"int": int, "float": float}.get(ps[k]["type"], str)(v)
                except Exception: pass
        if good: out["model_params"] = good
    if spec.get("analysis") in ("none", "ablation", "learning_curve"): out["analysis"] = spec["analysis"]
    pr = spec.get("protocol")
    try:
        if isinstance(pr, dict) and pr.get("type") in ("holdout", "kfold", "seeds"):
            out["protocol"] = {"type": pr["type"], **({"k": max(2, min(int(pr.get("k", 5)), 20))} if pr["type"] == "kfold" else {}), **({"n_seeds": max(2, min(int(pr.get("n_seeds", 5)), 20))} if pr["type"] == "seeds" else {})}
    except Exception: pass
    if spec.get("run") is True: out["run"] = True
    return out

def chat(msg, ctx):
    cfg = get_cfg(); c = E.catalog()[ctx.get("domain", "nlp")]; rb = rules(msg, ctx, c)
    if cfg["provider"] == "rules": return rb
    msgs = [{"role": "system", "content": system_prompt(c, ctx)}, *SHOT, {"role": "user", "content": msg}]
    try: raw = llm(cfg, msgs)
    except Loading as e: return {"reply": f"{e} Using basic mode meanwhile. " + rb["reply"], "spec": rb.get("spec", {})}
    except Exception as e: return {"reply": f"Assistant model error: {e}. Using basic mode. " + rb["reply"], "spec": rb.get("spec", {})}
    if not raw.strip(): return {"reply": "The model returned no answer (it may have been cut off while thinking). Using basic mode. " + rb["reply"], "spec": rb.get("spec", {})}
    j = None
    try: j = json.JSONDecoder().raw_decode(raw[raw.index("{"):])[0]        # first JSON object; text or code fences around it are ignored
    except Exception: pass
    if not isinstance(j, dict): return {"reply": raw.strip()[:800] or rb["reply"], "spec": rb.get("spec", {})}
    spec = sanitize(j.get("spec") or {}, c, ctx) or rb.get("spec", {}); extra = fix_spec(spec, c)
    return {"reply": (str(j.get("reply") or rb["reply"]) + extra)[:900], "spec": spec}


# ---- reasoning blocks, live model lists ----
THINK = re.compile(r"<think>.*?</think>", re.S)
def strip_think(t):
    """Qwen3-style models may print their reasoning in <think>...</think> before the answer; keep only the answer (an unfinished block is dropped)."""
    t = THINK.sub("", t or "")
    return (t.split("<think>")[0] if "<think>" in t else t).strip()

def llm(cfg, messages, json_mode=True): return strip_think(_llm(cfg, messages, json_mode))

NONCHAT = re.compile(r"whisper|tts|embed|guard|moderat|rerank|image|audio|asr|speech|dall|diffusion|flux|transcrib", re.I)
def _get(url, key=""):
    h = {"Authorization": "Bearer " + key} if key else {}
    try:
        with urllib.request.urlopen(urllib.request.Request(url, headers=h), timeout=15) as r: return json.load(r)
    except urllib.error.HTTPError as e: raise RuntimeError(f"HTTP {e.code}: {e.read().decode(errors='ignore')[:160]}")
    except urllib.error.URLError as e: raise RuntimeError(f"cannot reach {url}: {e.reason}")

def list_models(provider, base_url, key=""):
    """Models the provider offers right now (names change often, so the app asks instead of hard-coding)."""
    base = base_url.rstrip("/"); local = re.match(r"https?://(localhost|127\.0\.0\.1|\[::1\])", base) is not None; rows = []
    if provider == "ollama": rows = [{"id": m["name"]} for m in _get(base + "/api/tags").get("models", [])]
    else:
        d = _get(base + "/models", key); rows = d.get("data", d) if isinstance(d, (dict, list)) else []
        rows = [r if isinstance(r, dict) else {"id": str(r)} for r in (rows if isinstance(rows, list) else [])]
    out = []; priced = any(r.get("pricing") for r in rows)         # provider-listed prices win; "local = free" applies only when no prices are listed
    for r in rows:
        i = str(r.get("id", "")).removeprefix("models/")
        if not i: continue
        pr = r.get("pricing") or {}; free = i.endswith(":free") or (str(pr.get("prompt")) in ("0", "0.0") and str(pr.get("completion")) in ("0", "0.0") if pr else (local and not priced))
        out.append({"id": i, "free": free, "qwen": "qwen" in i.lower(), "embedding": bool(re.search("embed", i, re.I))})
    key_ = lambda m: (not m["qwen"], not m["free"], m["id"].lower())
    return {"chat": sorted((m for m in out if not NONCHAT.search(m["id"])), key=key_), "embedding": sorted((m for m in out if m["embedding"]), key=key_)}
