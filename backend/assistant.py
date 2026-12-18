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

def get_cfg():
    try: return {**DEFAULT, **json.loads(CFG.read_text())}
    except Exception: return dict(DEFAULT)
def set_cfg(c):
    cur = get_cfg()
    for k in DEFAULT:
        if c.get(k) is not None: cur[k] = c[k]
    CFG.write_text(json.dumps(cur)); return cur

# ---------------- rule-based parser (always available) ----------------
KEYS = {"preprocess": {"lowercase": "lowercase", "url": "normalize_urls", "hashtag": "segment_hashtags", "stopword": "remove_stopwords", "stem": "stem", "special": "remove_special", "resize": "resize", "gray": "grayscale", "equaliz": "equalize", "blur": "blur", "flip": "aug_flip", "rotat": "aug_rotate"},
        "features": {"tf-idf": "tfidf", "tfidf": "tfidf", "bag of words": "bow", "char": "char_tfidf", "handcrafted": "handcrafted", "stylometric": "handcrafted", "vader": "vader", "afinn": "afinn", "pos": "pos_stanza", "stanza": "pos_stanza", "readab": "readability", "embedding": "hf_embed", "hog": "hog", "pixel": "pixels", "histogram": "color_hist", "pca": "pca", "scal": "standard"},
        "model": {"bert": "tf_nlp", "transformer": "tf_nlp", "vit": "tf_cv", "svm": "linear_svc", "svc": "svc", "logistic": "logreg", "naive bayes": "mnb", "random forest": "rf", "knn": "knn", "neighbo": "knn", "boost": "gb", "mlp": "mlp", "neural": "mlp", "sgd": "sgd"}}

def rules(msg, ctx, c):
    m = msg.lower()
    if any(w in m for w in ("explain", "result", "best", "why", "compare")):
        runs = ctx.get("runs", [])
        if not runs: return {"reply": "No finished runs yet. Run an experiment first."}
        b = max(runs, key=lambda r: r["f1"])
        return {"reply": f"Best so far: run {b['id']} ({b['model']}) with macro-F1 {b['f1']:.3f} and accuracy {b['accuracy']:.3f}. Open Experiments, tick runs and compare them."}
    spec = {}
    for lane in ("preprocess", "features"):
        hits = [v for k, v in KEYS[lane].items() if k in m and v in c[lane]]
        if hits: spec[lane] = list(dict.fromkeys(hits))
    for k, v in KEYS["model"].items():
        if re.search(r"\b" + re.escape(k), m) and v in c["models"]: spec["model"] = v; break
    if "grid" in m: spec["hpo"] = "grid"
    elif "random search" in m or "randomized" in m: spec["hpo"] = "random"
    mn = spec.get("model") or ctx.get("model")
    if mn in c["models"]:
        mp = {}
        for k in c["models"][mn]["params"]:
            g = re.search(r"\b" + re.escape(k) + r"\s*(?:=|:|of|to)?\s*(-?\d+\.?\d*(?:e-?\d+)?)", m)
            if g: mp[k] = g.group(1)
        if mp: spec["model_params"] = mp
    g = re.search(r"(\d+)[- ]fold", m)
    if g: spec["protocol"] = {"type": "kfold", "k": int(g.group(1))}
    g = re.search(r"(\d+)\s*(?:random )?seeds", m)
    if g: spec["protocol"] = {"type": "seeds", "n_seeds": int(g.group(1))}
    if "ablation" in m: spec["analysis"] = "ablation"
    elif "learning curve" in m: spec["analysis"] = "learning_curve"
    if re.search(r"\b(run|start|train|execute)\b", m): spec["run"] = True
    desc = "; ".join(f"{k} = {v}" for k, v in spec.items())
    return {"reply": (f"Set: {desc}." + (" Running now." if spec.get("run") else " Review the pipeline, then press Run.")) if spec else "I couldn't map that to steps. Try: 'lowercase, remove stopwords, TF-IDF, linear SVM with grid search, then run'.", "spec": spec}

# ---------------- LLM plumbing ----------------
def system_prompt(c, ctx):
    pm = lambda d: ", ".join(f"{k}({','.join(v['params'])})" for k, v in d.items())
    runs = "; ".join(f"{r['id']}:{r['model']} F1={r['f1']:.3f}" for r in ctx.get("runs", [])[-5:]) or "none"
    return ("You are the assistant inside ELIZA Lab, a machine-learning research app. Convert the user's request into experiment settings. "
            'Reply with ONE JSON object and nothing else: {"reply": "<short friendly answer>", "spec": {"preprocess": [names in order], "features": [names], "model": "<name>", "hpo": "none|grid|random", "model_params": {"param": value}, "protocol": {"type": "holdout|kfold|seeds", "k": 5}, "analysis": "none|ablation|learning_curve", "run": false}}. '
            "Include only the spec keys the user asked for. Use ONLY these names. "
            f"preprocess: {', '.join(c['preprocess'])}. features: {', '.join(c['features'])}. models (with params): {pm(c['models'])}. "
            f"Current model: {ctx.get('model')}. Recent runs: {runs}. If the user asks a question, answer in 'reply' and leave spec empty.")
SHOT = [{"role": "user", "content": "lowercase, remove stopwords, tf-idf, linear svm with C=10, grid search, then run it"},
        {"role": "assistant", "content": '{"reply": "Done - pipeline set and running.", "spec": {"preprocess": ["lowercase", "remove_stopwords"], "features": ["tfidf"], "model": "linear_svc", "hpo": "grid", "model_params": {"C": 10}, "run": true}}'}]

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

def llm(cfg, messages, json_mode=True):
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
    g = re.search(r"\{.*\}", raw, re.S)
    try: j = json.loads(g.group(0)) if g else None
    except Exception: j = None
    if not isinstance(j, dict): return {"reply": raw.strip()[:800] or rb["reply"], "spec": rb.get("spec", {})}
    spec = sanitize(j.get("spec") or {}, c, ctx) or rb.get("spec", {})
    return {"reply": str(j.get("reply") or rb["reply"])[:800], "spec": spec}
