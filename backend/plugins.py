"""Plugins: Python files that add preprocessing, feature, augmentation or model steps. A plugin is ordinary code that runs with your permissions, so it is only ever installed by you, explicitly."""
import hashlib, importlib.util, re
import numpy as np
from fastapi import APIRouter, UploadFile, File, Form, HTTPException
from fastapi.responses import PlainTextResponse
from . import engine as E

router = APIRouter(prefix="/api/plugins")
DIR = E.ROOT / "plugins"; DIR.mkdir(parents=True, exist_ok=True)
LOADED = {}          # file -> {"name", "sha256", "steps": [ids], "error"}
KINDS = {"preprocess": 1, "augment": 2, "feature": 3}

TEMPLATE = '''# ELIZA Lab plugin. Save as <name>.py and install it in Settings > Plugins.
# Plugin step ids are prefixed with x_ automatically.
def strip_digits(text, keep=0):                 # preprocess: one item in, one item out
    return "".join(c for c in text if not c.isdigit())

class TextLength:                               # feature: fit / transform (names is optional)
    def fit(self, X, y=None): return self
    def transform(self, X): return [[len(t)] for t in X]
    def names(self): return ["length"]

STEPS = [
  {"domain": "nlp", "kind": "preprocess", "id": "strip_digits", "label": "Strip digits", "help": "Removes all digits.", "fn": strip_digits, "params": {}},
  {"domain": "nlp", "kind": "feature", "id": "text_length", "label": "Text length", "help": "Number of characters.", "factory": TextLength, "params": {}},
  # {"domain": "nlp", "kind": "model", "id": "my_model", "label": "My model", "help": "...", "builder": lambda C=1.0: LogisticRegression(C=C),
  #  "params": {"C": {"type": "float", "default": 1.0, "help": "Regularisation."}}, "grid": {"C": [0.1, 1, 10]}},
]
'''

class _Feat:
    """Lets plugin features return plain lists; the engine receives a 2-D numeric array."""
    def __init__(self, inner): self.inner = inner
    def fit(self, X, y=None): self.inner.fit(X, y); return self
    def transform(self, X):
        o = self.inner.transform(X)
        if not hasattr(o, "shape"): o = np.asarray(o, float)
        return o.reshape(-1, 1) if o.ndim == 1 else o
    def names(self): return list(self.inner.names()) if hasattr(self.inner, "names") else []

def _params(d): return {k: E.P(v["type"], v["default"], v.get("help", ""), v.get("choices")) for k, v in (d or {}).items()}

def _register(stem, mod):
    ids = []
    for s in mod.STEPS:
        dom, kind, sid = s["domain"], s["kind"], "x_" + re.sub(r"\W", "_", str(s["id"])); p = _params(s.get("params")); head = (str(s["label"]), str(s.get("help", "")))
        if dom not in E.DOMAINS: raise ValueError(f"unknown domain '{dom}'")
        if sid in E.MODELS or any(sid in t for t in (E.DOMAINS[dom][1], E.DOMAINS[dom][2], E.DOMAINS[dom][3])): raise ValueError(f"step id '{sid}' already exists")
        if kind == "model": E.MODELS[sid] = (*head, s["builder"], p, s.get("grid") or {}); E.DOMAIN_MODELS[dom].append(sid)
        elif kind in KINDS: E.DOMAINS[dom][KINDS[kind]][sid] = (*head, s["fn"] if kind != "feature" else (lambda f=s["factory"], **kw: _Feat(f(**kw))), p)
        else: raise ValueError(f"unknown kind '{kind}'")
        ids.append(sid)
    return ids

def _unregister(ids):
    for sid in ids:
        E.MODELS.pop(sid, None)
        for m in E.DOMAIN_MODELS.values():
            if sid in m: m.remove(sid)
        for dom in E.DOMAINS.values():
            for t in dom[1:]: t.pop(sid, None)

def load(path):
    raw = path.read_bytes(); info = {"name": path.stem, "sha256": hashlib.sha256(raw).hexdigest(), "steps": [], "error": None}
    try:
        sp = importlib.util.spec_from_file_location("eliza_plugin_" + path.stem, path); mod = importlib.util.module_from_spec(sp); sp.loader.exec_module(mod); info["steps"] = _register(path.stem, mod)
    except Exception as e: info["error"] = f"{type(e).__name__}: {e}"
    LOADED[path.name] = info; return info

def load_all():
    for p in sorted(DIR.glob("*.py")): load(p)
load_all()

@router.get("")
def listing(): return [{"file": f, **i} for f, i in LOADED.items()]

@router.get("/template", response_class=PlainTextResponse)
def template(): return TEMPLATE

@router.post("")
async def install(file: UploadFile = File(...), confirm: str = Form("")):
    if confirm != "yes": raise HTTPException(400, "Confirm that you have read this plugin and trust it")
    name = re.sub(r"[^\w.-]", "_", file.filename or ""); raw = await file.read()
    if not name.endswith(".py") or len(name) < 4: raise HTTPException(400, "A plugin is a .py file")
    if len(raw) > 200_000: raise HTTPException(413, "Plugin files are limited to 200 KB")
    if name in LOADED: _unregister(LOADED[name]["steps"])
    p = DIR / name; old = p.read_bytes() if p.exists() else None; p.write_bytes(raw); info = load(p)
    if info["error"]:                                         # never keep a plugin that fails to load
        _unregister(info["steps"]); LOADED.pop(name, None); (p.write_bytes(old) if old else p.unlink()); (load(p) if old else None)
        raise HTTPException(400, f"Plugin rejected: {info['error']}")
    return {"file": name, **info}

@router.delete("/{name}")
def remove(name: str):
    if name not in LOADED: raise HTTPException(404, "unknown plugin")
    _unregister(LOADED.pop(name)["steps"]); (DIR / name).unlink(missing_ok=True); return {"ok": True}
