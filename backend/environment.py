"""Python environment check: are the packages this app needs installed, at a usable version, and what exactly is installed (lock file)."""
import platform, sys
from importlib import metadata
from pathlib import Path
from fastapi import APIRouter
from fastapi.responses import PlainTextResponse

router = APIRouter(prefix="/api/environment")
REQ = Path(__file__).resolve().parent.parent / "requirements.txt"
EXTRA = ("torch",)       # installed separately by the app, so it is not in requirements.txt

def check(lines):
    try: from packaging.requirements import Requirement
    except ImportError: Requirement = None
    out = []
    for raw in lines:
        line = raw.split("#")[0].strip()
        if not line or line.startswith("-"): continue
        try:
            r = Requirement(line) if Requirement else None; name, spec = (r.name, str(r.specifier)) if r else (line.split(">")[0].split("=")[0].split("[")[0].strip(), "")
            if r and r.marker and not r.marker.evaluate(): continue
            try: v = metadata.version(name)
            except metadata.PackageNotFoundError: out.append({"name": name, "required": spec or "any", "installed": None, "status": "missing"}); continue
            ok = True if not (r and r.specifier) else r.specifier.contains(v, prereleases=True)
            out.append({"name": name, "required": spec or "any", "installed": v, "status": "ok" if ok else "wrong version"})
        except Exception as e: out.append({"name": line, "required": "", "installed": None, "status": f"unreadable ({type(e).__name__})"})
    return out

def packages():
    rows = check(REQ.read_text(encoding="utf-8").splitlines() if REQ.exists() else [])
    for n in EXTRA:
        try: rows.append({"name": n, "required": "any", "installed": metadata.version(n), "status": "ok"})
        except metadata.PackageNotFoundError: rows.append({"name": n, "required": "any", "installed": None, "status": "missing"})
    return rows

@router.get("")
def environment():
    rows = packages(); bad = [r for r in rows if r["status"] != "ok"]
    return {"python": sys.version.split()[0], "platform": platform.platform(), "executable": sys.executable, "packages": rows, "problems": len(bad),
            "advice": "Reinstall the Python engine (or run: pip install -r requirements.txt in its environment) to fix: " + ", ".join(r["name"] for r in bad) if bad else None}

@router.get("/lock", response_class=PlainTextResponse)
def lock():
    """Exact versions of the app's packages, in requirements.txt form, for reproducing this environment."""
    return f"# ELIZA Lab environment, Python {sys.version.split()[0]}, {platform.platform()}\n" + "".join(f"{r['name']}=={r['installed']}\n" for r in packages() if r["installed"])
