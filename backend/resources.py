"""Live CPU, memory, GPU and disk readings, plus warnings when a run is likely to fail for lack of space or memory."""
import shutil, subprocess, time
from fastapi import APIRouter
from . import engine as E

router = APIRouter(prefix="/api")
_gpu = {"t": 0.0, "v": None}

def gpu():
    """NVIDIA only (via nvidia-smi); cached for 2 s so polling stays cheap. None when there is no NVIDIA GPU or driver."""
    if time.time() - _gpu["t"] < 2: return _gpu["v"]
    _gpu["t"] = time.time(); _gpu["v"] = None
    exe = shutil.which("nvidia-smi")
    if exe:
        try:
            o = subprocess.run([exe, "--query-gpu=name,utilization.gpu,memory.used,memory.total", "--format=csv,noheader,nounits"], capture_output=True, text=True, timeout=3).stdout.splitlines()[0].split(",")
            _gpu["v"] = {"name": o[0].strip(), "util": float(o[1]), "mem_used_mb": float(o[2]), "mem_total_mb": float(o[3])}
        except Exception: pass
    return _gpu["v"]

@router.get("/resources")
def resources():
    out = {"cpu": None, "cpu_threads": None, "ram": None, "gpu": gpu(), "warnings": []}
    try:
        import psutil
        out["cpu"] = psutil.cpu_percent(interval=None); out["cpu_threads"] = psutil.cpu_count(); m = psutil.virtual_memory()
        out["ram"] = {"used_gb": round((m.total - m.available) / 2 ** 30, 1), "total_gb": round(m.total / 2 ** 30, 1), "percent": m.percent}
        if m.percent > 90: out["warnings"].append(f"Memory is {m.percent:.0f}% full; large runs may fail. Close other programs or reduce the batch size.")
    except Exception: pass
    try:
        d = shutil.disk_usage(E.ROOT); out["disk"] = {"path": str(E.ROOT.parent), "free_gb": round(d.free / 2 ** 30, 1), "total_gb": round(d.total / 2 ** 30, 1)}
        if d.free < 2 * 2 ** 30: out["warnings"].append(f"Only {d.free / 2 ** 30:.1f} GB free where your data and models are saved ({E.ROOT.parent}). Free space or choose another folder in Settings.")
    except Exception: out["disk"] = None
    return out
