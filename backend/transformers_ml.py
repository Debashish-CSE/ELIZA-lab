"""Hugging Face fine-tuning (text + image classification) on GPU/MPS/CPU."""
import copy, itertools, random
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.metrics import f1_score


def device_info():
    try:
        import torch
    except Exception as e:
        return {"torch": None, "cuda": False, "devices": [], "note": f"PyTorch not installed: {e}"}
    devs = []
    if torch.cuda.is_available():
        for i in range(torch.cuda.device_count()):
            free, total = torch.cuda.mem_get_info(i)
            devs.append({"name": torch.cuda.get_device_name(i), "total_gb": round(total / 1e9, 1), "free_gb": round(free / 1e9, 1)})
    mps = bool(getattr(torch.backends, "mps", None) and torch.backends.mps.is_available())
    return {"torch": torch.__version__, "cuda": torch.cuda.is_available(), "cuda_version": torch.version.cuda, "mps": mps, "devices": devs}


def run_transformer(R, log, domain, Xtr, ytr, Xte, kw, hpo, seed, out_dir):
    import torch
    torch.set_float32_matmul_precision("high")
    from torch.utils.data import DataLoader
    from transformers import (AutoTokenizer, AutoModelForSequenceClassification, AutoImageProcessor,
                              AutoModelForImageClassification, get_linear_schedule_with_warmup)
    from PIL import Image

    dev = "cuda" if torch.cuda.is_available() else ("mps" if getattr(torch.backends, "mps", None) and torch.backends.mps.is_available() else "cpu")
    log(f"Device: {dev}" + (f" ({torch.cuda.get_device_name(0)})" if dev == "cuda" else " - no GPU found, training will be slow"))
    classes = sorted(set(map(str, ytr))); c2i = {c: i for i, c in enumerate(classes)}
    y_i = np.array([c2i[str(v)] for v in ytr])
    idx = np.arange(len(y_i))
    try: tri, vai = train_test_split(idx, test_size=.1, stratify=y_i, random_state=seed)
    except ValueError: tri, vai = train_test_split(idx, test_size=.1, random_state=seed)
    mid = kw["model_id"]

    if domain == "nlp":
        tok = AutoTokenizer.from_pretrained(mid)
        def collate(b):
            enc = tok([x for x, _ in b], truncation=True, max_length=int(kw["max_length"]), padding=True, return_tensors="pt")
            enc["labels"] = torch.tensor([y for _, y in b]); return dict(enc)
    else:
        proc = AutoImageProcessor.from_pretrained(mid)
        def prep(a):
            a = np.asarray(a); a = np.stack([a] * 3, -1) if a.ndim == 2 else a; return Image.fromarray(a.astype("uint8"))
        def collate(b):
            return {"pixel_values": proc([prep(x) for x, _ in b], return_tensors="pt")["pixel_values"], "labels": torch.tensor([y for _, y in b])}

    tr_items = [(Xtr[i], int(y_i[i])) for i in tri]; va_items = [(Xtr[i], int(y_i[i])) for i in vai]; te_items = [(x, 0) for x in Xte]

    def train_one(p, t_no, n_trials):
        torch.manual_seed(seed); np.random.seed(seed); random.seed(seed)
        Model = AutoModelForSequenceClassification if domain == "nlp" else AutoModelForImageClassification
        model = Model.from_pretrained(mid, num_labels=len(classes), **({} if domain == "nlp" else {"ignore_mismatched_sizes": True})).to(dev)
        dl = DataLoader(tr_items, batch_size=int(p["batch_size"]), shuffle=True, collate_fn=collate)
        acc = max(1, int(p["grad_accum"])); steps = max(1, len(dl) * int(p["epochs"]) // acc)
        opt = torch.optim.AdamW(model.parameters(), lr=float(p["lr"]), weight_decay=float(p["weight_decay"]))
        sch = get_linear_schedule_with_warmup(opt, int(float(p["warmup_ratio"]) * steps), steps)
        w = None
        if p["class_weights"]:
            cnt = np.bincount(y_i[tri], minlength=len(classes)); w = torch.tensor(len(tri) / (len(classes) * np.maximum(cnt, 1)), dtype=torch.float, device=dev)
        lossf = torch.nn.CrossEntropyLoss(weight=w, label_smoothing=float(p["label_smoothing"]))
        amp = dev == "cuda" and bool(p["fp16"]); bf = False
        if amp and "deberta" in mid.lower():
            if torch.cuda.is_bf16_supported(): bf = True
            else: amp = False; log("DeBERTa-v3 is numerically unstable in fp16 on this GPU -> training in fp32")
        adt = torch.bfloat16 if bf else torch.float16
        scaler = torch.amp.GradScaler("cuda", enabled=amp and not bf)
        ctx = lambda: torch.autocast("cuda" if dev == "cuda" else "cpu", dtype=adt, enabled=amp)

        @torch.inference_mode()
        def predict(items):
            model.eval(); out = []
            for b in DataLoader(items, batch_size=64, collate_fn=collate):
                b = {k: v.to(dev) for k, v in b.items() if k != "labels"}
                with ctx(): out.append(torch.softmax(model(**b).logits.float(), -1).cpu().numpy())
            return np.concatenate(out)

        best_f1, best_state, bad, nan = -1.0, None, 0, 0
        for ep in range(int(p["epochs"])):
            model.train(); tot = n = 0
            for i, b in enumerate(dl):
                if R.get("cancel"): raise RuntimeError("Cancelled by user")
                y = b.pop("labels").to(dev); b = {k: v.to(dev) for k, v in b.items()}
                with ctx(): loss = lossf(model(**b).logits.float(), y) / acc
                if not torch.isfinite(loss):
                    nan += 1; opt.zero_grad()
                    if nan >= 5: raise RuntimeError("Loss became NaN/inf repeatedly. Lower the learning rate, disable fp16, or use another model.")
                    continue
                nan = 0; scaler.scale(loss).backward(); tot += loss.item() * acc; n += 1
                if (i + 1) % acc == 0 or i + 1 == len(dl):
                    scaler.unscale_(opt); torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                    scaler.step(opt); scaler.update(); sch.step(); opt.zero_grad()
                if i % 10 == 0: R["progress"] = round(R.get("_p0", 0) + R.get("_pw", 100) * (0.2 + 0.75 * (t_no + (ep + i / len(dl)) / int(p["epochs"])) / n_trials))
            vf = float(f1_score([l for _, l in va_items], predict(va_items).argmax(1), average="macro"))
            R["history"].append({"trial": t_no + 1, "epoch": ep + 1, "train_loss": round(tot / max(n, 1), 4), "val_f1": round(vf, 4)})
            log(f"trial {t_no+1}/{n_trials} epoch {ep+1}: loss {tot/max(n,1):.4f}  val macro-F1 {vf:.4f}")
            if vf > best_f1: best_f1, bad = vf, 0; best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
            else:
                bad += 1
                if bad >= int(p["patience"]): log("Early stopping"); break
        model.load_state_dict(best_state); pred = predict(te_items)  # class probabilities
        if p["save_model"] and out_dir is not None:
            model.save_pretrained(out_dir); (tok if domain == "nlp" else proc).save_pretrained(out_dir); log(f"Model saved to {out_dir}")
        del model, opt; torch.cuda.empty_cache() if dev == "cuda" else None
        return best_f1, pred

    combos = [dict()]
    grid = (hpo or {}).get("grid") or {}
    if (hpo or {}).get("method", "none") != "none" and grid:
        combos = [dict(zip(grid, v)) for v in itertools.product(*grid.values())]
        if hpo["method"] == "random": random.Random(seed).shuffle(combos); combos = combos[:int(hpo.get("n_iter", 5))]
    trials, best = [], (-1, None)
    for t, c in enumerate(combos):
        p = {**kw, **{k: type(kw[k])(v) if not isinstance(kw[k], bool) else v for k, v in c.items()}}
        if c: log(f"Trial {t+1}/{len(combos)}: {c}")
        vf, pred = train_one(p, t, len(combos)); trials.append({"params": {k: str(v) for k, v in c.items()}, "f1": vf})
        if vf > best[0]: best = (vf, pred, c)
    info = None
    if len(combos) > 1:
        info = {"best_params": {k: str(v) for k, v in best[2].items()}, "best_cv_f1": float(best[0]), "top": sorted(trials, key=lambda r: -r["f1"])[:10]}
    return np.array([classes[i] for i in best[1].argmax(1)]), info, best[1], classes


_CACHE = {}
def predict_transformer(path, domain, X, classes, max_length=128):
    import torch
    from transformers import AutoTokenizer, AutoModelForSequenceClassification, AutoImageProcessor, AutoModelForImageClassification
    from PIL import Image
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    key = str(path)
    if key not in _CACHE:
        _CACHE.clear()
        if domain == "nlp": _CACHE[key] = (AutoTokenizer.from_pretrained(path), AutoModelForSequenceClassification.from_pretrained(path).to(dev).eval())
        else: _CACHE[key] = (AutoImageProcessor.from_pretrained(path), AutoModelForImageClassification.from_pretrained(path).to(dev).eval())
    enc_, model = _CACHE[key]; labels, conf = [], []
    with torch.no_grad():
        for i in range(0, len(X), 32):
            b = X[i:i + 32]
            if domain == "nlp": enc = enc_(list(b), truncation=True, max_length=max_length, padding=True, return_tensors="pt")
            else: enc = enc_([Image.fromarray(np.stack([a] * 3, -1) if np.asarray(a).ndim == 2 else np.asarray(a)) for a in b], return_tensors="pt")
            p = torch.softmax(model(**{k: v.to(dev) for k, v in enc.items()}).logits.float(), -1).cpu().numpy()
            labels += [classes[j] for j in p.argmax(1)]; conf += p.max(1).tolist()
    return labels, conf
