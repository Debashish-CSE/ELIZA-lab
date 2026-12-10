"""Evaluation statistics: metrics, bootstrap CIs, calibration, significance tests. Pure numpy/scipy/sklearn."""
import numpy as np
from scipy import stats as ss
from sklearn.metrics import (confusion_matrix, matthews_corrcoef, cohen_kappa_score, precision_recall_fscore_support, roc_auc_score)

def _f1_cm(cm):
    tp = np.diag(cm).astype(float); fp = cm.sum(0) - tp; fn = cm.sum(1) - tp; d = 2 * tp + fp + fn
    present = (cm.sum(1) + cm.sum(0)) > 0
    return float(np.where(d > 0, 2 * tp / np.maximum(d, 1), 0)[present].mean())

def bootstrap_ci(yi, pi, K, B=1000, seed=0):
    """95% percentile bootstrap CI of accuracy and macro-F1 over test items."""
    n = len(yi); B = int(min(B, max(100, 2e7 // max(n, 1)))); rng = np.random.default_rng(seed)
    idx = rng.integers(0, n, (B, n)); acc, f1 = np.empty(B), np.empty(B)
    for b in range(B):
        cm = np.bincount(yi[idx[b]] * K + pi[idx[b]], minlength=K * K).reshape(K, K)
        acc[b] = np.trace(cm) / n; f1[b] = _f1_cm(cm)
    q = lambda a: [float(np.percentile(a, 2.5)), float(np.percentile(a, 97.5))]
    return {"accuracy": q(acc), "f1": q(f1)}

def paired_bootstrap_diff(y, pa, pb, labels, B=2000, seed=0):
    li = {l: i for i, l in enumerate(labels)}; K = len(labels); y, pa, pb = [np.array([li[str(v)] for v in a]) for a in (y, pa, pb)]
    n = len(y); B = int(min(B, max(200, 2e7 // max(n, 1)))); rng = np.random.default_rng(seed); d = np.empty(B)
    for b in range(B):
        i = rng.integers(0, n, n)
        d[b] = _f1_cm(np.bincount(y[i] * K + pa[i], minlength=K * K).reshape(K, K)) - _f1_cm(np.bincount(y[i] * K + pb[i], minlength=K * K).reshape(K, K))
    p = float(min(1.0, 2 * min((d <= 0).mean(), (d >= 0).mean())))
    return {"delta_f1": float(_f1_cm(np.bincount(y * K + pa, minlength=K * K).reshape(K, K)) - _f1_cm(np.bincount(y * K + pb, minlength=K * K).reshape(K, K))),
            "ci95": [float(np.percentile(d, 2.5)), float(np.percentile(d, 97.5))], "p_bootstrap": p}

def mcnemar(y, pa, pb):
    y, pa, pb = (np.asarray(v).astype(str) for v in (y, pa, pb)); b = int(((pa == y) & (pb != y)).sum()); c = int(((pa != y) & (pb == y)).sum())
    return {"a_only_correct": b, "b_only_correct": c, "p": float(ss.binomtest(min(b, c), b + c, 0.5).pvalue) if b + c else 1.0}

def paired_tests(a, b):
    a, b = np.asarray(a, float), np.asarray(b, float); out = {"n": len(a), "mean_diff": float((a - b).mean())}
    try: t = ss.ttest_rel(a, b); out["t_p"] = float(t.pvalue)
    except Exception: out["t_p"] = None
    try: out["wilcoxon_p"] = float(ss.wilcoxon(a, b).pvalue) if np.any(a != b) else 1.0
    except Exception: out["wilcoxon_p"] = None
    return out

def ece_brier(P, yi, bins=15):
    conf, pred = P.max(1), P.argmax(1); ok = (pred == yi).astype(float); e = 0.0; pts = []
    edges = np.linspace(0, 1, bins + 1)
    for lo, hi in zip(edges[:-1], edges[1:]):
        m = (conf > lo) & (conf <= hi)
        if m.any(): e += m.mean() * abs(ok[m].mean() - conf[m].mean()); pts.append([float(conf[m].mean()), float(ok[m].mean()), int(m.sum())])
    return float(e), float(((P - np.eye(P.shape[1])[yi]) ** 2).sum(1).mean()), pts

def compute_result(yte, yp, labels=None, scores=None, score_classes=None, probs_ok=False, seed=0, boot=True):
    yte, yp = np.asarray(yte).astype(str), np.asarray(yp).astype(str)
    labels = sorted(labels) if labels is not None else sorted(set(yte) | set(yp)); K = len(labels); li = {l: i for i, l in enumerate(labels)}
    yi = np.array([li[v] for v in yte]); pi = np.array([li[v] for v in yp]); cm = confusion_matrix(yi, pi, labels=range(K))
    present = [i for i in range(K) if cm[i].sum() + cm[:, i].sum() > 0]
    pr, rc, f1, sup = precision_recall_fscore_support(yi, pi, labels=range(K), zero_division=0)
    n = len(yi); r = {"accuracy": float(np.trace(cm) / n), "balanced_accuracy": float(np.mean([rc[i] for i in range(K) if sup[i] > 0])),
        "precision": float(pr[present].mean()), "recall": float(rc[present].mean()), "f1": float(f1[present].mean()),
        "f1_weighted": float((f1 * sup).sum() / max(sup.sum(), 1)), "mcc": float(matthews_corrcoef(yi, pi)),
        "kappa": float(np.nan_to_num(cohen_kappa_score(yi, pi))), "labels": labels, "confusion": cm.tolist(), "n_test": n,
        "per_class": [{"label": labels[i], "precision": float(pr[i]), "recall": float(rc[i]), "f1": float(f1[i]), "support": int(sup[i])} for i in range(K)]}
    if scores is not None and score_classes is not None:
        S = np.zeros((n, K)); sc = np.asarray(scores)
        if sc.ndim == 1: sc = np.stack([-sc, sc], 1)
        for j, c in enumerate(score_classes):
            if str(c) in li: S[:, li[str(c)]] = sc[:, j]
        aucs = [roc_auc_score(yi == k, S[:, k]) for k in range(K) if 0 < (yi == k).sum() < n]
        if aucs: r["roc_auc"] = float(np.mean(aucs))
        if probs_ok:
            r["ece"], r["brier"], r["reliability"] = ece_brier(S, yi)
    if boot and n >= 10 and K >= 2: r["ci95"] = bootstrap_ci(yi, pi, K, seed=seed)
    return r

KEYS = ("accuracy", "balanced_accuracy", "precision", "recall", "f1", "f1_weighted", "mcc", "kappa", "roc_auc", "ece", "brier")
def aggregate(rs):
    if len(rs) == 1: return rs[0]
    ks = [k for k in KEYS if all(r.get(k) is not None for r in rs)]; n = len(rs); t = ss.t.ppf(.975, n - 1)
    out = {k: float(np.mean([r[k] for r in rs])) for k in ks}; out["std"] = {k: float(np.std([r[k] for r in rs], ddof=1)) for k in ks}
    out["ci95"] = {k: [out[k] - t * out["std"][k] / np.sqrt(n), out[k] + t * out["std"][k] / np.sqrt(n)] for k in ks}
    out["n_splits"] = n; out["per_split"] = {k: [r[k] for r in rs] for k in ("f1", "accuracy")}
    out["labels"] = rs[0]["labels"]; out["confusion"] = np.sum([np.array(r["confusion"]) for r in rs], 0).tolist(); out["n_test"] = int(sum(r["n_test"] for r in rs))
    out["per_class"] = [{"label": pc["label"], **{m: float(np.mean([r["per_class"][i][m] for r in rs])) for m in ("precision", "recall", "f1")}, "support": int(sum(r["per_class"][i]["support"] for r in rs))} for i, pc in enumerate(rs[0]["per_class"])]
    return out
