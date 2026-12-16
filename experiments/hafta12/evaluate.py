import pickle, random, sys
import numpy as np
sys.path.insert(0, "/home/claude/sm")
from src.guardrail.text_utils import extract_numbers, missing_entities
from rules import missing_entities2, negation_mismatch

def scope(r, s):
    return {"src": r["src"], "ev": r["ev"], "prem": " ".join(r["prem"])}[s]

def guards(r, cfg):
    g = []
    if cfg.get("num"):
        if extract_numbers(r["hyp"]) - extract_numbers(scope(r, cfg["num"])): g.append("num")
    if cfg.get("ent"):
        f = missing_entities2 if cfg.get("cur") else missing_entities
        if f(r["hyp"], scope(r, cfg["ent"])): g.append("ent")
    if cfg.get("neg") and negation_mismatch(r["hyp"], r["ev"], r["src"]): g.append("neg")
    return g

def flags(rows, cfg, t):
    return [(r["e"] < t) or bool(r["_g"]) for r in rows]

def prf(rows, fl):
    tp = sum(r["w"] for r, f in zip(rows, fl) if f and r["y"]); fp = sum(r["w"] for r, f in zip(rows, fl) if f and not r["y"])
    fn = sum(r["w"] for r, f in zip(rows, fl) if not f and r["y"])
    p = tp / max(1e-9, tp + fp); rc = tp / max(1e-9, tp + fn)
    return p, rc, 2 * p * rc / max(1e-9, p + rc)

GRID = [round(x, 2) for x in np.arange(0.02, 0.96, 0.01)]
def best_t(rows, cfg):
    return max((prf(rows, flags(rows, cfg, t))[2], -abs(t - .2), t) for t in GRID)[2]

def cv(rows, cfg, reps=10, k=5):
    gs = sorted({r["group"] for r in rows}); out = []; ts = []
    for s in range(reps):
        rnd = random.Random(s); g = gs[:]; rnd.shuffle(g); fold = {x: i % k for i, x in enumerate(g)}
        preds = {}
        for i in range(k):
            tr = [r for r in rows if fold[r["group"]] != i]; te = [r for r in rows if fold[r["group"]] == i]
            t = best_t(tr, cfg); ts.append(t)
            for r, f in zip(te, flags(te, cfg, t)): preds[id(r)] = f
        out.append(prf(rows, [preds[id(r)] for r in rows])[2])
    return float(np.mean(out)), float(np.median(ts))

def run(A, B, cfg, t=0.20, do_cv=True):
    for r in A + B: r["_g"] = guards(r, cfg)
    a = prf(A, flags(A, cfg, t)); b = prf(B, flags(B, cfg, t))
    res = dict(A_P=a[0], A_R=a[1], A_F1=a[2], B_P=b[0], B_R=b[1], B_F1=b[2])
    for c in ("lora_D2_encNR6", "lora_F_greedy"):
        Bc = [r for r in B if r["cfg"] == c]; res[c.split("_")[1] + "_F1"] = prf(Bc, flags(Bc, cfg, t))[2]
    if do_cv:
        res["A_cvF1"], res["A_cvT"] = cv(A, cfg)
        res["AB_cvF1"], res["AB_cvT"] = cv(A + B, cfg)
    return res
