"""K4 Hafta 11: guardrail varyantları + Factuality Error Rate (guardrail'li / guardrail'siz).

Girdi: work.json (kaynaklar), final_labels.json (s/u/b), proj/reports/etiketli_k3*.csv (hangi şablonda hangi cümle),
       cs_<model>.json (kompakt NLI skorları: [maxE_pencere, maxC_pencere, E_birlesik, C_birlesik]).
Kullanım: python3 analyze.py cs_convbert.json [cs_berturk.json ...] > rapor.md
"""
import csv, json, os, random, sys
BASE = os.environ.get("K4_BASE", "/home/claude/w")
sys.path.insert(0, os.environ.get("K4_SRC", BASE + "/proj"))
from src.guardrail.text_utils import extract_numbers, missing_entities

W = json.load(open(BASE + "/work.json", encoding="utf-8"))
L = json.load(open(BASE + "/final_labels.json"))
KEY = {(x["ds"], x["idx"], s): f"{n}:{j}" for n, x in enumerate(W) for j, s in enumerate(x["sents"])}
TPL = [("lora_orta", "etiketli_k3.csv", "val"), ("lora_uzun", "etiketli_k3_uzun.csv", "val"),
       ("zero_shot_uzun", "etiketli_k3_zs.csv", "test")]

# her şablon satırı = kullanıcıya gösterilen bir özet cümlesi
ROWS = []
for name, f, ds in TPL:
    for r in csv.DictReader(open(os.environ.get("K4_REPORTS", BASE + "/proj/reports") + f"/{f}", encoding="utf-8-sig")):
        k = KEY[(ds, int(r["ornek_idx"]), r["ozet_cumlesi"])]
        ROWS.append(dict(tpl=name, summ=f"{name}#{r['ornek_idx']}", key=k, lab=L[k][0]))

GUARD = {}
for k in L:
    n, j = map(int, k.split(":"))
    src, s = W[n]["source"], W[n]["sents"][j]
    GUARD[k] = dict(num=bool(extract_numbers(s) - extract_numbers(src)), ent=bool(missing_entities(s, src)))


def flags(sc, thr=0.6, num=True, ent=True, concat=False):
    out = {}
    for k, v in sc.items():
        e = max(v[0], v[2]) if concat else v[0]
        out[k] = e < thr or (num and GUARD[k]["num"]) or (ent and GUARD[k]["ent"])
    return out


def prf(F, keys):
    tp = sum(F[k] and L[k][0] == "u" for k in keys); fp = sum(F[k] and L[k][0] == "s" for k in keys)
    fn = sum((not F[k]) and L[k][0] == "u" for k in keys)
    P = tp / (tp + fp) if tp + fp else 0.0; R = tp / (tp + fn) if tp + fn else 0.0
    return P, R, (2 * P * R / (P + R) if P + R else 0.0), tp, fp, fn


def fer(F, rows):
    """Cümle ve özet düzeyinde FER. Guardrail'siz: tüm cümleler 'güvenilir' gösterilir.
    Guardrail'li: yalnız yeşil (bayraksız) cümleler güvenilir gösterilir; FER = yeşil cümlelerdeki uydurma oranı."""
    rows = [r for r in rows if r["lab"] != "b"]
    n = len(rows); u = sum(r["lab"] == "u" for r in rows)
    green = [r for r in rows if not F[r["key"]]]
    ug = sum(r["lab"] == "u" for r in green)
    S = {}
    for r in rows:
        S.setdefault(r["summ"], []).append(r)
    s_any = sum(any(r["lab"] == "u" for r in v) for v in S.values())
    s_any_g = sum(any(r["lab"] == "u" and not F[r["key"]] for r in v) for v in S.values())
    lost = sum(r["lab"] == "s" and F[r["key"]] for r in rows) / max(1, n - u)
    return dict(n=n, fer0=u / n, fer1=ug / max(1, len(green)), ns=len(S), sfer0=s_any / len(S),
                sfer1=s_any_g / len(S), lost=lost, kept=len(green) / n)


def boot(F, rows, B=2000, seed=0):
    """Özet düzeyinde bootstrap: FER (cümle) guardrail'siz-guardrail'li farkı için %95 GA."""
    rng = random.Random(seed); S = {}
    for r in rows:
        if r["lab"] != "b":
            S.setdefault(r["summ"], []).append(r)
    ids = list(S); vals = []
    for _ in range(B):
        rs = [r for i in (rng.choice(ids) for _ in ids) for r in S[i]]
        f = fer(F, rs); vals.append((f["fer0"], f["fer1"]))
    def ci(a):
        a = sorted(a); return a[int(.025 * B)], a[int(.975 * B)]
    return ci([v[0] for v in vals]), ci([v[1] for v in vals]), ci([v[0] - v[1] for v in vals])


if __name__ == "__main__":
    uniq = [k for k in L if L[k][0] != "b"]
    print(f"Benzersiz etiketli cümle: {len(uniq)} (uydurma {sum(L[k][0]=='u' for k in uniq)}); "
          f"gösterilen satır: {sum(r['lab']!='b' for r in ROWS)}\n")
    for path in sys.argv[1:]:
        d = json.load(open(path)); sc = d["scores"]
        print(f"\n## {d['model']}  ({d.get('device','?')}, {d.get('pairs','?')} çift, {d.get('seconds','?')} s)\n")
        print("| varyant | P | R | F1 | TP | FP | FN |\n|---|---|---|---|---|---|---|")
        for lbl, kw in [("yalnız NLI (e<0.6)", dict(num=False, ent=False)),
                        ("+ sayı koruması (eski varsayılan)", dict(ent=False)),
                        ("+ sayı + varlık koruması (yeni)", {}),
                        ("+ sayı + varlık + birleşik pencere", dict(concat=True))]:
            P, R, F1, tp, fp, fn = prf(flags(sc, **kw), uniq)
            print(f"| {lbl} | {P:.3f} | {R:.3f} | {F1:.3f} | {tp} | {fp} | {fn} |")
        print("\nEşik taraması (sayı+varlık):", ", ".join(
            f"{t}: F1={prf(flags(sc, thr=t), uniq)[2]:.3f}/R={prf(flags(sc, thr=t), uniq)[1]:.2f}"
            for t in (0.3, 0.5, 0.6, 0.7, 0.8, 0.9)))


def fer_table(configs):
    """configs: [(etiket, flags_dict)] -> markdown FER tablosu (tüm şablonlar + şablon bazında)."""
    out = ["| Guardrail | FER cümle | %95 GA | FER özet (≥1 uydurma) | yeşil kalan cümle | kaybedilen doğru cümle |",
           "|---|---|---|---|---|---|"]
    base = None
    for lbl, F in configs:
        f = fer(F, ROWS)
        c0, c1, cd = boot(F, ROWS)
        if base is None:
            out.append(f"| Yok (tüm cümleler güvenilir sayılır) | {f['fer0']:.1%} | [{c0[0]:.1%}, {c0[1]:.1%}] | "
                       f"{f['sfer0']:.1%} | 100% | 0% |")
            base = True
        out.append(f"| {lbl} | {f['fer1']:.1%} | [{c1[0]:.1%}, {c1[1]:.1%}] | {f['sfer1']:.1%} | "
                   f"{f['kept']:.0%} | {f['lost']:.1%} |")
    return "\n".join(out)


def fer_by_template(F):
    out = ["| Şablon | n cümle | n özet | FER yok | FER guardrail | FER özet yok | FER özet guardrail |",
           "|---|---|---|---|---|---|---|"]
    for name, _, _ in TPL:
        f = fer(F, [r for r in ROWS if r["tpl"] == name])
        out.append(f"| {name} | {f['n']} | {f['ns']} | {f['fer0']:.1%} | {f['fer1']:.1%} | {f['sfer0']:.1%} | {f['sfer1']:.1%} |")
    return "\n".join(out)


if __name__ == "__main__" and os.environ.get("K4_FER"):
    for path in sys.argv[1:]:
        sc = json.load(open(path))["scores"]
        print(f"\n### FER: {path}\n")
        print(fer_table([("Eski (NLI + sayı)", flags(sc, ent=False)),
                         ("Yeni (NLI + sayı + varlık + birleşik)", flags(sc, concat=True))]))


def cv_flags(sc, concat=True, k=5, seed=0, grid=None):
    """Kaynak metne göre gruplu k-katlı CV: eşik eğitim katlarında F1'e göre seçilir, test katına uygulanır.
    Dönüş: (katdışı bayraklar, seçilen eşikler)."""
    grid = grid or [round(0.05 * i, 2) for i in range(1, 20)]
    srcs = sorted({k_.split(":")[0] for k_ in sc}, key=int)
    rng = random.Random(seed); rng.shuffle(srcs)
    fold = {s: i % k for i, s in enumerate(srcs)}
    keys = [x for x in sc if L[x][0] != "b"]
    out, chosen = {}, []
    full = {t: flags(sc, thr=t, concat=concat) for t in grid}
    for f in range(k):
        tr = [x for x in keys if fold[x.split(":")[0]] != f]
        best = max(grid, key=lambda t: (prf(full[t], tr)[2], -abs(t - 0.6)))
        chosen.append(best)
        for x in sc:
            if fold[x.split(":")[0]] == f:
                out[x] = full[best][x]
    return out, chosen


if __name__ == "__main__" and os.environ.get("K4_CV"):
    uniq = [k_ for k_ in L if L[k_][0] != "b"]
    print("\n## Gruplu 5-katlı CV (eşik eğitim katlarında seçildi; sayı+varlık koruması açık)\n")
    print("| model | birleşik pencere | seçilen eşikler | P | R | F1 | FER cümle | FER özet | kaybedilen doğru |")
    print("|---|---|---|---|---|---|---|---|---|")
    for path in sys.argv[1:]:
        sc = json.load(open(path))["scores"]
        for concat in (False, True):
            F, ch = cv_flags(sc, concat=concat)
            P, R, F1, *_ = prf(F, uniq); fr = fer(F, ROWS)
            print(f"| {path} | {'evet' if concat else 'hayır'} | {ch} | {P:.3f} | {R:.3f} | {F1:.3f} | "
                  f"{fr['fer1']:.1%} | {fr['sfer1']:.1%} | {fr['lost']:.1%} |")
    print(f"\nGuardrail'siz: FER cümle {fer({k_: False for k_ in L}, ROWS)['fer0']:.1%}, "
          f"FER özet {fer({k_: False for k_ in L}, ROWS)['sfer0']:.1%}")
