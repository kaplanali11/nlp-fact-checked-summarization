import pickle, copy, random, numpy as np, sys
from nli import score
from evaluate import prf, best_t, guards, cv
A0,B0,pop=pickle.load(open("ab.pkl","rb"))
CFG=dict(num="src",ent="src",cur=1,neg=1)
MD="MoritzLaurer/mDeBERTa-v3-base-xnli-multilingual-nli-2mil7"; BG="MoritzLaurer/bge-m3-zeroshot-v2.0"
def load(S):
    S=copy.deepcopy(S); pairs=[(p,r["hyp"]) for r in S for p in r["prem"]]
    a=score(MD,pairs,log=False); b=score(BG,pairs,log=False); k=0
    for r in S:
        n=len(r["prem"]); r["pa"]=a[k:k+n]; r["pb"]=b[k:k+n]; k+=n
    return S
A,B=load(A0),load(B0)
def setE(S,mode):
    for r in S:
        ea=[p[0] for p in r["pa"]]; eb=[p[0] for p in r["pb"]]
        if mode=="md": e=ea
        elif mode=="bg": e=eb
        elif mode=="mean": e=[(x+y)/2 for x,y in zip(ea,eb)]
        elif mode=="min": e=[min(x,y) for x,y in zip(ea,eb)]
        be=max(range(len(e)),key=lambda j:e[j]); r["e"]=e[be]; r["ev"]=r["prem"][be]; r["_g"]=guards(r,CFG)
def boot(S, fa, fb, n=2000):
    rnd=random.Random(0); gs=sorted({r["group"] for r in S}); by={g:[i for i,r in enumerate(S) if r["group"]==g] for g in gs}; d=[]
    for _ in range(n):
        idx=[i for g in (rnd.choice(gs) for _ in gs) for i in by[g]]
        R=[S[i] for i in idx]; d.append(prf(R,[fb[i] for i in idx])[2]-prf(R,[fa[i] for i in idx])[2])
    return np.mean(d), np.percentile(d,[2.5,97.5])
res={}
for mode in ["md","bg","mean","min"]:
    setE(A,mode); setE(B,mode); t=best_t(A,CFG)
    fa=[(r["e"]<t) or bool(r["_g"]) for r in A]; fb=[(r["e"]<t) or bool(r["_g"]) for r in B]
    res[mode]=(t,fa,fb)
    print(f"{mode:5s} τA={t:.2f} A F1={prf(A,fa)[2]:.3f} B F1={prf(B,fb)[2]:.3f} (P{prf(B,fb)[0]:.2f} R{prf(B,fb)[1]:.2f}) cvA={cv(A,CFG,reps=5)[0]:.3f} cvAB={cv(A+B,CFG,reps=5)[0]:.3f}",flush=True)
for S,i in ((A,1),(B,2)):
    m,ci=boot(S,res["md"][i],res["bg"][i]); print(("A" if i==1 else "B"),"bge - mDeBERTa F1 farkı: %.3f  %%95 GA [%.3f, %.3f]"%(m,ci[0],ci[1]))
