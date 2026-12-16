import pickle, numpy as np, random, sys
sys.path.insert(0,"/home/claude/sm")
from src.guardrail.text_utils import extract_numbers, missing_entities, negation_mismatch
from sklearn.linear_model import LogisticRegression
def X(r):
    ps=r["probs"]; be=max(range(len(ps)),key=lambda j:ps[j][0])
    g=bool(extract_numbers(r["hyp"])-extract_numbers(r["src"])) or bool(missing_entities(r["hyp"],r["src"])) or bool(negation_mismatch(r["hyp"],r["ev"],r["src"]))
    es=sorted([p[0] for p in ps],reverse=True)
    return [np.log(r["e"]+1e-4), ps[be][2], sum(p[2]>.9 for p in ps), np.mean([p[2] for p in ps]), es[1] if len(es)>1 else 0, float(g)]
def f1(y,w,pred):
    tp=(w*(pred&y)).sum();fp=(w*(pred&~y)).sum();fn=(w*(~pred&y)).sum()
    p=tp/max(1e-9,tp+fp);rc=tp/max(1e-9,tp+fn);return 2*p*rc/max(1e-9,p+rc)
def run(rows):
    Xs=np.array([X(r) for r in rows]); y=np.array([r["y"] for r in rows]); w=np.array([r["w"] for r in rows]); grp=[r["group"] for r in rows]; S=np.array([r["set"] for r in rows])
    gs=sorted(set(grp)); res=[]
    for s in range(5):
        rnd=random.Random(s);g=gs[:];rnd.shuffle(g);fold={x:i%5 for i,x in enumerate(g)}
        pred=np.zeros(len(rows),bool)
        for i in range(5):
            tr=np.array([fold[x]!=i for x in grp]); te=~tr
            clf=LogisticRegression(class_weight="balanced",max_iter=2000).fit(Xs[tr],y[tr],sample_weight=w[tr])
            ptr=clf.predict_proba(Xs[tr])[:,1]
            t=max((f1(y[tr],w[tr],ptr>=t),t) for t in np.arange(.1,.95,.025))[1]
            pred[te]=clf.predict_proba(Xs[te])[:,1]>=t
        res.append([f1(y[S==k],w[S==k],pred[S==k]) for k in "AB"]+[f1(y,w,pred)])
    return np.mean(res,0)
if __name__=="__main__":
    A,B,pop=pickle.load(open("ab.pkl","rb"))
    print("lojistik birleştirici CV: A F1=%.3f B F1=%.3f A+B F1=%.3f"%tuple(run(A+B)))
