"""NLI skorlama + disk önbelleği. Dönüş: (entailment, neutral, contradiction)."""
import json, os, time, hashlib
import torch
from transformers import AutoTokenizer, AutoModelForSequenceClassification

CACHE_DIR = "/home/claude/rules/cache"; os.makedirs(CACHE_DIR, exist_ok=True)

def _cache_path(model):
    return f"{CACHE_DIR}/{model.replace('/', '__')}.json"

def _label_idx(id2label):
    m = {v.lower(): int(k) for k, v in id2label.items()}
    def find(*names):
        for n in names:
            for k, i in m.items():
                if k.startswith(n): return i
        return None
    e, n, c = find("entail"), find("neutral", "not_entail"), find("contra")
    if e is None or n is None: raise KeyError(m)
    return e, n, c

def score(model, pairs, batch=16, max_length=512, log=True):
    path = _cache_path(model)
    cache = json.load(open(path)) if os.path.exists(path) else {}
    key = lambda p, h: p + "\x1f" + h
    todo = sorted({(p, h) for p, h in pairs if key(p, h) not in cache}, key=lambda x: len(x[0]) + len(x[1]))
    if todo:
        tok = AutoTokenizer.from_pretrained(model)
        mod = AutoModelForSequenceClassification.from_pretrained(model, dtype=torch.float32).eval()
        e, n, c = _label_idx(mod.config.id2label)
        torch.set_num_threads(os.cpu_count())
        t = time.time()
        for s in range(0, len(todo), batch):
            ch = todo[s:s + batch]
            x = tok([p for p, _ in ch], [h for _, h in ch], return_tensors="pt", padding=True,
                    truncation="only_first", max_length=max_length)
            x.pop("token_type_ids", None) if "token_type_ids" not in tok.model_input_names else None
            with torch.no_grad():
                pr = torch.softmax(mod(**x).logits.float(), -1).tolist()
            for (p, h), r in zip(ch, pr):
                cache[key(p, h)] = [r[e], r[n], r[c] if c is not None else 0.0]
            if log and (s // batch) % 25 == 0:
                print(f"  {model}: {s+len(ch)}/{len(todo)} {time.time()-t:.0f}s", flush=True)
                json.dump(cache, open(path, "w"))
        json.dump(cache, open(path, "w"))
    return [cache[key(p, h)] for p, h in pairs]
