"""Numerical and data operations for the factorized-bigram architecture."""
from __future__ import annotations
import hashlib
import json
import math
import re
import unicodedata
from pathlib import Path
import numpy as np

SPECIAL = ["<start>", "<end>", "<unknown>"]
MAX_VOCAB = 1024  # dense training is O(V^2) memory and O(V^3) time
DEFAULT = {"architecture":"factorized-bigram", "rank":32, "smoothing":.02,
           "temperature":.65, "tokenizer":"ascii-word", "normalization":"lower",
           "vocab_policy":"extend"}
REPO = Path(__file__).resolve().parents[2]
BIRTH = REPO / "dist/models"

def require(ok, message):
    if not ok:
        raise ValueError(message)

def canonical(x):
    return (json.dumps(x, sort_keys=True, indent=2, ensure_ascii=False, allow_nan=False)+"\n").encode()

def hash_bytes(x):
    return hashlib.sha256(x).hexdigest()

def config_validate(c):
    require(set(c)==set(DEFAULT), "Invalid configuration keys")
    require(c["architecture"]=="factorized-bigram", "Unsupported architecture")
    require(type(c["rank"]) is int and 1<=c["rank"]<=MAX_VOCAB, "Invalid rank")
    for k in ("smoothing","temperature"):
        require(type(c[k]) in (int,float) and math.isfinite(c[k]) and 1e-8<=c[k]<=100, f"Invalid {k}")
    require(c["tokenizer"] in ("ascii-word","unicode-word","character"), "Invalid tokenizer")
    require(c["normalization"] in ("lower","casefold","none"), "Invalid normalization")
    require(c["vocab_policy"] in ("extend","locked","rebuild"), "Invalid vocab policy")
    return c

def tokens(text, c):
    if c["normalization"]=="lower": text=text.lower()
    elif c["normalization"]=="casefold": text=unicodedata.normalize("NFC",text).casefold()
    if c["tokenizer"]=="ascii-word": return re.findall(r"[A-Za-z0-9]+|[.,!?]",text)
    if c["tokenizer"]=="unicode-word": return re.findall(r"[^\W_]+|[^\w\s]|_",text,re.UNICODE)
    return list(text)  # includes spaces/newlines; not grapheme clusters

def sentences(text):
    return [s for s in re.split(r"(?<=[.!?])\s+",text.strip()) if s]

def validate_data(rows):
    require(isinstance(rows,list) and len(rows)<=100000,"Invalid dataset")
    ids=set()
    for r in rows:
        require(isinstance(r,dict) and set(r)=={"id","kind","text","prompt","weight","split","source"}, "Invalid dataset record")
        require(isinstance(r["id"],str) and bool(r["id"]) and r["id"] not in ids,"Duplicate or invalid example ID")
        ids.add(r["id"])
        require(r["kind"] in ("text","correction") and r["split"] in ("train","eval"),"Invalid example type or split")
        require(all(isinstance(r[k],str) for k in ("text","prompt","source")), "Invalid example text")
        require(bool(r["text"].strip()) and bool(r["source"].strip()) and len(r["text"])+len(r["prompt"])<=1000000,"Empty or oversized example/source")
        require(r["kind"]=="correction" or not r["prompt"],"Text example cannot have prompt")
        require(type(r["weight"]) in (float,int) and math.isfinite(r["weight"]) and 0<r["weight"]<=1000,"Weight must be in (0, 1000]")
    return rows

def observed(rows,c):
    return {t for r in rows if r["split"]=="train" for s in (r["prompt"],r["text"]) for t in tokens(s,c)}

def vocab_for(rows,c,parent):
    words=observed(rows,c)
    if c["vocab_policy"]=="locked":
        missing=words-set(parent)
        require(not missing,f"Locked vocabulary: {len(missing)} unknown token(s): {sorted(missing)[:10]}")
        return list(parent)
    if c["vocab_policy"]=="extend":
        # Preserve IDs of existing tokens. A tokenizer/normalization change must use rebuild.
        return list(parent)+sorted(words-set(parent))
    return SPECIAL+sorted(words-set(SPECIAL))

def initial(prompt,c,vocab,ix=None):
    ix=ix if ix is not None else {t:i for i,t in enumerate(vocab)}
    return next((ix[t] for t in reversed(tokens(prompt,c)) if ix.get(t,0)>=3),0)

def pairs(r,c,vocab,ix):
    if r["kind"]=="correction":
        # Supervise the continuation from the actual inference state, not the prompt as a new sentence.
        continuation=tokens(r["text"],c)
        a=[initial(r["prompt"],c,vocab,ix)]+[ix.get(t,2) for t in continuation]+[1]
        yield from zip(a,a[1:])
    else:
        for s in sentences(r["text"]):
            a=[0]+[ix.get(t,2) for t in tokens(s,c)]+[1]
            yield from zip(a,a[1:])

def validate_model(c,vocab,E,W):
    config_validate(c)
    n=len(vocab); k=c["rank"]
    require(4<=n<=MAX_VOCAB and k<=n and vocab[:3]==SPECIAL and len(set(vocab))==n and all(isinstance(t,str) for t in vocab),"Invalid vocabulary or rank")
    require(E.shape==(n,k) and W.shape==(k,n),"Tensor/vocabulary shape mismatch")
    require(E.dtype==np.dtype("<f4") and W.dtype==np.dtype("<f4") and np.isfinite(E).all() and np.isfinite(W).all(),"Invalid tensor type or values")

def factor(matrix,k):
    u,s,v=np.linalg.svd(matrix,full_matrices=False)
    root=np.sqrt(s[:k])
    return (u[:,:k]*root).astype("<f4"),(root[:,None]*v[:k,:]).astype("<f4"),s

def train(c,rows,parent_vocab):
    config_validate(c);validate_data(rows)
    vocab=vocab_for(rows,c,parent_vocab);n=len(vocab)
    require(4<=n<=MAX_VOCAB and c["rank"]<=n,"Vocabulary/rank out of bounds (4–1024 tokens; rank <= vocabulary)")
    ix={t:i for i,t in enumerate(vocab)}
    counts=np.full((n,n),c["smoothing"],dtype=np.float64)
    counts[:,0]=1e-8
    transitions=0.
    for r in rows:
        if r["split"]!="train": continue
        for i,j in pairs(r,c,vocab,ix):
            counts[i,j]+=r["weight"];transitions+=r["weight"]
    require(transitions>0,"No training transitions")
    E,W,s=factor(np.log(counts/counts.sum(axis=1,keepdims=True)),c["rank"])
    validate_model(c,vocab,E,W)
    return vocab,E,W,{"method":"weighted-count-svd","weighted_transitions":transitions,"singular_values":s.tolist(),"numpy":np.__version__}

def logits(m):
    return m["E"].astype(np.float64)@m["W"].astype(np.float64)

def probabilities(z,temperature):
    z=np.array(z,dtype=np.float64,copy=True)
    z[...,0]=z[...,2]=-np.inf
    z=np.exp((z-z.max(axis=-1,keepdims=True))/temperature)
    return z/z.sum(axis=-1,keepdims=True)

def distributions(m):
    return probabilities(logits(m),m["config"]["temperature"])

def generate(m,prompt,seed=42,budget=36,capture=False):
    require(type(seed) is int and 0<=seed<2**32 and 1<=budget<=4096,"Seed or token budget out of range")
    vocab=m["vocab"];c=m["config"];z=logits(m);p=probabilities(z,c["temperature"])
    i=initial(prompt,c,vocab);out=[];trace=[];state=seed
    for step in range(budget):
        state=(1664525*state+1013904223)&0xffffffff
        j=int(np.searchsorted(np.cumsum(p[i]),state/2**32,side="right"))
        if j>=len(vocab): j=1
        entry={"input":vocab[i],"output":vocab[j],"probability":float(p[i,j])}
        if capture:
            cumulative=np.cumsum(p[i]);entry.update({"step":step,"input_id":i,"output_id":j,"rng_state":state,"random_draw":state/2**32,"chosen_logit":float(z[i,j]),"sampling_interval":[float(cumulative[j-1]) if j else 0.,float(cumulative[j])]})
        trace.append(entry)
        if j==1: break
        out.append(vocab[j]);i=j
    text="".join(out) if c["tokenizer"]=="character" else re.sub(r"\s+([.,!?])",r"\1"," ".join(out))
    return {"text":text,"tokens":out,"trace":trace,"seed":seed,"stop_reason":"end_token" if trace[-1]["output"]=="<end>" else "token_budget"}

def evaluate(m,rows,split="eval"):
    """Teacher-forced predictive loss; OOV targets reported and excluded from NLL."""
    c=m["config"];v=m["vocab"];ix={t:i for i,t in enumerate(v)};p=distributions(m)
    total=0.;known=0.;oov=0.;loss=0.;hits=0.;oov_inputs=0.
    for r in rows:
        if r["split"]!=split:continue
        w=r["weight"]
        for i,j in pairs(r,c,v,ix):
            total+=w
            if i==2:oov_inputs+=w
            if j==2:oov+=w;continue
            known+=w
            loss-=w*math.log(max(float(p[i,j]),1e-300))
            hits+=w*(int(np.argmax(p[i]))==j)
    nll=loss/known if known else None
    return {"split":split,"weighted_transitions":total,"known_targets":known,"oov_targets":oov,"oov_inputs":oov_inputs,
            "coverage":known/total if total else None,"nll":nll,"perplexity":math.exp(min(nll,700)) if nll is not None else None,"top1":hits/known if known else None}

def compare(a,b):
    av,bv=a["vocab"],b["vocab"];ai={s:i for i,s in enumerate(av)};bi={s:i for i,s in enumerate(bv)}
    both=[s for s in av if s in bi];union=list(dict.fromkeys(av+bv))
    ap,bp=distributions(a),distributions(b)
    aa=np.zeros((len(both),len(union)));bb=aa.copy()
    ui={s:i for i,s in enumerate(union)}
    aa[:,[ui[s] for s in av]]=ap[[ai[s] for s in both]]
    bb[:,[ui[s] for s in bv]]=bp[[bi[s] for s in both]]
    tv=np.abs(aa-bb).sum(axis=1)/2
    comparable=all(a["config"][k]==b["config"][k] for k in ("tokenizer","normalization"))
    weight_delta=None
    if av==bv and a["E"].shape==b["E"].shape:
        weight_delta={"embedding_l2":float(np.linalg.norm(a["E"].astype(float)-b["E"])),"projection_l2":float(np.linalg.norm(a["W"].astype(float)-b["W"])),"basis_dependent":True}
    ad={r["id"]:r for r in a["data"]};bd={r["id"]:r for r in b["data"]}
    return {"shared_states":len(both),"distribution_comparable":comparable,"mean_tv":float(tv.mean()),"max_tv":float(tv.max()),
            "top1_agreement":float((aa.argmax(axis=1)==bb.argmax(axis=1)).mean()),
            "worst_states":[{"token":both[i],"tv":float(tv[i])} for i in np.argsort(-tv)[:8]],
            "added_tokens":[t for t in bv if t not in ai],"removed_tokens":[t for t in av if t not in bi],
            "moved_ids":sum(ai[t]!=bi[t] for t in both),"parameter_counts":[a["E"].size+a["W"].size,b["E"].size+b["W"].size],
            "config_changes":{k:[a["config"][k],b["config"][k]] for k in DEFAULT if a["config"][k]!=b["config"][k]},
            "data_changes":{"added":sorted(bd.keys()-ad.keys()),
                            "removed":sorted(ad.keys()-bd.keys()),
                            "modified":sorted(k for k in ad.keys()&bd.keys() if ad[k]!=bd[k])},
            "raw_weight_delta":weight_delta}

def inspect(m,prompt,target):
    c=m["config"];v=m["vocab"];i=initial(prompt,c,v)
    require(target in v,"Target must be an exact vocabulary token")
    j=v.index(target);z=logits(m)[i];p=probabilities(z,c["temperature"])
    return {"input":v[i],"target":target,"probability":float(p[j]),"logit":float(z[j]),"components":[
        {"unit":d,"activation":float(m["E"][i,d]),"projection":float(m["W"][d,j]),"contribution":float(float(m["E"][i,d])*float(m["W"][d,j]))}
        for d in range(c["rank"])]}

def scan(m):
    c=m["config"];v=m["vocab"];z=logits(m);p=probabilities(z,c["temperature"])
    freq=np.zeros(len(v));ix={t:i for i,t in enumerate(v)}
    for r in m["data"]:
        if r["split"]=="train":
            for i,j in pairs(r,c,v,ix):freq[i]+=r["weight"]
    total=freq.sum()
    result=[]
    for d in range(c["rank"]):
        e=m["E"][:,d].astype(float);w=m["W"][d,:].astype(float)
        q=probabilities(z-np.outer(e,w),c["temperature"])
        tv=np.abs(q-p).sum(axis=1)/2
        active=np.abs(e)>1e-6
        result.append({"unit":d,"activation_peak":float(np.abs(e).max()),"active_states":int(active.sum()),"observed_active_states":int((active&(freq>0)).sum()),"projection_norm":float(np.linalg.norm(w)),"mean_ablation_tv":float(tv.mean()),"corpus_weighted_ablation_tv":float(tv@freq/total) if total else None,"max_ablation_tv":float(tv.max()),"worst_state":v[int(tv.argmax())],"classification":"low measured effect" if tv.max()<1e-4 else "measurable effect"})
    return sorted(result,key=lambda r:r["max_ablation_tv"])

def scaled(m,unit,scale):
    require(0<=unit<m["config"]["rank"] and math.isfinite(scale) and -4<=scale<=4,"Invalid component or scale (-4 to 4)")
    W=m["W"].copy();W[unit]*=scale
    return {**m,"E":m["E"].copy(),"W":W}

def consolidate(m,min_rank,tolerance):
    require(1<=min_rank<m["config"]["rank"] and math.isfinite(tolerance) and 0<=tolerance<=1,"Invalid rank search or tolerance")
    # Refactor entire score matrix (not deletion of individual neurons).
    E,W,s=factor(logits(m),m["config"]["rank"])
    results=[];chosen=None;base=distributions(m)
    for k in range(m["config"]["rank"]-1,min_rank-1,-1):
        candidate={**m,"config":{**m["config"],"rank":k},"E":E[:,:k].copy(),"W":W[:k,:].copy()}
        tv=np.abs(base-distributions(candidate)).sum(axis=1)/2
        passed=float(tv.max())<=tolerance
        results.append({"rank":k,"mean_tv":float(tv.mean()),"max_tv":float(tv.max()),"passed":passed})
        if passed: chosen=candidate
    return chosen,results
