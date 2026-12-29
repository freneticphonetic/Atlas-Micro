"""Connect each generated token to the exact immutable model and numerical step."""
from __future__ import annotations
import platform
import time
import numpy as np
from . import core as c, __version__
from .journal import now

def observed_run(j,m,prompt,seed,budget,start_seq):
    start=time.perf_counter()
    result=c.generate(m,prompt,seed,budget,capture=True)
    elapsed=time.perf_counter()-start
    v=m["vocab"];cfg=m["config"];ix={t:i for i,t in enumerate(v)}
    toks=c.tokens(prompt,cfg);chosen=c.initial(prompt,cfg,v,ix)
    last=next((i for i in range(len(toks)-1,-1,-1) if ix.get(toks[i],0)>=3),None)
    record={"time":now(),"operation_seq":start_seq,"revision":m["id"],"prompt":prompt,"seed":seed,"token_budget":budget,"config":cfg,
            "prompt_tokens":[{"index":i,"token":t,"id":ix.get(t,2),"known":t in ix,"used_as_initial_state":i==last} for i,t in enumerate(toks)],
            "initial_state":{"id":chosen,"token":v[chosen]},"result":result,"elapsed_seconds":elapsed,
            "parameter_count":m["E"].size+m["W"].size,"tensor_bytes":m["E"].nbytes+m["W"].nbytes,
            "runtime":{"workbench":__version__,"python":platform.python_version(),"numpy":np.__version__,"algorithm":"factorized-bigram/float64-matmul-lcg-v1"}}
    identity=j.w.state().get("identity");sealed=j.w.state().get("sealed")
    if identity:record["model_version"]={"ref":f'{identity["name"]}@{identity["version"]}',"identity_sha256":c.hash_bytes(c.canonical(identity)),"sealed_release_id":sealed["release_id"] if sealed else None}
    run_id=j.record_run(record)
    return run_id,record

def step(w,record,index,top=12,unit=None):
    trace=record["result"]["trace"]
    c.require(0<=index<len(trace),"Step index out of range")
    c.require(0<=top<=c.MAX_VOCAB,"Invalid top count")
    m=w.load(record["revision"]);v=m["vocab"];cfg=m["config"];e=trace[index]
    i,j=e["input_id"],e["output_id"];z=c.logits(m)[i];p=c.probabilities(z,cfg["temperature"])
    c.require(v[i]==e["input"] and v[j]==e["output"],"Trace state mismatch")
    contributions=m["E"][i].astype(float)*m["W"][:,j].astype(float)
    components=[{"unit":d,"embedding_activation":float(m["E"][i,d]),"projection_weight":float(m["W"][d,j]),"chosen_logit_contribution":float(contributions[d])} for d in range(cfg["rank"])]
    out={"run":record["id"],"revision":m["id"],"observed":e,
         "reconstructed":{"chosen_logit":float(z[j]),"probability":float(p[j]),"contribution_sum":float(contributions.sum()),
                          "matches_record":bool(abs(p[j]-e["probability"])<=1e-10 and abs(z[j]-e["chosen_logit"])<=1e-8)},
         "tensor_coordinates":{"embedding_row":i,"projection_column":j},"components":components,
         "predictions":[{"id":int(k),"token":v[k],"logit":float(z[k]),"masked":int(k) in (0,2),"probability":float(p[k])} for k in np.argsort(-p)[:top]],
         "note":"Reconstructed from verified exact weights; actual recorded sampling draw/probability is under observed."}
    if unit is not None:
        c.require(0<=unit<cfg["rank"],"Unit out of range")
        z2=z-m["E"][i,unit].astype(float)*m["W"][unit].astype(float);q=c.probabilities(z2,cfg["temperature"])
        out["counterfactual_ablation"]={"unit":unit,"chosen_probability_before":float(p[j]),"chosen_probability_after":float(q[j]),"distribution_tv":float(np.abs(p-q).sum()/2),"weights_changed":False}
    return out

def replay(w,record):
    m=w.load(record["revision"]);r=c.generate(m,record["prompt"],record["seed"],record["token_budget"],capture=True)
    old=record["result"];same=len(r["trace"])==len(old["trace"]) and all(a["input_id"]==b["input_id"] and a["output_id"]==b["output_id"] and a["rng_state"]==b["rng_state"] for a,b in zip(r["trace"],old["trace"]))
    return {"run":record["id"],"revision":m["id"],"matches_text":r["text"]==old["text"],"matches_token_trace_and_draws":same,"actual":r["text"],"recorded":old["text"],"max_recorded_probability_error":max((abs(a["probability"]-b["probability"]) for a,b in zip(r["trace"],old["trace"])),default=0.)}
