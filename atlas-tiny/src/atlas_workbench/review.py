"""Structural preflight and review of actual, immutable candidate weights."""
import shutil

def validate_probes(rows):
    c.require(isinstance(rows,list) and len(rows)<=1000,"Invalid probe suite")
    ids=set()
    for p in rows:
        c.require(isinstance(p,dict) and set(p)=={"id","prompt","expected","seed","tokens","label"},"Invalid probe record")
        c.require(isinstance(p["id"],str) and p["id"] not in ids,"Invalid or duplicate probe ID");ids.add(p["id"])
        c.require(isinstance(p["prompt"],str) and isinstance(p["label"],str) and bool(p["label"].strip()),"Invalid probe prompt/label")
        c.require(isinstance(p["expected"],list) and bool(p["expected"]) and all(isinstance(x,str) for x in p["expected"]),"Expected outputs must be text alternatives")
        c.require(type(p["seed"]) is int and 0<=p["seed"]<2**32 and type(p["tokens"]) is int and 1<=p["tokens"]<=4096,"Invalid probe seed/budget")
    return rows

def evaluate_probes(m,rows):
    validate_probes(rows)
    return [{**p,"actual":actual,"passed":actual in p["expected"]} for p in rows for actual in [c.generate(m,p["prompt"],p["seed"],p["tokens"])["text"]]]
from . import core as c

def preflight(w,m,vocab):
    s=w.state();d=s["draft"];cfg=d["config"];n=len(vocab);rank=cfg["rank"]
    errors=[];warnings=[]
    if not 4<=n<=c.MAX_VOCAB or rank>n:
        errors.append("Vocabulary/rank out of bounds (4–1024 tokens; rank <= vocabulary)")
    train=[r for r in d["data"] if r["split"]=="train"]
    evals=[r for r in d["data"] if r["split"]=="eval"]
    if not train:errors.append("No training examples")
    if not evals:warnings.append("No held-out evaluation examples")
    if any(cfg[k]!=m["config"][k] for k in ("tokenizer","normalization")):
        warnings.append("Tokenizer semantics changed; token metrics across revisions are not directly comparable")
    if len(train)<len([r for r in m["data"] if r["split"]=="train"])/2:
        warnings.append("More than half the parent training examples removed or reassigned")
    a={(r["kind"],tuple(c.tokens(r["prompt"],cfg)),tuple(c.tokens(r["text"],cfg))) for r in train}
    b={(r["kind"],tuple(c.tokens(r["prompt"],cfg)),tuple(c.tokens(r["text"],cfg))) for r in evals}
    if a&b:warnings.append(f"{len(a&b)} exact tokenized train/eval overlap group(s)")
    tensor_bytes=8*n*rank
    # Not a measured peak: multiple dense arrays and decomposition workspace can coexist.
    dense_matrix_bytes=8*n*n
    estimated_snapshot_bytes=tensor_bytes+len(c.canonical(d))+65536
    disk=shutil.disk_usage(w.path).free
    if disk<estimated_snapshot_bytes*2:errors.append("Insufficient free disk for safe candidate storage")
    return {"ready":not errors,"errors":errors,"warnings":warnings,"selected":m["id"],"draft_sha256":c.hash_bytes(c.canonical(d)),
            "train_examples":len(train),"eval_examples":len(evals),"vocab_size":n,"rank":rank,"parameter_count":2*n*rank,
            "tensor_bytes":tensor_bytes,"one_dense_float64_matrix_bytes":dense_matrix_bytes,
            "approximate_snapshot_bytes":estimated_snapshot_bytes,"free_disk_bytes":disk,
            "note":"Structural preflight only. Actual behavior is measured after training; memory estimate is not peak process memory."}

def review(w,m):
    s=w.state();rid=m["id"];parent_id=m["record"]["parent"]
    status="accepted" if rid in s["accepted"] else "rejected" if rid in s["rejected"] else "pending"
    if parent_id is None:return {"candidate":rid,"status":status,"applicable":False,"requires_acknowledgement":False,"warnings":[],"note":"Historical root"}
    parent=w.load(parent_id);diff=c.compare(parent,m);old=c.evaluate(parent,m["data"]);new=c.evaluate(m,m["data"])
    warnings=[];risks=[]
    if diff["max_tv"]>.25:risks.append("Worst shared-state total variation exceeds 0.25 (conservative review threshold, not a universal safety standard)")
    if not diff["distribution_comparable"]:risks.append("Tokenizer semantics changed; per-token metrics are not directly comparable")
    if diff["removed_tokens"] or diff["moved_ids"]:risks.append("Vocabulary IDs removed or moved")
    if new["coverage"] is None:warnings.append("No evaluable held-out targets")
    elif old["coverage"] is not None and new["coverage"]+1e-12<old["coverage"]:risks.append("Held-out known-target coverage decreased")
    if diff["distribution_comparable"] and old["coverage"]==new["coverage"] and old["nll"] is not None and new["nll"] is not None and new["nll"]>old["nll"]+.1:risks.append("Held-out known-target NLL increased by more than 0.1")
    if len([r for r in m["data"] if r["split"]=="train"])<len([r for r in parent["data"] if r["split"]=="train"])/2:risks.append("More than half the parent training examples removed or reassigned")
    if m["record"]["operation"]=="debug-scale":risks.append("Direct experimental weight adjustment")
    draft={"config":m["config"],"data":m["data"]}
    if m["record"]["operation"]!="train":draft={"config":parent["config"],"data":parent["data"]}
    applicable=parent_id==s["selected"] and draft==s["draft"]
    probes=evaluate_probes(m,s["probes"])
    return {"candidate":rid,"parent":parent_id,"status":status,"applicable":applicable,"requires_acknowledgement":bool(risks),"risk_flags":risks,"warnings":warnings,
            "regression":diff,"parent_eval":old,"candidate_eval":new,"operation":m["record"]["operation"],"experimental_only":True,"protected_probes":probes,"failed_probes":[p["id"] for p in probes if not p["passed"]]}
