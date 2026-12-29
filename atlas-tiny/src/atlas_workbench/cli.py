"""Argparse-based command line and persistent interactive shell."""
from __future__ import annotations
import argparse
import json
import shlex
import sys
import time
import uuid
import math
import sqlite3
from pathlib import Path
import numpy as np
from . import core as c
from .store import Workspace,export,atomic_json
from .journal import Journal,workspace_lock,snapshot,now
from .review import preflight,review,validate_probes
from .observe import observed_run,step,replay
from .catalog import Catalog,model_info,seal,verify_catalog,fingerprint

def parser():
    p=argparse.ArgumentParser(prog="atlas-workbench",description="Atlas Tiny development laboratory (offline, experimental)")
    p.add_argument("--workspace",help="Persistent experiment directory (default: generated/cli-workbench)")
    p.add_argument("--catalog",default=str(c.REPO/"generated/model-catalog"),help="Named Atlas-family version catalog")
    p.add_argument("--model",help="Select a named model version: MODEL@VERSION")

    sub=p.add_subparsers(dest="command",required=True)
    def cmd(name,help): return sub.add_parser(name,help=help,description=help)
    cmd("init","Initialize an independent workspace from the verified birth checkpoint")
    cmd("catalog-init","Create a named model catalog and register the sealed historical Atlas Tiny")
    cmd("model-list","List named model versions and their state")
    cmd("catalog-verify","Verify all named versions, checkpoints and cross-model lineage")
    q=cmd("model-create","Train an entirely new named model from an explicit corpus, with no parent weights")
    q.add_argument("name");q.add_argument("version");q.add_argument("--corpus",type=Path,required=True);q.add_argument("--source",required=True)
    q.add_argument("--rank",type=int,default=32);q.add_argument("--tokenizer",choices=["ascii-word","unicode-word","character"],default="ascii-word")
    q.add_argument("--normalization",choices=["lower","casefold","none"],default="lower");q.add_argument("--smoothing",type=float,default=.02);q.add_argument("--temperature",type=float,default=.65)
    q=cmd("model-fork","Create a different model identity from the selected accepted revision");q.add_argument("name");q.add_argument("version")
    q=cmd("model-version","Create a successor version from a sealed selected model");q.add_argument("version")
    cmd("model-info","Inspect selected model identity, checkpoint fingerprints and release record")
    q=cmd("model-seal","Freeze a named model version to its exact accepted revision");q.add_argument("--note",required=True)

    cmd("status","Show selected revision, staged changes and integrity metadata")
    q=cmd("snapshot-info","Inspect the actual verified checkpoint, tensor geometry and training record");q.add_argument("--revision")
    q=cmd("snapshot-corpus","Inspect the immutable dataset in a checkpoint, not the editable draft");q.add_argument("--revision");q.add_argument("--limit",type=int,default=1000)
    cmd("shell","Interactive developer shell using the same commands")
    cmd("history","List all immutable revisions, including abandoned branches")
    cmd("verify","Verify all revisions and the operation journal")
    cmd("preflight","Check draft geometry, data, vocabulary and storage before training")
    q=cmd("recover","Verify workspace and explicitly close interrupted journal operations");q.add_argument("--ack-interruption",action="store_true",required=True)
    q=cmd("review","Inspect an immutable candidate before acceptance");q.add_argument("revision")
    q=cmd("accept","Explicitly select a reviewed experimental candidate");q.add_argument("revision");q.add_argument("--ack-risk",action="store_true")
    q=cmd("reject","Reject a pending candidate without deleting experimental evidence");q.add_argument("revision")
    q=cmd("audit","Inspect the persistent operation journal");q.add_argument("--limit",type=int,default=20);q.add_argument("--command",dest="operation")
    q=cmd("runs","List recorded prompt/response runs");q.add_argument("--limit",type=int,default=20);q.add_argument("--revision")
    q=cmd("run-show","Read a recorded inference run");q.add_argument("run_id")
    q=cmd("run-step","Inspect weights, activations and predictions for an observed generation step");q.add_argument("run_id");q.add_argument("step",type=int);q.add_argument("--top",type=int,default=12);q.add_argument("--all",action="store_true");q.add_argument("--ablate",type=int)
    q=cmd("run-replay","Replay a historical inference directly from its verified checkpoint");q.add_argument("run_id")
    q=cmd("draft-history","List recoverable draft and probe-suite snapshots");q.add_argument("--limit",type=int,default=20)
    q=cmd("draft-show","Inspect an exact historical draft and probe suite");q.add_argument("recovery_id")
    q=cmd("draft-restore","Restore a historical draft with explicit matching parent");q.add_argument("recovery_id");q.add_argument("--restore-probes",action="store_true")
    q=cmd("probe-add","Create a protected deterministic regression probe");q.add_argument("prompt");q.add_argument("--expected",action="append",required=True);q.add_argument("--label",required=True);q.add_argument("--seed",type=int,default=42);q.add_argument("--tokens",type=int,default=36)
    cmd("probe-list","List protected regression probes")
    q=cmd("probe-remove","Remove a protected probe from the active suite, preserving history");q.add_argument("id")
    q=cmd("probe-run","Run protected probes against a selected or pending revision");q.add_argument("--revision")
    q=cmd("checkout","Select a historical revision; creates no new weights");q.add_argument("revision");q.add_argument("--discard-draft",action="store_true")
    cmd("reset-draft","Explicitly discard staged changes and restore selected revision's configuration/data")
    q=cmd("config","Show or stage model and tokenizer configuration")
    q.add_argument("--rank",type=int);q.add_argument("--smoothing",type=float);q.add_argument("--temperature",type=float)
    q.add_argument("--tokenizer",choices=["ascii-word","unicode-word","character"]);q.add_argument("--normalization",choices=["lower","casefold","none"])
    q.add_argument("--vocab-policy",choices=["extend","locked","rebuild"])
    def data_args(q):
        q.add_argument("--weight",type=float,default=1);q.add_argument("--split",choices=["train","eval"],default="train");q.add_argument("--source",required=True)
    q=cmd("data-add","Stage a text example, with provenance and split");q.add_argument("text");data_args(q)
    q=cmd("data-import","Stage sentences from a UTF-8 file with explicit provenance");q.add_argument("file",type=Path);data_args(q)
    q=cmd("correct","Stage one or more desired continuations, from the prompt's actual model state")
    q.add_argument("prompt");q.add_argument("--desired",action="append",required=True);data_args(q)
    q=cmd("data-list","Inspect the staged dataset");q.add_argument("--split",choices=["train","eval"]);q.add_argument("--limit",type=int,default=100)
    q=cmd("data-edit","Stage an existing example's change by ID")
    q.add_argument("id");q.add_argument("--text");q.add_argument("--prompt");q.add_argument("--weight",type=float);q.add_argument("--source");q.add_argument("--split",choices=["train","eval"])
    q=cmd("data-remove","Remove an example from the draft only");q.add_argument("id")
    cmd("data-audit","Inspect data sizes, provenance, duplicates, split overlap and vocabulary coverage")
    q=cmd("tokenize","Inspect tokenization, IDs and actual prompt state")
    q.add_argument("text");q.add_argument("--draft",action="store_true");q.add_argument("--revision")
    q=cmd("vocab","Inspect token IDs or proposed draft vocabulary")
    q.add_argument("--draft",action="store_true");q.add_argument("--revision");q.add_argument("--filter",default="");q.add_argument("--limit",type=int,default=200)
    q=cmd("train","Train staged configuration and training data into a new experimental revision")
    q.add_argument("--name",required=True);q.add_argument("--preview",action="store_true",help="Evaluate without retaining candidate")
    q=cmd("infer","Generate from a verified selected or historical snapshot")
    q.add_argument("prompt");q.add_argument("--revision");q.add_argument("--seed",type=int,default=42);q.add_argument("--tokens",type=int,default=36);q.add_argument("--trace",action="store_true");q.add_argument("--top",type=int,default=8)
    q=cmd("evaluate","Teacher-forced predictive evaluation on the staged dataset (no learning)")
    q.add_argument("--revision");q.add_argument("--split",choices=["train","eval"],default="eval")
    q=cmd("compare","Compare two verified revisions, shared distributions and identical evaluation examples")
    q.add_argument("left");q.add_argument("right");q.add_argument("--prompt",action="append",default=[]);q.add_argument("--seed",action="append",type=int)
    q=cmd("inspect","Decompose a target logit into component contributions")
    q.add_argument("prompt");q.add_argument("target");q.add_argument("--revision")
    q=cmd("weights","Read actual tensor row or component values")
    q.add_argument("tensor",choices=["embedding","projection"]);q.add_argument("row",type=int);q.add_argument("--revision")
    q=cmd("scan","Measure component activity, training coverage and ablation effects")
    q.add_argument("--revision");q.add_argument("--limit",type=int,default=1024)
    q=cmd("scale","Preview a component projection scaling (0 = ablation); explicitly retain with --commit")
    q.add_argument("unit",type=int);q.add_argument("factor",type=float);q.add_argument("--commit",action="store_true");q.add_argument("--name",default="debug-scale")
    q=cmd("consolidate","Search lower ranks and retain only if all shared-state distributions pass tolerance")
    q.add_argument("--min-rank",type=int,required=True);q.add_argument("--tolerance",type=float,default=.01);q.add_argument("--commit",action="store_true");q.add_argument("--name",default="rank-consolidation")
    q=cmd("export","Export a candidate SafeTensors package, tokenizer, data, config and hashes")
    q.add_argument("directory",type=Path);q.add_argument("--revision")
    return p

def emit(obj):
    print(json.dumps(obj,indent=2,ensure_ascii=False,allow_nan=False))

def proposed(s,m):
    d=s["draft"]
    if any(d["config"][k]!=m["config"][k] for k in ("tokenizer","normalization")):
        c.require(d["config"]["vocab_policy"]=="rebuild","Tokenizer/normalization changes require --vocab-policy rebuild")
    return c.vocab_for(d["data"],d["config"],m["vocab"])

def draft_check(w):
    c.require(not w.dirty(),"Staged changes exist; train or reset-draft first")

def run_impl(a,w,j,seq):
    op=a.command
    if op=="model-info":return model_info(w)
    if op=="model-seal":return seal(w,a.note)
    if op=="model-fork":return Catalog(a.catalog).fork(w,a.name,a.version,"fork")
    if op=="model-version":
        s=w.state();c.require(s.get("identity"),"Select a named model before creating a successor")
        return Catalog(a.catalog).fork(w,s["identity"]["name"],a.version,"version")
    if op=="recover":
        result=w.verify();report=j.verify();unfinished=[x for x in report["unfinished_operation_sequences"] if x!=seq]
        for old in unfinished:j.append({"phase":"interrupted","command":"recover","start_seq":old,"time":now(),"after":j.state_snapshot(),"note":"Developer acknowledged interruption after revision verification; no operation resumed"})
        return {"reconciled":unfinished,"verified":result,"selected":w.state()["selected"]}
    if op=="verify":
        report=j.verify();report["unfinished_operation_sequences"]=[x for x in report["unfinished_operation_sequences"] if x!=seq]
        return {**w.verify(),"journal":report}
    if op=="audit":return {"events":j.events(a.limit,a.operation)}
    if op=="runs":return {"runs":j.runs(a.limit,w.resolve(a.revision) if a.revision else None)}
    if op=="run-show":return j.get_run(a.run_id)
    if op=="run-step":return step(w,j.get_run(a.run_id),a.step,c.MAX_VOCAB if a.all else a.top,a.ablate)
    if op=="run-replay":return replay(w,j.get_run(a.run_id))
    if op=="draft-history":return {"snapshots":j.drafts(a.limit)}
    if op=="draft-show":return j.get_draft(a.recovery_id)
    if op=="draft-restore":
        recovered=j.get_draft(a.recovery_id);s=w.state()
        c.require(s["selected"]==recovered["base_revision"],"Recovery snapshot belongs to a different parent; checkout that accepted revision first")
        s["draft"]=recovered["draft"];c.config_validate(s["draft"]["config"]);c.validate_data(s["draft"]["data"])
        if a.restore_probes:s["probes"]=validate_probes(recovered["probes"])
        atomic_json(w.state_path,s);return {"restored":recovered["id"],"selected":s["selected"],"probes_restored":a.restore_probes}
    if op in ("probe-add","probe-list","probe-remove","probe-run"):
        s=w.state()
        if op=="probe-list":return {"probes":s["probes"]}
        if op=="probe-add":
            probe={"id":uuid.uuid4().hex[:16],"prompt":a.prompt,"expected":a.expected,"label":a.label,"seed":a.seed,"tokens":a.tokens}
            s["probes"].append(probe);validate_probes(s["probes"]);atomic_json(w.state_path,s);return {"added":probe}
        if op=="probe-remove":
            before=len(s["probes"]);s["probes"]=[p for p in s["probes"] if p["id"]!=a.id];c.require(len(s["probes"])<before,"Unknown probe ID")
            atomic_json(w.state_path,s);return {"removed":a.id}
        m=w.load(a.revision);results=[]
        for p in s["probes"]:
            rid,r=observed_run(j,m,p["prompt"],p["seed"],p["tokens"],seq)
            results.append({**p,"run_id":rid,"actual":r["result"]["text"],"passed":r["result"]["text"] in p["expected"]})
        return {"revision":m["id"],"passed":all(p["passed"] for p in results),"probes":results}
    if op=="review":return review(w,w.load(a.revision))
    if op=="accept":return w.accept(a.revision,a.ack_risk)
    if op=="reject":return w.reject(a.revision)
    if op=="history":return w.history()
    if op=="checkout":return {"selected":w.checkout(a.revision,a.discard_draft)}
    if op=="reset-draft":return {"selected":w.checkout("current",True),"draft_reset":True}
    s=w.state();d=s["draft"];m=w.load(getattr(a,"revision",None))
    if op=="preflight":
        try:return preflight(w,m,proposed(s,m))
        except ValueError as e:return {"ready":False,"errors":[str(e)],"selected":m["id"]}
    if op=="snapshot-info":
        return {"revision":m["id"],"name":m["record"]["name"],"model_identity":s.get("identity"),"status":"accepted" if m["id"] in s["accepted"] else "rejected" if m["id"] in s["rejected"] else "pending","config":m["config"],"fingerprint":fingerprint(m),"vocab_size":len(m["vocab"]),"parameters":m["E"].size+m["W"].size,"tensor_bytes":m["E"].nbytes+m["W"].nbytes,"tensors":[{"name":"token_embedding.weight","shape":list(m["E"].shape),"bytes":m["E"].nbytes},{"name":"lm_head.weight","shape":list(m["W"].shape),"bytes":m["W"].nbytes}],"dataset_examples":len(m["data"]),"record":m["record"]}
    if op=="snapshot-corpus":
        c.require(0<=a.limit<=100000,"Invalid limit")
        return {"revision":m["id"],"total":len(m["data"]),"examples":m["data"][:a.limit]}
    if op=="status":
        return {"model_identity":s.get("identity"),"sealed_release":s.get("sealed"),"workspace":str(w.path),"selected":m["id"],"name":m["record"]["name"],"parent":m["record"]["parent"],"parameters":m["E"].size+m["W"].size,"vocab_size":len(m["vocab"]),"config":m["config"],"draft_dirty":w.dirty(),"protected_probes":len(s["probes"]),"pending_candidates":sum(r["review_status"]=="pending" for r in w.history()),"recorded_runs":j.verify()["recorded_runs"],"draft_config":d["config"],"draft_examples":{x:sum(r["split"]==x for r in d["data"]) for x in ("train","eval")}}
    if op=="config":
        updates={k:getattr(a,k) for k in ("rank","smoothing","temperature","tokenizer","normalization","vocab_policy") if getattr(a,k) is not None}
        if updates:
            d["config"].update(updates);w.stage(d)
        return {"selected":m["config"],"draft":d["config"],"staged_only":True}
    if op in ("data-add","data-import","correct"):
        source=a.source
        if op=="data-import":
            raw=a.file.read_bytes();c.require(len(raw)<=10_000_000,"Import is limited to 10 MB")
            texts=c.sentences(raw.decode("utf-8"));source+=" | file-sha256:"+c.hash_bytes(raw)
        elif op=="correct":texts=a.desired
        else:texts=[a.text]
        c.require(bool(texts),"No examples found")
        records=[{"id":uuid.uuid4().hex[:16],"kind":"correction" if op=="correct" else "text","text":text,"prompt":a.prompt if op=="correct" else "","weight":a.weight,"split":a.split,"source":source} for text in texts]
        d["data"].extend(records);w.stage(d)
        return {"staged":records,"draft_total":len(d["data"]),"weights_unchanged":True}
    if op=="data-list":
        rows=[r for r in d["data"] if not a.split or r["split"]==a.split]
        c.require(a.limit>=0,"Invalid limit");return {"total":len(rows),"examples":rows[:a.limit]}
    if op in ("data-edit","data-remove"):
        idx=next((i for i,r in enumerate(d["data"]) if r["id"]==a.id),None);c.require(idx is not None,"Unknown example ID")
        if op=="data-remove":r=d["data"].pop(idx)
        else:
            r=d["data"][idx]
            for k in ("text","prompt","source","weight","split"):
                if getattr(a,k) is not None:r[k]=getattr(a,k)
        w.stage(d);return {"operation":op,"example":r,"weights_unchanged":True}
    if op=="data-audit":
        rows=d["data"];cfg=d["config"];groups={}
        for r in rows:
            key=(r["kind"],tuple(c.tokens(r["prompt"],cfg)),tuple(c.tokens(r["text"],cfg)))
            groups.setdefault(key,[]).append(r)
        duplicates=[{"ids":[r["id"] for r in g],"cross_split":len({r["split"] for r in g})>1} for g in groups.values() if len(g)>1]
        words=c.observed(rows,cfg)
        eval_words={t for r in rows if r["split"]=="eval" for x in (r["text"],r["prompt"]) for t in c.tokens(x,cfg)}
        proposed_vocab=None;problem=None
        try:proposed_vocab=proposed(s,m)
        except ValueError as e:problem=str(e)
        return {"train_examples":sum(r["split"]=="train" for r in rows),"eval_examples":sum(r["split"]=="eval" for r in rows),"sources":sorted({r["source"] for r in rows}),"train_unique_tokens":len(words),"proposed_vocab_size":len(proposed_vocab) if proposed_vocab is not None else None,"vocab_issue":problem,"eval_only_tokens":sorted(eval_words-words),"eval_oov_against_proposed_vocab":sorted(eval_words-set(proposed_vocab)) if proposed_vocab is not None else None,"duplicate_groups":duplicates,"cross_split_overlap_groups":sum(g["cross_split"] for g in duplicates)}
    if op in ("tokenize","vocab"):
        if a.draft:
            c.require(a.revision is None,"--draft cannot be combined with --revision")
            cfg=d["config"];v=proposed(s,m)
        else:cfg=m["config"];v=m["vocab"]
        ix={t:i for i,t in enumerate(v)}
        if op=="tokenize":
            toks=c.tokens(a.text,cfg)
            return {"tokenizer":cfg["tokenizer"],"normalization":cfg["normalization"],"tokens":[{"text":t,"id":ix.get(t,2),"known":t in ix} for t in toks],"prompt_state":v[c.initial(a.text,cfg,v,ix)],"draft":a.draft}
        c.require(a.limit>=0,"Invalid limit")
        rows=[{"id":i,"token":t} for i,t in enumerate(v) if a.filter in t]
        return {"size":len(v),"matches":len(rows),"tokens":rows[:a.limit],"draft":a.draft}
    if op=="train":
        pf=preflight(w,m,proposed(s,m));c.require(pf["ready"],"; ".join(pf["errors"]));start=time.perf_counter()
        v,E,W,details=c.train(d["config"],d["data"],m["vocab"])
        candidate={"config":d["config"],"vocab":v,"data":d["data"],"E":E,"W":W}
        details.update({"preflight":pf,"elapsed_seconds":time.perf_counter()-start,"regression":c.compare(m,candidate),"train_metrics":c.evaluate(candidate,d["data"],"train"),"eval_metrics":c.evaluate(candidate,d["data"]),"parent_eval_metrics":c.evaluate(m,d["data"])})
        rid=None if a.preview else w.publish_candidate(candidate,a.name,"train",details)
        return {"candidate":rid,"review_required":rid is not None,"selected":s["selected"],"preview":a.preview,"regression":details["regression"],"train_metrics":details["train_metrics"],"eval_metrics":details["eval_metrics"],"parent_eval_metrics":details["parent_eval_metrics"],"token_metric_comparable":details["regression"]["distribution_comparable"],"weighted_transitions":details["weighted_transitions"],"elapsed_seconds":details["elapsed_seconds"]}
    if op=="infer":
        c.require(0<=a.top<=1024,"Invalid top count")
        run_id,record=observed_run(j,m,a.prompt,a.seed,a.tokens,seq);result=dict(record["result"]);p=c.distributions(m)[c.initial(a.prompt,m["config"],m["vocab"])]
        if not a.trace:result.pop("trace")
        result.update({"run_id":run_id,"revision":m["id"],"next_token_top":[{"token":m["vocab"][i],"probability":float(p[i])} for i in np.argsort(-p)[:a.top]],"elapsed_seconds":record["elapsed_seconds"]})
        return result
    if op=="evaluate":return {"revision":m["id"],"dataset":"staged; no weight update",**c.evaluate(m,d["data"],a.split)}
    if op=="compare":
        x=w.load(a.left);y=w.load(a.right);result=c.compare(x,y)
        probes=[]
        for prompt in a.prompt:
            for seed in (a.seed or [42]):
                lid,l=observed_run(j,x,prompt,seed,36,seq);rid,r=observed_run(j,y,prompt,seed,36,seq)
                probes.append({"prompt":prompt,"seed":seed,"left":l["result"]["text"],"right":r["result"]["text"],"left_run_id":lid,"right_run_id":rid})
        result.update({"left":x["id"],"right":y["id"],"token_metric_comparable":result["distribution_comparable"],"left_eval":c.evaluate(x,d["data"]),"right_eval":c.evaluate(y,d["data"]),"probes":probes})
        return result
    if op=="inspect":return c.inspect(m,a.prompt,a.target)
    if op=="weights":
        arr=m["E"] if a.tensor=="embedding" else m["W"]
        c.require(0<=a.row<arr.shape[0],"Row out of range")
        return {"tensor":a.tensor,"shape":list(arr.shape),"row":a.row,"values":arr[a.row].tolist()}
    if op=="scan":
        c.require(a.limit>=0,"Invalid limit");return {"revision":m["id"],"rank":m["config"]["rank"],"units":c.scan(m)[:a.limit],"note":"Factors are basis-dependent; low measured effect is not proof of semantic dormancy."}
    if op=="scale":
        if a.commit:draft_check(w)
        candidate=c.scaled(m,a.unit,a.factor);details={"unit":a.unit,"scale":a.factor,"regression":c.compare(m,candidate),"eval_metrics":c.evaluate(candidate,d["data"])}
        rid=w.publish_candidate(candidate,a.name,"debug-scale",details) if a.commit else None
        return {"candidate":rid,"review_required":rid is not None,"selected":s["selected"],"preview":not a.commit,**details}
    if op=="consolidate":
        if a.commit:draft_check(w)
        candidate,results=c.consolidate(m,a.min_rank,a.tolerance)
        details={"tolerance":a.tolerance,"tested":results,"accepted_rank":candidate["config"]["rank"] if candidate else None}
        if candidate:details["eval_metrics"]=c.evaluate(candidate,d["data"])
        rid=w.publish_candidate(candidate,a.name,"consolidate",details) if a.commit and candidate else None
        return {"candidate":rid,"review_required":rid is not None,"selected":s["selected"],"preview":not a.commit,**details}
    if op=="export":
        c.require(m["id"] in s["accepted"],"Candidate not accepted; review and accept before export")
        if s.get("sealed"):c.require(m["id"]==s["sealed"]["revision"],"Export only the sealed version checkpoint; fork for development")
        metadata={"identity":s["identity"],"revision":m["id"],"sealed_release":s.get("sealed")} if s.get("identity") else None
        return export(m,a.directory,metadata)
    raise ValueError("Unknown command")

def serializable(v):
    if isinstance(v,Path):return str(v)
    if isinstance(v,float) and not math.isfinite(v):return str(v)
    if isinstance(v,dict):return {k:serializable(x) for k,x in v.items()}
    if isinstance(v,list):return [serializable(x) for x in v]
    return v

def run(a):
    op=a.command;cat=Catalog(a.catalog)
    c.require(not (a.workspace and a.model),"Use either --workspace or --model")
    if op=="catalog-init":return cat.init()
    if op=="model-list":return {"catalog":str(cat.path),"versions":cat.list()}
    if op=="catalog-verify":return verify_catalog(cat)
    if op=="model-create":
        c.require(not a.model and not a.workspace,"model-create is independent; select only the catalog")
        cfg={**c.DEFAULT,"rank":a.rank,"tokenizer":a.tokenizer,"normalization":a.normalization,"smoothing":a.smoothing,"temperature":a.temperature,"vocab_policy":"rebuild"}
        return cat.fresh(a.name,a.version,a.corpus,a.source,cfg)
    w=cat.workspace(a.model) if a.model else Workspace(a.workspace or c.REPO/"generated/cli-workbench")
    if op=="shell":return shell(w,a.catalog)
    if op=="init":
        rid=w.init()
        with workspace_lock(w.path):
            j=Journal(w)
            try:
                seq=j.append({"phase":"start","command":op,"time":now(),"arguments":serializable(vars(a)),"before":None})
                result={"workspace":str(w.path),"selected":rid}
                j.append({"phase":"success","command":op,"start_seq":seq,"time":now(),"after":j.state_snapshot(),"result":result})
                return result
            finally:j.close()
    w.state()
    with workspace_lock(w.path):
        j=Journal(w)
        try:
            seq=j.append({"phase":"start","command":op,"time":now(),"arguments":serializable(vars(a)),"before":j.state_snapshot()})
            start=time.perf_counter()
            try:
                pending=[x for x in j.verify()["unfinished_operation_sequences"] if x!=seq]
                mutates=op in ("train","scale","consolidate","accept","reject","checkout","reset-draft","config","correct","data-add","data-import","data-edit","data-remove","draft-restore","probe-add","probe-remove","export","model-seal","model-fork","model-version")
                edits=op in ("train","scale","consolidate","accept","reject","checkout","reset-draft","correct","data-add","data-import","data-edit","data-remove","draft-restore","probe-add","probe-remove","model-seal")
                if op=="config":edits=any(getattr(a,k) is not None for k in ("rank","smoothing","temperature","tokenizer","normalization","vocab_policy"))
                if edits:w.require_development()
                c.require(not (pending and mutates),"Unfinished journal operation; inspect verify/audit and use recover --ack-interruption before further mutations")
                result=run_impl(a,w,j,seq)
                # Avoid recursively recording audit queries; preserve their digest and arguments.
                stored={"result_sha256":c.hash_bytes(c.canonical(result))} if op in ("audit","draft-show","run-show","run-step","draft-history","runs") else result
                j.append({"phase":"success","command":op,"start_seq":seq,"time":now(),"after":j.state_snapshot(),"elapsed_seconds":time.perf_counter()-start,"result":stored})
                return result
            except BaseException as e:
                phase="interrupted" if isinstance(e,KeyboardInterrupt) else "error"
                try:j.append({"phase":phase,"command":op,"start_seq":seq,"time":now(),"after":j.state_snapshot(),"error":str(e),"elapsed_seconds":time.perf_counter()-start})
                except Exception as log_error: print(f"Journal write also failed: {log_error}",file=sys.stderr)
                raise
        finally:j.close()

def shell(w,catalog_path):
    w.state()
    print("Atlas interactive laboratory. Type help for commands, use MODEL@VERSION to switch named model, exit to leave. Quote text with spaces.")
    while True:
        try: line=input("atlas> ").strip()
        except (EOFError,KeyboardInterrupt):print();break
        if not line:continue
        if line in ("exit","quit"):break
        if line=="help":parser().print_help();continue
        try:
            if line.startswith("use "):
                words=shlex.split(line);c.require(len(words)==2,"Use: use MODEL@VERSION")
                w=Catalog(catalog_path).workspace(words[1]);emit(model_info(w));continue
            words=shlex.split(line)
            if words and words[0] in ("model-create","model-list","catalog-init","catalog-verify"):args=parser().parse_args(["--catalog",catalog_path]+words)
            else:args=parser().parse_args(["--catalog",catalog_path,"--workspace",str(w.path)]+words)
            c.require(args.command not in ("shell","init"),"Already inside a workspace shell")
            result=run(args)
            if result is not None:emit(result)
        except SystemExit:pass
        except (ValueError,OSError,KeyError,TypeError,np.linalg.LinAlgError,sqlite3.Error) as e:print(f"Error: {e}",file=sys.stderr)
    return None

def main(argv=None):
    try:
        args=parser().parse_args(argv);result=run(args)
        if result is not None:emit(result)
        return 0
    except (ValueError,OSError,KeyError,TypeError,np.linalg.LinAlgError,sqlite3.Error) as e:
        print(f"Error: {e}",file=sys.stderr);return 1
    except KeyboardInterrupt:print("\nStopped; no implicit training commit.",file=sys.stderr);return 130
