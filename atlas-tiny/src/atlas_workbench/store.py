"""Persistent content-addressed experimental revisions; no pickle or mutable weights."""
from __future__ import annotations
import datetime
import json
import os
import re
import shutil
import struct
import tempfile
from pathlib import Path
import numpy as np
from . import core as c

BIRTH_HASH="d6be3a7be1f2b07d6995a90bff05c6dab1a1107174d21b9b3d1dfa136580f3f2"
FILES={"config.json","tokenizer.json","dataset.json","embedding.bin","projection.bin","record.json"}
def read_json(p): return json.loads(p.read_text(encoding="utf-8"))
def atomic_json(p,value):
    fd,name=tempfile.mkstemp(prefix=".tmp-",dir=p.parent)
    try:
        with os.fdopen(fd,"wb") as f: f.write(c.canonical(value));f.flush();os.fsync(f.fileno())
        os.replace(name,p)
    finally:
        if os.path.exists(name): os.unlink(name)

def protected(path):
    p=path.resolve()
    # Within the project, writes are allowed only under generated/.
    c.require(not (p==c.REPO or c.REPO in p.parents) or c.REPO/"generated" in p.parents or p==c.REPO/"generated","Repository writes must be under generated/ (original sources/checkpoint protected)")
    return p

def birth():
    for line in (c.REPO/"provenance/ORIGINAL-SHA256SUMS").read_text().splitlines():
        digest,name=line.split("  ",1)
        c.require(c.hash_bytes((c.REPO/name).read_bytes())==digest,f"Historical file hash mismatch: {name}")
    manifest=read_json(c.BIRTH/"atlas-tiny.json")
    checkpoint=(c.BIRTH/"atlas-tiny.safetensors").read_bytes()
    c.require(c.hash_bytes(checkpoint)==BIRTH_HASH,"Birth checkpoint hash mismatch")
    vocab=manifest["vocab"]; arrays=[]
    for t in manifest["tensors"]:
        raw=checkpoint[t["offset"]:t["offset"]+t["length"]]
        arrays.append(np.frombuffer(raw,dtype="<f4").reshape(t["shape"]).copy())
    text=(c.BIRTH/"atlas-tiny-corpus.txt").read_text(encoding="utf-8")
    rows=[{"id":f"birth-{i:03}","kind":"text","text":s,"prompt":"","source":"fixture-v1 original corpus","weight":1,"split":"train"} for i,s in enumerate(c.sentences(text),1)]
    c.validate_model(c.DEFAULT,vocab,*arrays)
    return {"config":dict(c.DEFAULT),"vocab":vocab,"data":rows,"E":arrays[0],"W":arrays[1]}

def spec(m):
    cfg=m["config"]
    return {"algorithm":cfg["tokenizer"],"normalization":cfg["normalization"],"special_tokens":{"start":0,"end":1,"unknown":2},"vocab":m["vocab"],"prompt_state":"last recognized non-special token, else start"}

class Workspace:
    def __init__(self,path):
        self.path=protected(Path(path))
        self.revs=self.path/"revisions"
        self.state_path=self.path/"state.json"
    def init(self):
        c.require(not self.path.exists() or (self.path.is_dir() and not any(self.path.iterdir())),"Workspace already exists/nonempty")
        self.revs.mkdir(parents=True)
        rid=self.save(birth(),"birth","import-original",None,{"checkpoint_sha256":BIRTH_HASH})
        m=self.load(rid)
        atomic_json(self.state_path,{"selected":rid,"draft":{"config":m["config"],"data":m["data"]},"accepted":[rid],"rejected":[]})
        return rid
    def state(self):
        c.require(self.state_path.is_file(),"No workspace; run init")
        s=read_json(self.state_path)
        c.config_validate(s["draft"]["config"]);c.validate_data(s["draft"]["data"])
        if "accepted" not in s: # v0.1.4 migration: historical snapshots were already selectable
            s["accepted"]=sorted(p.name for p in self.revs.iterdir() if p.is_dir() and re.fullmatch("[0-9a-f]{64}",p.name))
        s.setdefault("rejected",[])
        s.setdefault("probes",[])
        from .review import validate_probes
        validate_probes(s["probes"])
        c.require(isinstance(s["accepted"],list) and isinstance(s["rejected"],list) and all(isinstance(r,str) and re.fullmatch("[0-9a-f]{64}",r) for r in s["accepted"]+s["rejected"]),"Invalid review state")
        c.require(len(set(s["accepted"]))==len(s["accepted"]) and len(set(s["rejected"]))==len(s["rejected"]) and not set(s["accepted"])&set(s["rejected"]) and s["selected"] in s["accepted"],"Invalid selected/accepted/rejected state")
        identity=s.get("identity");marker=self.path/"model.json"
        c.require(bool(identity)==marker.is_file(),"Missing or unexpected model identity marker")
        if identity:
            c.require(identity==read_json(marker) and identity.get("schema")==1,"Model identity mismatch")
            from .catalog import slug
            slug(identity["name"]);slug(identity["version"])
            c.require(identity["initial_revision"] in s["accepted"],"Initial revision not accepted")
        release=s.get("sealed")
        if release:
            c.require(identity is not None,"Sealed version missing identity")
            body={k:v for k,v in release.items() if k!="release_id"}
            c.require(c.hash_bytes(c.canonical(body))==release["release_id"] and release["identity_sha256"]==c.hash_bytes(c.canonical(identity)),"Release manifest digest mismatch")
            c.require(release["ref"]==f'{identity["name"]}@{identity["version"]}' and release["revision"]==s["selected"],"Sealed version selection mismatch")
            c.require(release["draft_sha256"]==c.hash_bytes(c.canonical(s["draft"])) and release["probes_sha256"]==c.hash_bytes(c.canonical(s["probes"])),"Sealed version draft or probe suite changed")
        return s
    def require_development(self):
        if self.state_path.exists():
            c.require(not self.state().get("sealed"),"Model version is sealed; create a successor version or fork instead")
    def resolve(self,ref=None):
        if ref is None or ref=="current":
            rid=self.state()["selected"]
            c.require(isinstance(rid,str) and re.fullmatch("[0-9a-f]{64}",rid),"Invalid selected revision ID")
            return rid
        c.require(isinstance(ref,str) and re.fullmatch("[0-9a-f]{1,64}",ref),"Invalid revision ID/prefix")
        candidates=[p.name for p in self.revs.iterdir() if p.is_dir() and re.fullmatch("[0-9a-f]{64}",p.name) and p.name.startswith(ref)]
        c.require(len(candidates)==1,"Revision not found or ambiguous; use history")
        return candidates[0]
    def load(self,ref=None):
        rid=self.resolve(ref);p=self.revs/rid
        c.require(p.is_dir() and not p.is_symlink(),"Missing or invalid revision directory")
        manifest=read_json(p/"manifest.json")
        c.require(set(manifest)=={"schema","files"} and manifest["schema"]==1 and set(manifest["files"])==FILES,"Invalid snapshot manifest")
        c.require(c.hash_bytes(c.canonical(manifest))==rid,"Revision manifest digest mismatch")
        raw={}
        for name,digest in manifest["files"].items():
            c.require(not (p/name).is_symlink(),"Symlink in snapshot")
            raw[name]=(p/name).read_bytes()
            c.require(c.hash_bytes(raw[name])==digest,f"Snapshot hash mismatch: {name}")
        cfg=json.loads(raw["config.json"]);data=json.loads(raw["dataset.json"]);tok=json.loads(raw["tokenizer.json"])
        v=tok["vocab"];n=len(v);k=cfg["rank"]
        c.config_validate(cfg);c.validate_data(data)
        c.require(4<=n<=c.MAX_VOCAB and k<=n and len(raw["embedding.bin"])==len(raw["projection.bin"])==4*n*k,"Invalid tensor byte length")
        m={"id":rid,"config":cfg,"data":data,"vocab":v,
           "E":np.frombuffer(raw["embedding.bin"],dtype="<f4").reshape(n,k).copy(),
           "W":np.frombuffer(raw["projection.bin"],dtype="<f4").reshape(k,n).copy(),"record":json.loads(raw["record.json"])}
        c.validate_model(cfg,v,m["E"],m["W"])
        c.require(tok==spec(m),"Tokenizer/config mismatch")
        return m
    def save(self,m,name,operation,parent,details):
        self.require_development()
        c.require(isinstance(name,str) and 0<len(name)<=128,"Invalid revision name")
        c.validate_model(m["config"],m["vocab"],m["E"],m["W"]);c.validate_data(m["data"])
        if parent is not None: self.load(parent)
        record={"name":name,"operation":operation,"parent":parent,"timestamp":datetime.datetime.now(datetime.timezone.utc).isoformat(),"details":details,"experimental":True}
        files={"config.json":c.canonical(m["config"]),"tokenizer.json":c.canonical(spec(m)),
               "dataset.json":c.canonical(m["data"]),"record.json":c.canonical(record),
               "embedding.bin":m["E"].astype("<f4").tobytes(),"projection.bin":m["W"].astype("<f4").tobytes()}
        manifest={"schema":1,"files":{n:c.hash_bytes(b) for n,b in files.items()}}
        rid=c.hash_bytes(c.canonical(manifest));target=self.revs/rid
        if target.exists(): self.load(rid);return rid
        tmp=Path(tempfile.mkdtemp(prefix=".revision-",dir=self.revs))
        try:
            for n,b in files.items(): (tmp/n).write_bytes(b)
            (tmp/"manifest.json").write_bytes(c.canonical(manifest))
            tmp.rename(target)
        finally:
            if tmp.exists(): shutil.rmtree(tmp)
        self.load(rid)
        return rid
    def stage(self,draft):
        self.require_development()
        c.config_validate(draft["config"]);c.validate_data(draft["data"])
        s=self.state();s["draft"]=draft;atomic_json(self.state_path,s)
    def dirty(self):
        s=self.state();m=self.load(s["selected"])
        return s["draft"]!={"config":m["config"],"data":m["data"]}
    def checkout(self,ref,discard=False):
        self.require_development()
        c.require(discard or not self.dirty(),"Draft has changes; train/reset or use --discard-draft")
        m=self.load(ref);s=self.state()
        c.require(m["id"] in s["accepted"],"Candidate is not accepted; use review and accept")
        s.update({"selected":m["id"],"draft":{"config":m["config"],"data":m["data"]}});atomic_json(self.state_path,s)
        return m["id"]
    def publish_candidate(self,m,name,operation,details):
        """Retain for review only; never change selected or draft."""
        parent=self.state()["selected"];return self.save(m,name,operation,parent,{**details,"review_required":True})
    def accept(self,ref,acknowledged=False):
        self.require_development()
        from .review import review
        s=self.state();m=self.load(ref);report=review(self,m)
        c.require(report["status"]=="pending","Candidate is not pending")
        c.require(report["applicable"],"Candidate no longer matches selected parent or staged inputs; review its exact inputs or retrain")
        c.require(not report["failed_probes"],"Protected regression probe failed; fix candidate or explicitly revise the probe suite")
        c.require(not report["requires_acknowledgement"] or acknowledged,"Candidate has significant change warnings; review and use --ack-risk to accept experimentally")
        s["accepted"].append(m["id"]);s.update({"selected":m["id"],"draft":{"config":m["config"],"data":m["data"]}});atomic_json(self.state_path,s)
        return {"selected":m["id"],"acknowledged":acknowledged,"review":report}
    def reject(self,ref):
        self.require_development()
        s=self.state();m=self.load(ref)
        c.require(m["id"] not in s["accepted"] and m["id"] not in s["rejected"],"Candidate is not pending")
        s["rejected"].append(m["id"]);atomic_json(self.state_path,s)
        return {"rejected":m["id"],"selected":s["selected"],"weights_preserved":True}
    def history(self):
        out=[];s=self.state()
        for p in self.revs.iterdir():
            if p.is_dir() and re.fullmatch("[0-9a-f]{64}",p.name):
                m=self.load(p.name);out.append({"id":m["id"],"review_status":"accepted" if m["id"] in s["accepted"] else "rejected" if m["id"] in s["rejected"] else "pending","rank":m["config"]["rank"],"vocab_size":len(m["vocab"]),**m["record"]})
        return sorted(out,key=lambda x:x["timestamp"])
    def verify(self):
        h=self.history();ids={r["id"] for r in h}
        c.require(all(r["parent"] is None or r["parent"] in ids for r in h),"Broken revision lineage")
        c.require(sum(r["parent"] is None for r in h)==1,"Invalid workspace root")
        roots=[r for r in h if r["parent"] is None];m=self.load(roots[0]["id"]);b=birth()
        from .catalog import fingerprint
        s=self.state();match=m["vocab"]==b["vocab"] and m["config"]==b["config"] and m["data"]==b["data"] and np.array_equal(m["E"],b["E"]) and np.array_equal(m["W"],b["W"])
        if m["record"]["operation"]=="fresh-model-root":
            c.require(s.get("identity") is not None and m["record"]["details"]["fingerprint"]==fingerprint(m),"Fresh model root fingerprint mismatch")
        else:
            c.require(match,"Root no longer matches historical checkpoint")
        selected=self.load();c.require(set(s["accepted"]+s["rejected"])<=ids,"Review state references missing revision")
        # Each ancestry must terminate at the one verified root.
        parents={r["id"]:r["parent"] for r in h}
        for rid in parents:
            seen=set();cur=rid
            while cur is not None:
                c.require(cur not in seen,"Revision lineage cycle");seen.add(cur);cur=parents[cur]
        if s.get("identity"):
            origin=self.load(s["identity"]["initial_revision"]);src=s["identity"]["source"]
            if src["kind"] in ("fork","successor"):
                c.require(origin["id"]==src["source_revision"] and fingerprint(origin)==src["fingerprint"],"Model source fingerprint mismatch")
            elif src["kind"]=="fresh-corpus":
                c.require(origin["record"]["operation"]=="fresh-model-root" and origin["record"]["details"]["corpus_sha256"]==src["corpus_sha256"],"Fresh model origin mismatch")
            else:
                c.require(src["kind"]=="historical-birth" and src["checkpoint_sha256"]==BIRTH_HASH and match and origin["id"]==m["id"],"Historical origin mismatch")
        if s.get("sealed"):c.require(s["sealed"]["fingerprint"]==fingerprint(selected),"Sealed weights fingerprint mismatch")
        return {"verified_revisions":len(h),"birth_checkpoint_sha256":BIRTH_HASH,"root_matches_birth":bool(match),"sealed":bool(s.get("sealed")),"integrity_only":True}

def export(m,dest,metadata=None):
    dest=protected(Path(dest))
    c.require(not dest.exists(),"Export directory already exists")
    dest.parent.mkdir(parents=True,exist_ok=True)
    tmp=Path(tempfile.mkdtemp(prefix=".export-",dir=dest.parent))
    try:
        weights={"token_embedding.weight":m["E"],"lm_head.weight":m["W"]}
        header={};offset=0
        for name,a in weights.items():
            header[name]={"dtype":"F32","shape":list(a.shape),"data_offsets":[offset,offset+a.nbytes]};offset+=a.nbytes
        h=json.dumps(header,separators=(",",":")).encode();h+=b" "*((-len(h))%8)
        cp=struct.pack("<Q",len(h))+h+b"".join(a.tobytes() for a in weights.values())
        (tmp/"atlas-tiny.safetensors").write_bytes(cp)
        descriptors=[]
        for i,(name,a) in enumerate(weights.items()):
            file=f"atlas-tiny-{i}.bin";raw=a.tobytes();(tmp/file).write_bytes(raw)
            lo,hi=header[name]["data_offsets"]
            descriptors.append({"name":name,"dtype":"F32","shape":list(a.shape),"file":"atlas-tiny.safetensors","url":"./models/atlas-tiny.safetensors","offset":8+len(h)+lo,"length":hi-lo,"sourceSize":len(cp),"shardUrl":"./models/"+file,"sha256":c.hash_bytes(raw)})
        compatible=all(m["config"][k]==c.DEFAULT[k] for k in ("tokenizer","normalization","temperature"))
        manifest={"model":"Atlas Tiny / experimental","revision":m["id"],"format":"safetensors","vocab":m["vocab"],"tensors":descriptors,"legacy_js_compatible":compatible,"experimental":True}
        manifest_name="atlas-tiny.json" if compatible else "experimental-manifest.json"
        for name,value in {manifest_name:manifest,"tokenizer.json":spec(m),"config.json":m["config"],"dataset.json":m["data"],"record.json":m["record"]}.items():(tmp/name).write_bytes(c.canonical(value))
        if metadata:
            (tmp/"model-version.json").write_bytes(c.canonical(metadata))
        hashes={p.name:c.hash_bytes(p.read_bytes()) for p in tmp.iterdir()}
        (tmp/"sha256.json").write_bytes(c.canonical(hashes))
        tmp.rename(dest)
    finally:
        if tmp.exists():shutil.rmtree(tmp)
    return {"directory":str(dest),"legacy_js_compatible":compatible,"manifest":manifest_name,"checkpoint_sha256":c.hash_bytes(cp),"experimental":True}
