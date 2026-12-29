"""Named, versioned Atlas-family identities, independently isolated workspaces."""
from __future__ import annotations
import json
import re
import shutil
import tempfile
from pathlib import Path
import numpy as np
from . import core as c, __version__
from .store import Workspace,atomic_json,birth,protected,read_json,BIRTH_HASH
from .journal import Journal,workspace_lock,now
from .review import evaluate_probes

SLUG=re.compile(r"[a-z0-9][a-z0-9._-]{0,63}")
def slug(value):
    c.require(isinstance(value,str) and bool(SLUG.fullmatch(value)) and value not in (".",".."),"Use a lowercase name/version of 1–64 letters, digits, '.', '_' or '-'")
    return value

def split_ref(ref):
    c.require(isinstance(ref,str) and ref.count("@")==1,"Use MODEL@VERSION")
    return tuple(slug(x) for x in ref.split("@"))

def fingerprint(m):
    return {"config_sha256":c.hash_bytes(c.canonical(m["config"])),"vocab_sha256":c.hash_bytes(c.canonical(m["vocab"])),
            "data_sha256":c.hash_bytes(c.canonical(m["data"])),"embedding_sha256":c.hash_bytes(m["E"].astype("<f4").tobytes()),
            "projection_sha256":c.hash_bytes(m["W"].astype("<f4").tobytes())}

def identity_ref(identity):
    return f'{identity["name"]}@{identity["version"]}'

class Catalog:
    def __init__(self,path):self.path=protected(Path(path))
    def root_check(self):
        c.require((self.path/"catalog.json").is_file(),"No catalog; run catalog-init")
        index=read_json(self.path/"catalog.json")
        c.require(index.get("schema")==1 and index.get("kind")=="atlas-family-catalog" and isinstance(index.get("entries"),dict),"Invalid catalog index")
        for ref,id in index["entries"].items():
            split_ref(ref);c.require(isinstance(id,str) and bool(re.fullmatch("[0-9a-f]{64}",id)),"Invalid index identity digest")
        return index
    def disk_refs(self):
        return {f"{family.name}@{version.name}" for family in (self.path/"models").iterdir() if family.is_dir() and SLUG.fullmatch(family.name)
                for version in family.iterdir() if version.is_dir() and SLUG.fullmatch(version.name)}
    def check_index(self):
        idx=self.root_check()
        c.require(self.disk_refs()==set(idx["entries"]),"Catalog index/directory mismatch; preserve files and restore a verified backup")
        return idx
    def target(self,name,version):
        name=slug(name);version=slug(version)
        p=self.path/"models"/name/version
        c.require(p.resolve()==p,"Model path contains a symbolic link")
        return p
    def workspace(self,ref):
        idx=self.check_index()
        name,version=split_ref(ref);p=self.target(name,version)
        c.require(ref in idx["entries"],"Model version not registered")
        w=Workspace(p);s=w.state()
        c.require(s.get("identity") and identity_ref(s["identity"])==ref and c.hash_bytes(c.canonical(s["identity"]))==idx["entries"][ref],"Catalog identity mismatch")
        return w
    def list(self):
        self.check_index();result=[]
        for family in sorted((self.path/"models").iterdir()):
            if not family.is_dir() or not SLUG.fullmatch(family.name):continue
            for version in sorted(family.iterdir()):
                if not version.is_dir() or not SLUG.fullmatch(version.name):continue
                ref=f"{family.name}@{version.name}";w=self.workspace(ref);s=w.state()
                result.append({"ref":ref,"state":"sealed" if s.get("sealed") else "development","selected":s["selected"],
                               "initial_revision":s["identity"]["initial_revision"],"source":s["identity"]["source"],
                               "release_id":s["sealed"]["release_id"] if s.get("sealed") else None})
        return result
    def init(self):
        c.require(not self.path.exists(),"Catalog directory already exists; choose a new path")
        self.path.parent.mkdir(parents=True,exist_ok=True)
        temporary=Path(tempfile.mkdtemp(prefix=".catalog-init-",dir=self.path.parent))
        try:
            staging=Catalog(temporary);(temporary/"models").mkdir()
            atomic_json(temporary/"catalog.json",{"schema":1,"kind":"atlas-family-catalog","entries":{}})
            result=staging._create("atlas-tiny","fixture-v1",source=None,fresh=None,birth_model=True)
            # The entire first catalog is installed atomically.
            c.require(not self.path.exists(),"Catalog path appeared during initialization")
            temporary.rename(self.path)
            result["workspace"]=str(self.target("atlas-tiny","fixture-v1"));return result
        finally:
            if temporary.exists():shutil.rmtree(temporary)
    def fresh(self,name,version,corpus,source_note,config):
        self.check_index();slug(name);slug(version)
        c.require(not self.target(name,version).parent.exists() or not any(p.is_dir() and SLUG.fullmatch(p.name) for p in self.target(name,version).parent.iterdir()),"Model identity already exists; use model-version")
        c.require(bool(source_note.strip()),"Explicit training source is required")
        raw=Path(corpus).read_bytes();c.require(0<len(raw)<=10_000_000,"Corpus must be 1 byte–10 MB")
        rows=[{"id":f"fresh-{i:06d}","kind":"text","text":s,"prompt":"","weight":1,"split":"train",
               "source":source_note+" | file-sha256:"+c.hash_bytes(raw)} for i,s in enumerate(c.sentences(raw.decode("utf-8")),1)]
        c.require(bool(rows),"No training examples")
        c.config_validate(config);c.validate_data(rows)
        v,E,W,details=c.train(config,rows,c.SPECIAL)
        m={"config":config,"data":rows,"vocab":v,"E":E,"W":W}
        details={**details,"corpus_sha256":c.hash_bytes(raw),"source":source_note,"fingerprint":fingerprint(m),"train_metrics":c.evaluate(m,rows,"train"),"eval_metrics":c.evaluate(m,rows,"eval")}
        return self._create(name,version,source=None,fresh=(m,details))
    def fork(self,source,name,version,mode):
        self.root_check()
        return self._create(name,version,source=source,fresh=None,mode=mode)
    def _create(self,name,version,source,fresh,birth_model=False,mode=None):
        name=slug(name);version=slug(version);target=self.target(name,version)
        slug(name);slug(version)
        self.root_check()
        with workspace_lock(self.path):
            index=self.check_index()
            c.require(not target.exists(),"Model version already exists; choose a new version")
            if mode=="version":
                c.require(source is not None,"A predecessor version is required")
                ss=source.state()
                c.require(ss.get("identity") and ss.get("sealed") and ss["identity"]["name"]==name,
                          "A successor version must derive from a sealed version of the same model")
                c.require(source.path==self.target(ss["identity"]["name"],ss["identity"]["version"]),"Predecessor must belong to this catalog")
            else:
                c.require(not target.parent.exists() or not any(p.is_dir() and SLUG.fullmatch(p.name) for p in target.parent.iterdir()),"Model identity already exists; use model-version from its sealed predecessor")
            target.parent.mkdir(parents=True,exist_ok=True)
            temp=Path(tempfile.mkdtemp(prefix=".creating-",dir=target.parent))
            w=Workspace(temp)
            try:
                if birth_model:
                    rid=w.init();src={"kind":"historical-birth","checkpoint_sha256":BIRTH_HASH};probes=[]
                elif fresh is not None:
                    m,details=fresh;w.revs.mkdir()
                    rid=w.save(m,"initial-training","fresh-model-root",None,details)
                    src={"kind":"fresh-corpus","corpus_sha256":details["corpus_sha256"],"source":details["source"]}
                    probes=[]
                else:
                    c.require(source is not None,"No model source")
                    ss=source.state();source.verify();m=source.load()
                    c.require(m["id"] in ss["accepted"],"Source revision is not accepted")
                    rid=m["id"];w.revs.mkdir();ancestors=[];r=rid
                    while r is not None:
                        c.require(r not in ancestors,"Source lineage cycle")
                        old=source.load(r);c.require(r in ss["accepted"],"Source ancestor not accepted")
                        shutil.copytree(source.revs/r,w.revs/r,symlinks=False)
                        w.load(r);ancestors.append(r);r=old["record"]["parent"]
                    src={"kind":"successor" if mode=="version" else "fork","source_model":identity_ref(ss["identity"]) if ss.get("identity") else None,
                         "source_revision":rid,"source_release_id":ss["sealed"]["release_id"] if ss.get("sealed") else None,"fingerprint":fingerprint(m),
                         "source_identity_sha256":c.hash_bytes(c.canonical(ss["identity"])) if ss.get("identity") else None,
                         "source_catalog_local":bool(ss.get("identity") and source.path==self.target(ss["identity"]["name"],ss["identity"]["version"]))}
                    probes=ss["probes"]
                m=w.load(rid)
                ident={"schema":1,"name":name,"version":version,"initial_revision":rid,"source":src,"created_at":now(),"workbench":__version__}
                atomic_json(w.path/"model.json",ident)
                s={"selected":rid,"draft":{"config":m["config"],"data":m["data"]},"accepted":ancestors if source is not None and not birth_model and fresh is None else [rid],
                   "rejected":[],"probes":probes,"identity":ident,"sealed":None}
                atomic_json(w.state_path,s)
                with workspace_lock(w.path):
                    j=Journal(w)
                    try:
                        operation="model-create" if fresh else "catalog-init" if birth_model else "model-version" if mode=="version" else "model-fork"
                        seq=j.append({"phase":"start","command":operation,"time":now(),"arguments":{"identity":ident},"before":j.state_snapshot()})
                        w.verify()
                        if birth_model:seal(w,note="Registered historical immutable birth checkpoint")
                        info=model_info(w)
                        j.append({"phase":"success","command":operation,"start_seq":seq,"time":now(),"after":j.state_snapshot(),"result":info})
                    finally:j.close()
                # Catalog exclusive lock prevents rival CLI from claiming the version.
                c.require(not target.exists(),"Target appeared during creation; abort")
                temp.rename(target)
                index["entries"][f"{name}@{version}"]=c.hash_bytes(c.canonical(ident))
                atomic_json(self.path/"catalog.json",index)
                return {**info,"workspace":str(target),"source_unchanged":True,"experimental_only":True}
            finally:
                if temp.exists():shutil.rmtree(temp)

def model_info(w):
    s=w.state();ident=s.get("identity")
    c.require(ident is not None,"Workspace is not a named model version; use model-fork or catalog-init")
    m=w.load()
    return {"ref":identity_ref(ident),"identity":ident,"state":"sealed" if s.get("sealed") else "development","selected":m["id"],
            "initial_revision":ident["initial_revision"],"fingerprint":fingerprint(m),"parameters":m["E"].size+m["W"].size,
            "draft_dirty":w.dirty(),"protected_probes":len(s["probes"]),"release":s.get("sealed"),"experimental_only":True}

def seal(w,note):
    s=w.state();c.require(s.get("identity") is not None,"Cannot seal an unnamed workspace")
    c.require(not s.get("sealed"),"Version already sealed; create a successor instead")
    c.require(isinstance(note,str) and bool(note.strip()),"A seal note is required")
    c.require(not w.dirty(),"Staged changes exist; review/accept or reset before sealing")
    w.verify();c.require(not any(r["review_status"]=="pending" for r in w.history()),"Pending candidates remain; accept or reject them before sealing")
    m=w.load();probes=evaluate_probes(m,s["probes"])
    c.require(all(p["passed"] for p in probes),"Protected regression probe failed; cannot seal version")
    release={"schema":1,"ref":identity_ref(s["identity"]),"identity_sha256":c.hash_bytes(c.canonical(s["identity"])),"revision":m["id"],
             "fingerprint":fingerprint(m),"draft_sha256":c.hash_bytes(c.canonical(s["draft"])),"probes_sha256":c.hash_bytes(c.canonical(s["probes"])),
             "note":note,"sealed_at":now(),"protected_probes":probes,"experimental_only":True}
    release["release_id"]=c.hash_bytes(c.canonical(release))
    s["sealed"]=release;atomic_json(w.state_path,s)
    return release

def verify_catalog(cat):
    items=cat.list();by_ref={m["ref"]:m for m in items}
    c.require("atlas-tiny@fixture-v1" in by_ref and by_ref["atlas-tiny@fixture-v1"]["state"]=="sealed","Canonical birth model missing or unsealed")
    total=0
    for item in items:
        w=cat.workspace(item["ref"])
        with workspace_lock(w.path):
            j=Journal(w)
            try:
                info=w.verify();jreport=j.verify()
                c.require(not jreport["unfinished_operation_sequences"],f'{item["ref"]}: interrupted operation needs recovery')
                s=w.state();src=s["identity"]["source"];m=w.load(s["identity"]["initial_revision"])
                if src["kind"] in ("fork","successor"):
                    c.require(fingerprint(m)==src["fingerprint"] and m["id"]==src["source_revision"],"Source fingerprint mismatch")
                    prev=src.get("source_model")
                    if src.get("source_catalog_local"):
                        c.require(prev in by_ref,"Local source model version missing")
                        origin=cat.workspace(prev);c.require(c.hash_bytes(c.canonical(origin.state()["identity"]))==src["source_identity_sha256"],"Cross-model source identity mismatch");original=origin.load(src["source_revision"])
                        c.require(fingerprint(original)==src["fingerprint"],"Cross-model source fingerprint mismatch")
                        if src.get("source_release_id"):
                            prev_state=origin.state();c.require(prev_state.get("sealed") and prev_state["sealed"]["release_id"]==src["source_release_id"] and prev_state["sealed"]["revision"]==src["source_revision"],"Source seal mismatch")
                    if src["kind"]=="successor":c.require(prev in by_ref and split_ref(prev)[0]==s["identity"]["name"],"Missing or incorrect predecessor version")
                total+=info["verified_revisions"]
            finally:j.close()
    return {"models":len({split_ref(x["ref"])[0] for x in items}),"versions":len(items),"verified_revision_copies":total,"integrity_only":True}
