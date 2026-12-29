"""Local durable operation journal and inference-run recorder, using only stdlib."""
from __future__ import annotations
import contextlib
import datetime
import json
import os
import sqlite3
import time
from pathlib import Path
from . import core as c
from .store import atomic_json

def now():
    return datetime.datetime.now(datetime.timezone.utc).isoformat()

@contextlib.contextmanager
def workspace_lock(path):
    """OS-released exclusive lock; never permanently locks after a process crash."""
    with (path/"operation.lock").open("a+b") as f:
        if os.name=="nt":
            import msvcrt
            if f.seek(0,2)==0:f.write(b"0");f.flush()
            f.seek(0)
            try:msvcrt.locking(f.fileno(),msvcrt.LK_NBLCK,1)
            except OSError as e:raise ValueError("Workspace busy; another command is running") from e
            try:yield
            finally:f.seek(0);msvcrt.locking(f.fileno(),msvcrt.LK_UNLCK,1)
        else:
            import fcntl
            try:fcntl.flock(f.fileno(),fcntl.LOCK_EX|fcntl.LOCK_NB)
            except BlockingIOError as e:raise ValueError("Workspace busy; another command is running") from e
            try:yield
            finally:fcntl.flock(f.fileno(),fcntl.LOCK_UN)

def snapshot(w):
    s=w.state()
    result={"selected":s["selected"],"draft_sha256":c.hash_bytes(c.canonical(s["draft"])),
            "accepted_sha256":c.hash_bytes(c.canonical(s["accepted"])),
            "rejected_sha256":c.hash_bytes(c.canonical(s["rejected"])),"probes_sha256":c.hash_bytes(c.canonical(s["probes"]))}
    if s.get("identity"):
        result["identity_sha256"]=c.hash_bytes(c.canonical(s["identity"]))
        result["sealed_sha256"]=c.hash_bytes(c.canonical(s.get("sealed")))
    return result

class Journal:
    def __init__(self,w):
        self.w=w
        path=w.path/"journal.sqlite3"
        s=w.state()
        existing=path.exists()
        c.require(existing or not s.get("journal_initialized"),"Workspace journal missing; restore its backup rather than silently resetting history")
        self.db=sqlite3.connect(path,timeout=5)
        try:
            self.db.execute("PRAGMA synchronous=FULL")
            self.db.execute("PRAGMA journal_mode=DELETE")
            if not existing:
                with self.db:
                    self.db.execute("CREATE TABLE events (seq INTEGER PRIMARY KEY, body BLOB NOT NULL, digest TEXT NOT NULL UNIQUE)")
                    self.db.execute("CREATE TABLE runs (id TEXT PRIMARY KEY, body BLOB NOT NULL)")
                    self.db.execute("CREATE TABLE drafts (id TEXT PRIMARY KEY, body BLOB NOT NULL)")
                self.append({"phase":"journal-start","time":now(),"state":self.state_snapshot(),"previous_history":"preexisting revisions preserved; earlier commands were not recorded"})
            self.verify()
            if not s.get("journal_initialized"):
                s["journal_initialized"]=True;atomic_json(w.state_path,s)
        except BaseException:
            self.db.close();raise
    def close(self): self.db.close()
    def state_snapshot(self):
        s=self.w.state();body=c.canonical({"base_revision":s["selected"],"draft":s["draft"],"probes":s["probes"]});rid=c.hash_bytes(body)
        with self.db:self.db.execute("INSERT OR IGNORE INTO drafts VALUES (?,?)",(rid,body))
        return {**snapshot(self.w),"recovery_id":rid}
    def get_draft(self,id):
        c.require(isinstance(id,str) and 1<=len(id)<=64 and all(x in "0123456789abcdef" for x in id),"Invalid recovery ID")
        rows=self.db.execute("SELECT id,body FROM drafts WHERE id LIKE ?",(id+"%",)).fetchall()
        c.require(len(rows)==1,"Recovery snapshot not found or ambiguous");rid,body=rows[0]
        c.require(c.hash_bytes(body)==rid,"Recovery snapshot hash mismatch");return {"id":rid,**json.loads(body)}
    def drafts(self,limit):
        c.require(0<=limit<=10000,"Invalid limit")
        return [{"id":rid,"base_revision":r["base_revision"],"examples":len(r["draft"]["data"]),"config":r["draft"]["config"],"probes":len(r["probes"])} for rid,b in self.db.execute("SELECT id,body FROM drafts ORDER BY rowid DESC LIMIT ?",(limit,)) for r in [json.loads(b)]]
    def append(self,entry):
        row=self.db.execute("SELECT seq,digest FROM events ORDER BY seq DESC LIMIT 1").fetchone()
        seq,prev=(row[0]+1,row[1]) if row else (1,None)
        body=c.canonical({"seq":seq,"previous":prev,**entry});digest=c.hash_bytes(body)
        with self.db:self.db.execute("INSERT INTO events VALUES (?,?,?)",(seq,body,digest))
        return seq
    def record_run(self,record):
        raw=c.canonical(record);rid=c.hash_bytes(raw)
        with self.db:self.db.execute("INSERT OR IGNORE INTO runs VALUES (?,?)",(rid,raw))
        return rid
    def get_run(self,rid):
        c.require(isinstance(rid,str) and 1<=len(rid)<=64 and all(x in "0123456789abcdef" for x in rid),"Invalid run ID")
        rows=self.db.execute("SELECT id,body FROM runs WHERE id LIKE ?",(rid+"%",)).fetchall()
        c.require(len(rows)==1,"Run not found or ambiguous")
        id,body=rows[0];c.require(c.hash_bytes(body)==id,"Run record hash mismatch")
        return {"id":id,**json.loads(body)}
    def runs(self,limit,revision=None):
        c.require(0<=limit<=10000,"Invalid limit")
        rows=[]
        for id,body in self.db.execute("SELECT id,body FROM runs ORDER BY rowid DESC"):
            record=json.loads(body)
            if revision and record["revision"]!=revision:continue
            rows.append({"id":id,"revision":record["revision"],"prompt":record["prompt"],"text":record["result"]["text"],"seed":record["seed"],"time":record["time"],"steps":len(record["result"]["trace"])})
            if len(rows)>=limit:break
        return rows if limit else []
    def events(self,limit,operation=None):
        c.require(0<=limit<=10000,"Invalid limit")
        rows=[]
        for seq,body,digest in self.db.execute("SELECT seq,body,digest FROM events ORDER BY seq DESC"):
            event=json.loads(body)
            if operation and event.get("command")!=operation:continue
            rows.append({**event,"sha256":digest})
            if len(rows)>=limit:break
        return rows if limit else []
    def verify(self):
        previous=None;expected=1;starts=set();finished=set();last_state=None;recovery_refs=set();run_refs=set()
        for seq,body,digest in self.db.execute("SELECT seq,body,digest FROM events ORDER BY seq"):
            e=json.loads(body)
            c.require(seq==expected and e["seq"]==seq and e["previous"]==previous and c.hash_bytes(body)==digest and c.canonical(e)==body,"Operation journal chain mismatch")
            for k in ("state","before","after"):
                if e.get(k) and e[k].get("recovery_id"):recovery_refs.add(e[k]["recovery_id"]);last_state=e[k]
            result=e.get("result") or {}
            if isinstance(result,dict):
                if result.get("run_id"):run_refs.add(result["run_id"])
                for probe in result.get("probes",[]):
                    if isinstance(probe,dict):
                        if "left_run_id" in probe:run_refs.update([probe["left_run_id"],probe["right_run_id"]])
                        if "run_id" in probe:run_refs.add(probe["run_id"])
            if e.get("phase")=="start":starts.add(seq)
            elif e.get("phase") in ("success","error","interrupted"):
                op=e["start_seq"];c.require(op in starts and op not in finished,"Invalid operation journal lifecycle");finished.add(op)
            previous=digest;expected+=1
        c.require(expected>1,"Empty operation journal")
        count=0;run_ids=set()
        for rid,body in self.db.execute("SELECT id,body FROM runs"):
            record=json.loads(body);c.require(c.hash_bytes(body)==rid and c.canonical(record)==body,"Run record hash mismatch")
            c.require((self.w.revs/record["revision"]).is_dir(),"Recorded inference revision missing")
            c.require(record["operation_seq"] in starts,"Run not linked to a recorded operation");run_ids.add(rid);count+=1
        c.require(run_refs<=run_ids,"Journal references missing run")
        recovered=set()
        for rid,body in self.db.execute("SELECT id,body FROM drafts"):
            c.require(c.hash_bytes(body)==rid,"Recovery snapshot hash mismatch");recovered.add(rid)
        c.require(recovery_refs<=recovered,"Journal references missing recovery snapshot")
        if not starts-finished and last_state:
            state=snapshot(self.w);c.require(all(last_state.get(k)==v for k,v in state.items()),"Workspace state differs from journal; investigate or restore backup")
        return {"recovery_snapshots":len(recovered),"events":expected-1,"recorded_runs":count,"unfinished_operation_sequences":sorted(starts-finished),"chain_tip":previous}
