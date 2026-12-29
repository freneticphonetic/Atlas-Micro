"""Numerical, CLI and integrity end-to-end tests; isolated temp workspace."""
import json
import math
from pathlib import Path
import subprocess
import sys
import tempfile
import numpy as np

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/"src"))
from atlas_workbench import core as c
from atlas_workbench.store import Workspace,birth

def test():
    b=birth()
    assert len(b["data"])==43 and len(b["vocab"])==138 and b["E"].size+b["W"].size==8832
    assert c.generate(b,"Hello")["text"]==", let part of a browser experiment."
    assert c.generate(b,"Hello 👋")["text"]==c.generate(b,"Hello")["text"]
    assert c.generate(b,"Atlas")["text"]=="is a small budget."
    v,E,W,meta=c.train(b["config"],b["data"],b["vocab"])
    reconstructed={**b,"vocab":v,"E":E,"W":W}
    reconstruction=c.compare(b,reconstructed)
    assert reconstruction["max_tv"]<1e-6
    original=c.generate(b,"Hello")["text"]
    with tempfile.TemporaryDirectory() as tmp:
        tmp=Path(tmp);path=tmp/"workspace";w=Workspace(path)
        def cli(*args,fail=False):
            p=subprocess.run([sys.executable,str(ROOT/"scripts/workbench.py"),"--workspace",str(path),*map(str,args)],capture_output=True,text=True)
            assert (p.returncode!=0)==fail,(args,p.stdout,p.stderr)
            return p.stderr if fail else json.loads(p.stdout)
        root=cli("init")["selected"]
        assert cli("status")["parameters"]==8832
        assert cli("infer","Hello","--trace")["text"]==original
        assert not cli("status")["draft_dirty"]
        assert cli("tokenize","Hello 👋")["prompt_state"]=="hello"
        assert cli("vocab","--filter","hello")["tokens"][0]["id"]==43
        cli("config","--vocab-policy","locked")
        cli("correct","Hello","--desired","there.","--desired","world.","--weight","10","--source","synthetic developer test")
        assert "Locked vocabulary" in cli("train","--name","blocked",fail=True)
        cli("config","--vocab-policy","extend")
        assert cli("status")["selected"]==root
        assert cli("infer","Hello")["text"]==original
        # Add eval-only material; the training corpus must not learn it.
        held=cli("data-add","A quokka arrives.","--split","eval","--source","test-only example")["staged"][0]["id"]
        assert "quokka" in cli("data-audit")["eval_oov_against_proposed_vocab"]
        assert "quokka" not in [r["token"] for r in cli("vocab","--draft")["tokens"]]
        preview=cli("train","--name","preview","--preview")
        assert preview["candidate"] is None and len(cli("history"))==1
        trained=cli("train","--name","greeting")
        child=trained["candidate"];assert child!=root
        assert cli("status")["selected"]==root
        assert cli("review",child)["status"]=="pending"
        cli("accept",child,"--ack-risk")
        m=w.load(child);assert m["vocab"][:138]==b["vocab"] and "quokka" not in m["vocab"]
        assert trained["eval_metrics"]["oov_targets"]==1
        result=cli("infer","Hello","--trace")
        assert result["text"] in ("there.","world.")
        p=c.distributions(m)[m["vocab"].index("hello")]
        combined=sum(p[m["vocab"].index(t)] for t in ("world","there"))
        assert combined>.8
        assert cli("compare",root,child,"--prompt","Hello")["probes"][0]["left"]==original
        assert len(cli("scan","--limit","32")["units"])==32
        inspection=cli("inspect","Hello","there")
        assert abs(sum(r["contribution"] for r in inspection["components"])-inspection["logit"])<1e-9
        assert len(cli("weights","embedding",43)["values"])==32
        # SafeTensors/raw shard export works with the original Node inference implementation.
        dest=tmp/"export";ex=cli("export",dest)
        assert ex["legacy_js_compatible"]
        node=subprocess.check_output(["node",str(ROOT/"scripts/run.mjs"),"Hello","--manifest",str(dest/"atlas-tiny.json")],text=True).strip()
        assert node==result["text"]
        assert cli("export",dest,fail=True)
        for f,digest in json.loads((dest/"sha256.json").read_text()).items():assert c.hash_bytes((dest/f).read_bytes())==digest
        # Staged data editing, eval-only changes, rollback and branch persistence.
        cli("data-edit",held,"--text","A wombat arrives.")
        assert cli("data-list","--split","eval")["examples"][0]["text"]=="A wombat arrives."
        assert cli("checkout",root,fail=True)
        cli("reset-draft")
        assert cli("scale","0","0")["candidate"] is None
        debug=cli("scale","0","0","--commit")["candidate"]
        cli("accept",debug,"--ack-risk")
        assert np.all(w.load(debug)["W"][0]==0) and np.any(w.load(child)["W"][0]!=0)
        cli("checkout",root)
        rejected=cli("consolidate","--min-rank","31","--tolerance","0.01","--commit")
        assert rejected["accepted_rank"] is None and cli("status")["selected"]==root
        accepted=cli("consolidate","--min-rank","31","--tolerance","1","--commit")
        assert accepted["accepted_rank"]==31 and w.load()["config"]["rank"]==32
        cli("accept",accepted["candidate"],"--ack-risk")
        assert w.load()["config"]["rank"]==31
        cli("checkout",root)
        # Alternative tokenizer must be a coherent new revision. Old model remains intact.
        cli("config","--tokenizer","unicode-word","--normalization","casefold")
        assert "rebuild" in cli("train","--name","bad-tokenizer",fail=True)
        cli("config","--vocab-policy","rebuild")
        cli("data-add","Café déjà vu, Γειά!","--source","synthetic tokenizer test")
        t=cli("tokenize","CAFÉ Γειά!","--draft")
        assert t["tokens"][0]["text"]=="café" and t["tokens"][0]["known"]
        assert cli("tokenize","CAFÉ")["tokenizer"]=="ascii-word"
        unicode_rev=cli("train","--name","unicode")["candidate"]
        cli("accept",unicode_rev,"--ack-risk")
        assert not cli("compare",root,unicode_rev)["token_metric_comparable"]
        assert not cli("export",tmp/"unicode-export")["legacy_js_compatible"]
        assert not (tmp/"unicode-export"/"atlas-tiny.json").exists()
        assert (tmp/"unicode-export"/"experimental-manifest.json").is_file()
        cli("checkout",root)
        cli("config","--tokenizer","character","--rank","12","--vocab-policy","rebuild")
        char_rev=cli("train","--name","character")["candidate"]
        cli("accept",char_rev,"--ack-risk")
        assert " " in w.load(char_rev)["vocab"]
        assert cli("tokenize","Hello")["tokens"][0]["text"]=="h"
        cli("checkout",root)
        assert cli("infer","Hello")["text"]==original
        # Import provenance, exact duplicate and removal.
        file=tmp/"examples.txt";file.write_text("The model runs. The model runs.")
        imp=cli("data-import",file,"--source","local synthetic data")["staged"]
        assert len(imp)==2 and "file-sha256:" in imp[0]["source"]
        assert cli("data-audit")["duplicate_groups"]
        cli("data-remove",imp[0]["id"])
        cli("reset-draft")
        assert cli("verify")["verified_revisions"]==6
        shell=subprocess.run([sys.executable,str(ROOT/"scripts/workbench.py"),"--workspace",str(path),"shell"],input='infer Hello --top 0\nexit\n',text=True,capture_output=True,check=True)
        assert original in shell.stdout
        # Corrupt a candidate file, never the original. All reads and verify must reject it.
        damaged=path/"revisions"/child/"embedding.bin"
        raw=damaged.read_bytes();damaged.write_bytes(bytes([raw[0]^1])+raw[1:])
        assert "hash mismatch" in cli("infer","Hello","--revision",child,fail=True)
        assert "hash mismatch" in cli("verify",fail=True)
        damaged.write_bytes(raw)
        assert cli("verify")["verified_revisions"]==6
        print(json.dumps({"birth_output":original,"reconstruction_max_tv":reconstruction["max_tv"],"reconstruction_shared_states":reconstruction["shared_states"],"corrected_output":result["text"],"combined_target_probability":float(combined),"rank31_max_tv":rejected["tested"][0]["max_tv"],"persisted_revisions":6,"legacy_node_export_output":node,"unicode_and_character_revisions":"passed","held_out_vocabulary_isolation":"passed","integrity_rejection":"passed","interactive_shell":"passed","all_tests":"passed"},indent=2))
if __name__=="__main__":test()
