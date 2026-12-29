"""End-to-end family/version creation, sealed protection and lineage verification."""
import json
from pathlib import Path
import subprocess
import sys
import tempfile
import numpy as np
ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/"src"))
from atlas_workbench import core as c
from atlas_workbench.catalog import Catalog
from atlas_workbench.store import Workspace

def test():
    with tempfile.TemporaryDirectory() as temp:
        root=Path(temp);catalog=root/"catalog"
        def cli(*args,model=None,workspace=None,fail=False):
            cmd=[sys.executable,str(ROOT/"scripts/workbench.py"),"--catalog",str(catalog)]
            if model:cmd+=["--model",model]
            if workspace:cmd+=["--workspace",str(workspace)]
            p=subprocess.run(cmd+list(map(str,args)),capture_output=True,text=True)
            assert (p.returncode!=0)==fail,(args,p.stdout,p.stderr)
            return p.stderr if fail else json.loads(p.stdout)
        birth=cli("catalog-init")
        base="atlas-tiny@fixture-v1";assert birth["ref"]==base and birth["state"]=="sealed"
        assert cli("catalog-init",fail=True)
        cat=Catalog(catalog);bw=cat.workspace(base)
        base_snapshot=bw.state_path.read_bytes()
        base_weights=(bw.revs/birth["selected"]/"embedding.bin").read_bytes(),(bw.revs/birth["selected"]/"projection.bin").read_bytes()
        raw_response=cli("infer","Hello",model=base)["text"]
        assert raw_response==", let part of a browser experiment."
        assert "sealed" in cli("correct","Hello","--desired","there.","--source","test",model=base,fail=True)
        assert "sealed" in cli("config","--rank","16",workspace=bw.path,fail=True)
        assert "sealed" in cli("train","--name","unsafe",model=base,fail=True)
        assert "sealed" in cli("probe-add","Hello","--expected","there.","--label","bad",model=base,fail=True)
        assert "sealed" in cli("checkout",birth["selected"],model=base,fail=True)
        child=cli("model-version","0.1.0",model=base);ref=child["ref"];cw=cat.workspace(ref)
        assert child["state"]=="development" and child["selected"]==birth["selected"] and child["fingerprint"]==birth["fingerprint"]
        assert child["identity"]["source"]["source_release_id"]==birth["release"]["release_id"]
        assert (cw.revs/child["selected"]/"embedding.bin").read_bytes()==base_weights[0]
        assert (cw.revs/child["selected"]/"projection.bin").read_bytes()==base_weights[1]
        assert not (cw.revs/child["selected"]/"embedding.bin").samefile(bw.revs/birth["selected"]/"embedding.bin")
        assert cli("model-version","0.1.0",model=base,fail=True)
        assert "sealed version" in cli("model-version","0.2.0",model=ref,fail=True)
        # Protected suite local to version. A pending candidate remains blocked.
        oldprobe=cli("probe-add","Hello","--expected",raw_response,"--label","old behavior",model=ref)["added"]["id"]
        cli("correct","Hello","--desired","there.","--desired","world.","--weight","10","--source","synthetic correction",model=ref)
        candidate=cli("train","--name","greeting-v2",model=ref)["candidate"]
        assert cli("review",candidate,model=ref)["failed_probes"]==[oldprobe]
        assert cli("model-seal","--note","premature",model=ref,fail=True)
        assert "Protected regression probe failed" in cli("accept",candidate,"--ack-risk",model=ref,fail=True)
        # Explicit version-specific behavior change, not edit to historical parent.
        cli("probe-remove",oldprobe,model=ref)
        probe=cli("probe-add","Hello","--expected","there.","--expected","world.","--label","new greeting",model=ref)["added"]
        cli("accept",candidate,"--ack-risk",model=ref)
        res=cli("infer","Hello","--trace",model=ref);assert res["text"]=="there."
        record=cli("run-show",res["run_id"],model=ref);assert record["model_version"]["ref"]==ref
        release=cli("model-seal","--note","Greeting version reviewed",model=ref)
        assert release["revision"]==candidate and release["experimental_only"]
        assert cli("infer","Hello",model=base)["text"]==raw_response
        assert cli("model-info",model=base)["fingerprint"]==birth["fingerprint"]
        assert bw.state_path.read_bytes()==base_snapshot
        assert (bw.revs/birth["selected"]/"embedding.bin").read_bytes()==base_weights[0]
        assert (bw.revs/birth["selected"]/"projection.bin").read_bytes()==base_weights[1]
        assert "sealed" in cli("data-remove","birth-001",workspace=cw.path,fail=True)
        assert cli("model-seal","--note","overwrite",model=ref,fail=True)
        exportdir=root/"exports"/"v2"
        cli("export",exportdir,model=ref)
        meta=json.loads((exportdir/"model-version.json").read_text());assert meta["sealed_release"]["release_id"]==release["release_id"]
        assert c.hash_bytes((exportdir/"model-version.json").read_bytes())==json.loads((exportdir/"sha256.json").read_text())["model-version.json"]
        assert subprocess.check_output(["node",str(ROOT/"scripts/run.mjs"),"Hello","--manifest",str(exportdir/"atlas-tiny.json")],text=True).strip()=="there."
        # New version inherits the approved predecessor checkpoint and probe suite (by value).
        nxt=cli("model-version","0.2.0",model=ref)
        assert nxt["selected"]==candidate and nxt["protected_probes"]==1
        assert cli("probe-list",model=nxt["ref"])["probes"]==[probe]
        cli("probe-remove",probe["id"],model=nxt["ref"])
        assert cli("probe-list",model=ref)["probes"]==[probe]
        # New identity fork from existing accepted weights.
        fork=cli("model-fork","atlas-scout","0.0.1",model=ref)
        assert fork["identity"]["source"]["kind"]=="fork" and fork["selected"]==candidate and fork["fingerprint"]==release["fingerprint"]
        assert cli("model-fork","atlas-tiny","9.9.9",model=ref,fail=True)
        # Real independent training from new source; not a clone of Atlas.
        corpus=root/"corpus.txt";corpus.write_text("Red fox walks. Blue bird sings. Red bird walks. Green fox sings.")
        fresh=cli("model-create","atlas-independent","0.0.1","--corpus",corpus,"--rank","4","--source","synthetic independent test")
        fw=cat.workspace(fresh["ref"]);fm=fw.load()
        assert fresh["identity"]["source"]["kind"]=="fresh-corpus" and fresh["selected"]!=birth["selected"]
        assert fm["config"]["rank"]==4 and "fox" in fm["vocab"] and "hello" not in fm["vocab"]
        assert fm["record"]["parent"] is None and not cli("verify",model=fresh["ref"])["root_matches_birth"]
        result=cli("infer","Red",model=fresh["ref"])
        assert result["text"]
        cli("model-seal","--note","fresh model initial training",model=fresh["ref"])
        newfresh=cli("model-version","0.0.2",model=fresh["ref"]);assert newfresh["selected"]==fresh["selected"]
        assert not cli("verify",model=newfresh["ref"])["root_matches_birth"]
        # Existing anonymous workspace can seed a new identity; no migration overwrite.
        legacy=root/"legacy";legacy_id=cli("init",workspace=legacy)["selected"]
        adopted=cli("model-fork","atlas-adopted","0.0.1",workspace=legacy)
        assert adopted["selected"]==legacy_id and adopted["identity"]["source"]["source_model"] is None
        assert cli("status",workspace=legacy)["selected"]==legacy_id
        # Shell switching selects named models without modifying weights.
        proc=subprocess.run([sys.executable,str(ROOT/"scripts/workbench.py"),"--catalog",str(catalog),"--model",base,"shell"],input='use atlas-tiny@0.1.0\ninfer Hello --top 0\nexit\n',text=True,capture_output=True,check=True)
        assert '"text": "there."' in proc.stdout
        stats=cli("catalog-verify")
        assert stats["models"]==4 and stats["versions"]==7
        # Index detects missing version, and sealed checksum detects external corruption.
        missing=cat.target("atlas-scout","0.0.1");hidden=missing.parent/".hidden";missing.rename(hidden)
        assert "index/directory mismatch" in cli("catalog-verify",fail=True);hidden.rename(missing)
        raw=bw.revs/birth["selected"]/"embedding.bin";original=raw.read_bytes()
        raw.write_bytes(bytes([original[0]^1])+original[1:])
        assert "Snapshot hash mismatch" in cli("infer","Hello",model=base,fail=True)
        raw.write_bytes(original)
        assert cli("catalog-verify")==stats
        print(json.dumps({"birth_output":raw_response,"successor_output":res["text"],"initial_weights_byte_identical":True,
                          "independent_files":True,"birth_snapshot_unchanged":True,"fresh_model_output":result["text"],
                          "fresh_model_parameters":fresh["parameters"],"sealed_write_protection":"passed",
                          "same_name_version_collision_rejection":"passed","protected_probe_isolation":"passed",
                          "independent_fresh_training":"passed","fork_lineage":"passed","legacy_adoption":"passed",
                          "catalog_missing_version_detection":"passed","external_weight_tamper_detection":"passed",
                          "catalog":stats,"all_tests":"passed"},indent=2))
if __name__=="__main__":test()
