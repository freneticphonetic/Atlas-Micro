"""Test connected inference tracing, review gates, journal, recovery and regression probes."""
import json
from pathlib import Path
import sqlite3
import subprocess
import sys
import tempfile
import numpy as np
ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/"src"))
from atlas_workbench import core as c
from atlas_workbench.store import Workspace
from atlas_workbench.journal import Journal,workspace_lock,now

def test():
    with tempfile.TemporaryDirectory() as temp:
        path=Path(temp)/"workspace"
        def cli(*args,fail=False):
            p=subprocess.run([sys.executable,str(ROOT/"scripts/workbench.py"),"--workspace",str(path),*map(str,args)],capture_output=True,text=True)
            assert (p.returncode!=0)==fail,(args,p.stdout,p.stderr)
            return p.stderr if fail else json.loads(p.stdout)
        base=cli("init")["selected"]
        first=cli("infer","Hello 👋","--top","1")
        text=first["text"];rid=first["run_id"]
        assert text==", let part of a browser experiment."
        rec=cli("run-show",rid)
        assert rec["revision"]==base and rec["initial_state"]=={"id":43,"token":"hello"}
        assert rec["result"]["stop_reason"]=="end_token" and len(rec["result"]["trace"])==9
        observed=rec["result"]["trace"][0]
        assert observed["output"]=="," and observed["input_id"]==43 and observed["output_id"]==3
        assert observed["sampling_interval"][0]<=observed["random_draw"]<=observed["sampling_interval"][1]
        info=cli("run-step",rid,0,"--all","--ablate","0")
        assert info["reconstructed"]["matches_record"] and len(info["components"])==32 and len(info["predictions"])==138
        assert abs(sum(x["probability"] for x in info["predictions"])-1)<1e-12
        assert abs(info["reconstructed"]["contribution_sum"]-observed["chosen_logit"])<1e-10
        assert not info["counterfactual_ablation"]["weights_changed"]
        assert cli("run-replay",rid)["matches_token_trace_and_draws"]
        # Protected probe enforces exact desired output. Pending candidates remain inspectable.
        probe=cli("probe-add","Hello","--expected",text,"--label","preserve birth greeting")["added"]["id"]
        p=cli("probe-run");assert p["passed"] and p["probes"][0]["run_id"]
        cli("config","--tokenizer","unicode-word")
        assert not cli("preflight")["ready"]
        assert "rebuild" in cli("train","--name","invalid",fail=True)
        cli("reset-draft")
        cli("correct","Hello","--desired","there.","--desired","world.","--weight","10","--source","synthetic test")
        saved_draft=cli("draft-history")["snapshots"][0]["id"]
        assert cli("preflight")["ready"]
        preview=cli("train","--name","preview","--preview");assert preview["candidate"] is None
        pending=cli("train","--name","candidate")["candidate"]
        w=Workspace(path);assert w.state()["selected"]==base
        assert cli("infer","Hello")["text"]==text
        predicted=cli("infer","Hello","--revision",pending)["text"]
        assert predicted=="there."
        review=cli("review",pending);assert review["requires_acknowledgement"] and review["failed_probes"]==[probe]
        assert "Protected regression probe failed" in cli("accept",pending,"--ack-risk",fail=True)
        assert "Candidate is not accepted" in cli("checkout",pending,"--discard-draft",fail=True)
        assert "not accepted" in cli("export",Path(temp)/"illegal-export","--revision",pending,fail=True)
        cli("reject",pending)
        assert cli("review",pending)["status"]=="rejected"
        # Explicitly revise the intended test; rejection evidence remains intact.
        cli("probe-remove",probe)
        cli("probe-add","Hello","--expected","there.","--expected","world.","--label","new desired greeting")
        candidate=cli("train","--name","corrected")["candidate"]
        assert cli("review",candidate)["failed_probes"]==[]
        assert "significant change" in cli("accept",candidate,fail=True)
        # Changing draft after candidate creation invalidates the candidate's applicability.
        row=cli("data-add","Extra text.","--source","synthetic distraction")["staged"][0]["id"]
        assert not cli("review",candidate)["applicable"]
        assert "no longer matches" in cli("accept",candidate,"--ack-risk",fail=True)
        cli("data-remove",row)
        assert cli("review",candidate)["applicable"]
        cli("accept",candidate,"--ack-risk")
        assert cli("infer","Hello")["text"]==predicted
        assert cli("run-replay",rid)["matches_text"]
        assert cli("run-step",rid,0)["revision"]==base
        assert cli("compare",base,candidate,"--prompt","Hello")["probes"][0]["left_run_id"]
        # Recover draft even after discarding; does not change selected weights.
        cli("checkout",base)
        cli("draft-restore",saved_draft)
        assert cli("status")["draft_dirty"]
        assert len(cli("data-list")["examples"])==45
        cli("reset-draft")
        assert cli("status")["selected"]==base
        events=cli("audit","--command","accept","--limit","20")["events"]
        assert any(e["phase"]=="error" for e in events) and any(e["phase"]=="success" for e in events)
        assert all(e["after"]["selected"]==base for e in events if e["phase"]=="error")
        # Crash recovery and OS lock: simulate unfinished journal entry, then require explicit reconciliation.
        with workspace_lock(path):
            j=Journal(w)
            seq=j.append({"phase":"start","command":"synthetic-interruption","time":now(),"arguments":{},"before":j.state_snapshot()})
            j.close()
            assert "Workspace busy" in cli("status",fail=True)
        assert seq in cli("verify")["journal"]["unfinished_operation_sequences"]
        assert "Unfinished journal" in cli("data-add","Blocked.","--source","synthetic",fail=True)
        assert seq in cli("recover","--ack-interruption")["reconciled"]
        assert cli("verify")["journal"]["unfinished_operation_sequences"]==[]
        # Journal and draft corruption fail closed. Restore only intentionally damaged test files.
        db=path/"journal.sqlite3"
        with sqlite3.connect(db) as conn:
            raw=conn.execute("SELECT body FROM runs WHERE id=?",(rid,)).fetchone()[0]
            conn.execute("UPDATE runs SET body=? WHERE id=?",(raw+b" ",rid))
        assert "Run record hash mismatch" in cli("status",fail=True)
        with sqlite3.connect(db) as conn:conn.execute("UPDATE runs SET body=? WHERE id=?",(raw,rid))
        state=w.state_path.read_bytes();s=json.loads(state);s["draft"]["config"]["rank"]=31;w.state_path.write_bytes(c.canonical(s))
        assert "state differs from journal" in cli("status",fail=True)
        w.state_path.write_bytes(state)
        final=cli("verify")
        assert final["verified_revisions"]==3
        assert final["journal"]["recorded_runs"]>=7
        assert final["journal"]["recovery_snapshots"]>=5
        print(json.dumps({"original_output":text,"first_step_probability":observed["probability"],"first_step_logit":observed["chosen_logit"],"first_step_draw":observed["random_draw"],"inspected_components":len(info["components"]),"inspected_predictions":len(info["predictions"]),"corrected_output":predicted,"candidate_review_gating":"passed","protected_probe_gating":"passed","draft_recovery":"passed","historical_run_replay":"passed","interruption_recovery":"passed","workspace_lock":"passed","tamper_detection":"passed","journal":final["journal"],"all_tests":"passed"},indent=2))
if __name__=="__main__":test()
