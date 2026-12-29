"""Real loopback HTTP integration. No production data or browser required."""
import json
from pathlib import Path
import re
import sys
import tempfile
import threading
from urllib.request import Request, urlopen
from urllib.error import HTTPError
import subprocess

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/"src"))
from atlas_workbench.dashboard_server import DashboardServer
from atlas_workbench.catalog import Catalog

def test():
    with tempfile.TemporaryDirectory() as tmp:
        root=Path(tmp);server=DashboardServer(0,root/"catalog",root/"workspace",None)
        thread=threading.Thread(target=server.serve_forever,daemon=True);thread.start()
        def request(path="/",body=None,status=200,headers=None):
            h={"X-Atlas-Token":server.token,"Origin":server.origin}
            if body is not None:h["Content-Type"]="application/json"
            h.update(headers or {})
            req=Request(server.origin+path,data=json.dumps(body).encode() if body is not None else None,headers=h)
            try:
                with urlopen(req,timeout=90) as res:code,raw=res.status,res.read()
            except HTTPError as e:code,raw=e.code,e.read()
            assert code==status,(path,body,code,raw.decode()[:1000])
            return raw
        def api(*args,model=None,status=200):
            r=json.loads(request("/api/command",{"args":list(args),"model":model},status))
            return r["result"] if status==200 else r["error"]
        try:
            page=request().decode()
            assert server.token in page and "__ATLAS_TOKEN__" not in page
            assert request("/style.css") and request("/app.js")
            request("/../README.md",status=404)
            request("/",status=403,headers={"Host":"other.test"})
            request("/api/command",{"args":["catalog-init"]},403,{"Origin":"https://other.test"})
            request("/api/command",{"args":["catalog-init"]},403,{"X-Atlas-Token":"wrong"})
            assert not json.loads(request("/api/bootstrap"))["result"]["catalog_exists"]
            assert "allowed" in api("sh",status=400)
            assert "selection" in api("status","--workspace","/tmp/other",status=400)
            b=api("catalog-init");base=b["ref"];assert b["state"]=="sealed"
            bw=Catalog(root/"catalog").workspace(base)
            before=bw.state_path.read_bytes()
            assert api("snapshot-info",model=base)["parameters"]==8832
            assert api("snapshot-corpus",model=base)["total"]==43
            a=api("infer","--trace","--","Hello",model=base)
            assert a["text"]==", let part of a browser experiment."
            rid=a["run_id"];assert api("run-show",rid,model=base)["result"]["text"]==a["text"]
            step=api("run-step",rid,"0","--ablate","0",model=base)
            assert step["reconstructed"]["matches_record"] and len(step["components"])==32
            assert api("run-replay",rid,model=base)["matches_token_trace_and_draws"]
            assert len(api("scan",model=base)["units"])==32
            assert "sealed" in api("correct","Hello","--desired","there.","--source","test",model=base,status=400)
            child=api("model-version","dashboard-test",model=base);ref=child["ref"]
            assert child["selected"]==b["selected"]
            assert api("correct","Hello","--desired","there.","--desired","world.","--weight","10","--source","dashboard test",model=ref)["weights_unchanged"]
            assert api("preflight",model=ref)["ready"]
            t=api("train","--name","dashboard-candidate",model=ref);cid=t["candidate"]
            assert t["selected"]==b["selected"] and cid!=b["selected"]
            assert api("snapshot-corpus","--revision",cid,model=ref)["total"]==45
            assert api("snapshot-corpus",model=ref)["total"]==43
            assert api("review",cid,model=ref)["applicable"]
            api("accept",cid,"--ack-risk",model=ref)
            assert api("infer","Hello",model=ref)["text"]=="there."
            assert len(api("audit","--limit","50",model=ref)["events"])>0
            assert api("export",str(root/"export"),model=ref)
            assert (root/"export/atlas-tiny.json").exists()
            assert bw.state_path.read_bytes()==before
            assert api("infer","Hello",model=base)["text"]==a["text"]
            assert api("catalog-verify")["versions"]==2
            result=json.loads(request("/api/command",{"command":"status","model":ref}))["result"]
            direct=json.loads(subprocess.check_output([sys.executable,str(ROOT/"scripts/workbench.py"),"--catalog",str(root/"catalog"),"--model",ref,"status"],text=True))
            assert result==direct
            # Every explicit JS ID must exist exactly once in the HTML.
            ids=re.findall(r'\bid="([^"]+)"',page)
            assert len(ids)==len(set(ids))
            js=request("/app.js").decode()
            for el in re.findall(r'\$\("([^"]+)"\)',js):assert el in ids,el
            print(json.dumps({"http":"passed","request_authorization":"passed","cli_parity":"passed","original_response":a["text"],"step_reconstruction":"passed","sealed_mutation_blocked":True,"candidate_gate":"passed","successor_response":"there.","selected_and_historical_snapshot_inspection":"passed","journal_and_export":"passed","source_state_unchanged":True,"static_id_contract":"passed"},indent=2))
        finally:server.shutdown();server.server_close();thread.join()
if __name__=="__main__":test()
