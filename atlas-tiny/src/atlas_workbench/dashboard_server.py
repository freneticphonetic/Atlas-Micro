"""Loopback-only dashboard adapter. Every operation uses the same Python CLI dispatcher."""
from __future__ import annotations
import argparse
from http.server import BaseHTTPRequestHandler,ThreadingHTTPServer
import json
from pathlib import Path
import secrets
import shlex
import subprocess
import sys
import threading
from . import core as c, __version__
from .cli import parser as cli_parser
from .store import protected

ASSETS=Path(__file__).parent/"dashboard"
GLOBAL_COMMANDS={"catalog-init","model-list","catalog-verify","model-create"}
MAX_REQUEST=1_048_576

def commands():
    from argparse import _SubParsersAction
    return next(a.choices for a in cli_parser()._actions if isinstance(a,_SubParsersAction))

class DashboardServer(ThreadingHTTPServer):
    daemon_threads=True
    allow_reuse_address=True
    def __init__(self,port,catalog,workspace,initial_model):
        self.catalog=protected(Path(catalog))
        self.workspace=protected(Path(workspace))
        self.initial_model=initial_model
        self.token=secrets.token_urlsafe(32)
        self.command_lock=threading.Lock()
        self.allowed=set(commands())-{"shell"}
        super().__init__(("127.0.0.1",port),Handler)
        self.origin=f"http://127.0.0.1:{self.server_port}"
        self.expected_host=f"127.0.0.1:{self.server_port}"
    def bootstrap(self):
        return {"version":__version__,"catalog_exists":(self.catalog/"catalog.json").is_file(),
                "workspace_exists":(self.workspace/"state.json").is_file(),"initial_model":self.initial_model,
                "commands":[{"command":k,"description":v.description} for k,v in commands().items() if k in self.allowed]}
    def dispatch(self,body):
        c.require(isinstance(body,dict) and set(body)<= {"args","command","model"},"Invalid request")
        c.require(("args" in body)!=("command" in body),"Provide args or a CLI command")
        args=body.get("args")
        if args is None:
            c.require(isinstance(body["command"],str),"Command must be text");args=shlex.split(body["command"])
        c.require(isinstance(args,list) and 1<=len(args)<=256 and all(isinstance(x,str) and "\x00" not in x for x in args),"Invalid CLI arguments")
        c.require(args[0] in self.allowed,"Only Atlas workbench subcommands are allowed")
        c.require(not any(x.split("=",1)[0] in ("--workspace","--catalog","--model") for x in args[1:]),"Model/workspace selection belongs to the dashboard")
        model=body.get("model")
        if model is not None:
            from .catalog import split_ref
            split_ref(model)
        argv=[sys.executable,str(c.REPO/"scripts/workbench.py"),"--catalog",str(self.catalog)]
        if args[0] not in GLOBAL_COMMANDS:
            argv+=["--model",model] if model else ["--workspace",str(self.workspace)]
        # No shell, arbitrary executable, or client-controlled workspace path.
        if not self.command_lock.acquire(blocking=False):
            return 409,{"ok":False,"error":"Another dashboard command is running; wait for it to finish."}
        try:
            p=subprocess.run(argv+args,cwd=c.REPO,capture_output=True,text=True,encoding="utf-8",errors="replace")
            if p.returncode!=0:return 400,{"ok":False,"error":p.stderr.strip() or p.stdout.strip() or f"CLI exited {p.returncode}","command":args[0]}
            try:result=json.loads(p.stdout)
            except json.JSONDecodeError:result={"text":p.stdout}
            return 200,{"ok":True,"result":result,"command":args[0]}
        finally:self.command_lock.release()

class Handler(BaseHTTPRequestHandler):
    server_version="AtlasLocal/1"
    def log_message(self,*args):pass
    def reply(self,status,body,typ="application/json; charset=utf-8"):
        raw=body if isinstance(body,bytes) else body.encode() if isinstance(body,str) else c.canonical(body)
        self.send_response(status);self.send_header("Content-Type",typ);self.send_header("Content-Length",str(len(raw)))
        self.send_header("Cache-Control","no-store");self.send_header("X-Content-Type-Options","nosniff")
        self.send_header("Referrer-Policy","no-referrer");self.send_header("X-Frame-Options","DENY")
        self.send_header("Content-Security-Policy","default-src 'none'; script-src 'self'; style-src 'self'; img-src 'self' data:; connect-src 'self'; base-uri 'none'; frame-ancestors 'none'; form-action 'self'")
        self.end_headers()
        try:self.wfile.write(raw)
        except (BrokenPipeError,ConnectionResetError):pass
    def host_ok(self):
        return self.headers.get("Host")==self.server.expected_host
    def authorized(self,write=False):
        return self.host_ok() and secrets.compare_digest(self.headers.get("X-Atlas-Token",""),self.server.token) and (not write or self.headers.get("Origin")==self.server.origin)
    def do_GET(self):
        if not self.host_ok():return self.reply(403,{"ok":False,"error":"Loopback host required"})
        if self.path=="/":
            return self.reply(200,(ASSETS/"index.html").read_text().replace("__ATLAS_TOKEN__",self.server.token),"text/html; charset=utf-8")
        if self.path in ("/app.js","/style.css"):
            return self.reply(200,(ASSETS/self.path[1:]).read_bytes(),"text/javascript; charset=utf-8" if self.path.endswith(".js") else "text/css; charset=utf-8")
        if self.path=="/api/bootstrap" and self.authorized():return self.reply(200,{"ok":True,"result":self.server.bootstrap()})
        return self.reply(404,{"ok":False,"error":"Not found"})
    def do_POST(self):
        if self.path!="/api/command" or not self.authorized(write=True):return self.reply(403,{"ok":False,"error":"Local dashboard authorization required"})
        try:
            c.require(self.headers.get_content_type()=="application/json","JSON required")
            length=int(self.headers.get("Content-Length","0"))
            c.require(0<length<=MAX_REQUEST,"Invalid request length")
            body=json.loads(self.rfile.read(length));status,result=self.server.dispatch(body)
            self.reply(status,result)
        except (ValueError,TypeError,KeyError,OSError) as e:self.reply(400,{"ok":False,"error":str(e)})

def main(argv=None):
    p=argparse.ArgumentParser(description="Atlas local graphical dashboard (loopback only)")
    p.add_argument("--port",type=int,default=8765)
    p.add_argument("--catalog",default=str(c.REPO/"generated/model-catalog"))
    p.add_argument("--workspace",default=str(c.REPO/"generated/cli-workbench"),help="Optional existing anonymous workspace")
    p.add_argument("--model",help="Initially selected named model version")
    a=p.parse_args(argv)
    if a.model:
        from .catalog import split_ref
        split_ref(a.model)
    server=DashboardServer(a.port,a.catalog,a.workspace,a.model)
    print(f"Atlas dashboard: {server.origin}/",flush=True)
    print("Local browser only. Use Ctrl+C to stop after current operations finish.",flush=True)
    try:server.serve_forever()
    except KeyboardInterrupt:pass
    finally:server.server_close()
    return 0
