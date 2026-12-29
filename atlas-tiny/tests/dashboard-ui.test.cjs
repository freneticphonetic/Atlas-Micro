/* DOM-contract validation against the live Python HTTP adapter; not visual browser QA. */
"use strict";
const assert=require("node:assert/strict"),fs=require("node:fs"),os=require("node:os"),path=require("node:path"),vm=require("node:vm"),{spawn}=require("node:child_process");
const root=path.resolve(__dirname,".."),tmp=fs.mkdtempSync(path.join(os.tmpdir(),"atlas-dashboard-ui-"));
const proc=spawn(process.env.PYTHON||"python3",[path.join(root,"scripts/dashboard.py"),"--port","0","--catalog",path.join(tmp,"catalog"),"--workspace",path.join(tmp,"workspace")],{cwd:root,stdio:["ignore","pipe","inherit"]});
const pause=ms=>new Promise(resolve=>setTimeout(resolve,ms));
let origin;
proc.stdout.on("data",d=>{origin ||= d.toString().match(/http:\/\/127\.0\.0\.1:\d+/)?.[0]});
class El{
 constructor(tag,attrs={}){this.tag=tag;this.attrs=attrs;this.id=attrs.id||"";this.className=attrs.class||"";this.children=[];this.listeners={};this._value=attrs.value;this._text="";this.disabled="disabled" in attrs;this.checked="checked" in attrs;this.dataset={page:attrs["data-page"],goto:attrs["data-goto"]};this.type=attrs.type;this.content=attrs.content;
 this.classList={toggle:(c,b)=>{const set=new Set(this.className.split(/\s+/).filter(Boolean));if(b===undefined)b=!set.has(c);b?set.add(c):set.delete(c);this.className=[...set].join(" ");return b},remove:c=>this.classList.toggle(c,false),contains:c=>this.className.split(/\s+/).includes(c)};}
 append(...e){this.children.push(...e)}
 replaceChildren(...e){this.children=e;this._text="";if(this.tag==="select")this._value=undefined}
 set textContent(t){this.children=[];this._text=String(t)}
 get textContent(){return this._text+this.children.map(x=>x.textContent).join("")}
 get options(){return this.children.filter(e=>e.tag==="option")}
 get value(){if(this._value!==undefined)return this._value;if(this.tag==="select")return this.options[0]?.value??"";return this.tag==="option"||this.tag==="textarea"?this._text:""}
 set value(v){this._value=String(v)}
 addEventListener(k,f){(this.listeners[k]??=[]).push(f)}
 fire(k,event={}){if(this.disabled)return;for(const f of this.listeners[k]||[])f({preventDefault(){},...event})}
 scrollIntoView(){}
 querySelectorAll(selector){let out=[];const selectors=selector.split(",");for(const ch of this.children){if(selectors.some(s=>s[0]==="."?ch.classList.contains(s.slice(1)):s[0]==="["?s.slice(1,-1) in ch.attrs:ch.tag===s))out.push(ch);out.push(...ch.querySelectorAll(selector))}return out}
 querySelector(s){return this.querySelectorAll(s)[0]||null}
}
function parse(html){
 const doc=new El("document"),stack=[doc],ids={};const voids=new Set(["meta","link","input","hr","br","img"]);
 for(const m of html.matchAll(/<!--[\s\S]*?-->|<![^>]*>|<\/?[\w-]+\b[^>]*>|[^<]+/g)){
  const t=m[0];if(t.startsWith("<!") )continue;
  if(t.startsWith("</")){let end=t.match(/^<\/([\w-]+)/)[1].toLowerCase();while(stack.length>1){if(stack.pop().tag===end)break}continue}
  if(!t.startsWith("<")){stack.at(-1)._text+=t;continue}
  const tag=t.match(/^<([\w-]+)/)[1].toLowerCase(),attrs={};
  for(const a of t.slice(tag.length+1,-1).matchAll(/([\w:-]+)(?:="([^"]*)")?/g))attrs[a[1]]=a[2]??"";
  const e=new El(tag,attrs);if(e.id)ids[e.id]=e;stack.at(-1).append(e);
  if(!voids.has(tag)&&!t.endsWith("/>")&&!["circle","path"].includes(tag))stack.push(e)
 }
 doc.getElementById=id=>{assert.ok(ids[id],"Missing element "+id);return ids[id]};
 const query=doc.querySelector.bind(doc);doc.querySelector=s=>s==='meta[name="atlas-token"]'?doc.querySelectorAll("meta").find(e=>e.attrs.name==="atlas-token"):query(s);
 doc.createElement=tag=>new El(tag);
 return {doc,ids};
}
async function main(){
 for(let i=0;!origin&&i<300;i++){if(proc.exitCode!==null)throw Error("Python server exited");await pause(20)}
 assert.ok(origin,"Server did not start");
 const html=await(await fetch(origin)).text(),js=await(await fetch(origin+"/app.js")).text();
 const {doc,ids}=parse(html);
 const context=vm.createContext({document:doc,window:{confirm:()=>true},console,fetch:(url,opts={})=>fetch(origin+url,{...opts,headers:{...opts.headers,Origin:origin}})});
 vm.runInContext(js,context);
 const get=expr=>vm.runInContext(expr,context);
 async function done(){for(let i=0;i<3000;i++){if(!get("state.busy")){assert.ok(!ids.notice.classList.contains("error"),ids.notice.textContent);return}await pause(10)}throw Error("Dashboard task timed out")}
 async function click(id){assert.equal(ids[id].disabled,false,id+" disabled");ids[id].fire("click");await done()}
 async function submit(id,mode=""){assert.equal(ids[id].querySelector("button").disabled,false,id+" disabled");ids[id].fire("submit",{submitter:{value:mode}});await done()}
 async function goto(page){const b=doc.querySelectorAll("[data-page]").find(e=>e.dataset.page===page);b.fire("click");await done()}
 async function selected(ref){ids.modelSelect.value=ref;ids.modelSelect.fire("change");await done()}
 await done();assert.equal(get("state.hasContext"),false);
 await click("initCatalog");assert.equal(get("state.model"),"atlas-tiny@fixture-v1");
 assert.equal(ids.correctForm.querySelector("button").disabled,true);
 await goto("inference");ids.prompt.value="Hello";await submit("inferForm");
 assert.equal(ids.inferResult.textContent,", let part of a browser experiment.");
 assert.match(ids.stepSummary.textContent,/Step 0/);
 assert.equal(ids.stepComponents.querySelectorAll("tr").length,33);
 await click("replayRun");assert.match(ids.replayResult.textContent,/"matches_text": true/);
 await goto("explorer");assert.match(ids.explorerMetrics.textContent,/8,832/);
 await submit("weightForm");assert.equal(ids.weightHeatmap.children.length,32);
 await submit("vocabForm");assert.match(ids.vocabResults.textContent,/138 matches/);
 await click("scanUnits");assert.equal(ids.scanResults.querySelectorAll("tr").length,33);
 await click("loadSnapshotCorpus");assert.match(ids.snapshotCorpus.textContent,/43 \/ 43/);
 await goto("models");ids.versionLabel.value="dashboard-ui";await submit("successorForm");
 assert.equal(get("state.model"),"atlas-tiny@dashboard-ui");
 await goto("data");await submit("tokenizeForm");await click("dataAudit");
 await goto("training");ids.correctPrompt.value="Hello";ids.correctDesired.value="there.\nworld.";ids.correctWeight.value="10";ids.correctSource.value="UI test";await submit("correctForm");
 await click("preflight");assert.match(ids.trainingResult.textContent,/"ready": true/);
 ids.trainName.value="ui-candidate";await submit("trainForm","retain");
 assert.equal(get("state.review.status"),"pending");
 assert.equal(get("state.status.pending_candidates"),1);
 assert.ok(get("state.review.candidate!==state.status.selected"));
 ids.ackRisk.checked=true;ids.ackRisk.fire("change");
 await click("acceptCandidate");assert.equal(get("state.status.pending_candidates"),0);
 await goto("inference");await submit("inferForm");assert.equal(ids.inferResult.textContent,"there.");
 await goto("explorer");
 const parent=get("state.history[0].id");ids.explorerRevision.value=parent;ids.explorerRevision.fire("change");await done();
 assert.equal(ids.scaleForm.querySelector("button").disabled,true,"Historical revisions cannot be scaled from Explorer");
 await goto("audit");await click("verifyWorkspace");await click("loadDrafts");assert.ok(ids.draftRows.children.length>0);
 await goto("console");ids.consoleCommand.value="status";await submit("consoleForm");assert.match(ids.consoleResult.textContent,/"parameters"/);
 await selected("atlas-tiny@fixture-v1");await goto("inference");await submit("inferForm");assert.equal(ids.inferResult.textContent,", let part of a browser experiment.");
 console.log("PASS dashboard DOM contract, live Python HTTP calls: sealed birth, inference reconstruction, Explorer, successor, draft, preflight, pending review, accept, historical inspection, audit, console, unchanged birth.");
}
main().catch(e=>{console.error(e);process.exitCode=1}).finally(()=>{proc.kill();fs.rmSync(tmp,{recursive:true,force:true})});
