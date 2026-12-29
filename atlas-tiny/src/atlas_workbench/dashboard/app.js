"use strict";
const $=id=>document.getElementById(id);
const token=document.querySelector('meta[name="atlas-token"]').content;
const state={boot:null,models:[],model:null,hasContext:false,status:null,history:[],view:"overview",busy:false,run:null,step:0,review:null,editing:null,snapshot:null};
const val=id=>$(id).value, checked=id=>$(id).checked;
const short=id=>String(id||"").slice(0,12);
const number=n=>n==null?"—":Number(n).toLocaleString("en-US",{maximumFractionDigits:4});
const percent=n=>n==null?"—":(100*n).toFixed(2)+"%";
const fmt=n=>n==null?"—":Number(n).toPrecision(5);
function node(tag,text,cls){const e=document.createElement(tag);if(text!==undefined)e.textContent=String(text);if(cls)e.className=cls;return e}
function replace(id,...elements){$(id).replaceChildren(...elements)}
function output(id,result){$(id).textContent=typeof result==="string"?result:JSON.stringify(result,null,2);$(id).classList.remove("hidden")}
function show(id,on){$(id).classList.toggle("hidden",!on)}
function badge(text,cls=""){return node("span",text,"pill "+cls)}
function action(text,handler,cls=""){const b=node("button",text,cls);b.type="button";b.addEventListener("click",handler);return b}
function metrics(id,rows){replace(id,...rows.map(([label,value])=>{const box=node("div",undefined,"metric");box.append(node("small",label),node("strong",value));return box}))}
function kv(rows){const dl=node("dl",undefined,"kv");for(const [k,v] of rows)dl.append(node("dt",k),node("dd",v==null?"—":String(v)));return dl}
function empty(id,msg){replace(id,node("p",msg,"muted"))}
function card(title,detail,content,actions=[],pill=null){
  const c=node("div",undefined,"rowitem"),top=node("div",undefined,"rowtop");top.append(node("strong",title));if(pill)top.append(pill);c.append(top);
  if(detail)c.append(node("div",detail,"detail"));if(content!==undefined&&content!==null)c.append(node("div",content,"content"));
  if(actions.length){const a=node("div",undefined,"actions");a.append(...actions);c.append(a)}return c;
}
function table(headers,rows){const wrapper=node("div",undefined,"scroll-x"),t=node("table"),head=node("thead"),tr=node("tr");tr.append(...headers.map(x=>node("th",x)));head.append(tr);const body=node("tbody");for(const row of rows){const r=node("tr");r.append(...row.map(x=>node("td",x)));body.append(r)}t.append(head,body);wrapper.append(t);return wrapper}
function notice(msg,error=false){$("notice").textContent=String(msg);$("notice").className="notice"+(error?" error":"");}
function clearNotice(){show("notice",false)}
async function fetchJSON(path,body){
  let response;
  try{response=await fetch(path,{method:body?"POST":"GET",headers:{"X-Atlas-Token":token,...(body?{"Content-Type":"application/json"}:{})},...(body?{body:JSON.stringify(body)}:{})})}
  catch(e){throw new Error("Dashboard connection lost. If a command was running, inspect its journal before retrying. "+e.message)}
  const r=await response.json();if(!response.ok||!r.ok)throw new Error(r.error||("HTTP "+response.status));return r.result;
}
const api=(args,model=state.model)=>fetchJSON("/api/command",{args,model});
const command=text=>fetchJSON("/api/command",{command:text,model:state.model});
const argsRev=(id)=>val(id)?["--revision",val(id)]:[];
const ctext=()=>state.model||"anonymous workspace";
function requireContext(){if(!state.hasContext)throw new Error("Initialize or select a model first.")}
function confirmAction(message){return window.confirm(message+"\n\nActive context: "+ctext())}
const editForms=["configForm","dataForm","importForm","editDataForm","correctForm","trainForm","scaleForm","consolidateForm","probeForm","sealForm"];
function policy(){
  const canEdit=state.hasContext&&!!state.status&&!state.status.sealed_release;
  for(const id of editForms)for(const e of $(id).querySelectorAll("button,input,select,textarea"))e.disabled=!canEdit;
  const activeSnapshot=canEdit&&(!val("explorerRevision")||val("explorerRevision")===state.status.selected);
  for(const id of ["scaleForm","consolidateForm"])for(const e of $(id).querySelectorAll("button,input,select,textarea"))e.disabled=!activeSnapshot;
  for(const id of ["inferForm","weightForm","vocabForm","tokenizeForm","evaluateForm","compareForm","auditForm"])for(const e of $(id).querySelectorAll("button,input,select,textarea"))e.disabled=!state.hasContext;
  for(const id of ["initCatalog","modelsInitCatalog"])$(id).disabled=!!state.boot?.catalog_exists;
  $("initWorkspace").disabled=!!state.boot?.workspace_exists;
  $("freshForm").querySelector("button").disabled=!state.boot?.catalog_exists;
  for(const id of ["resetDraft"])$(id).disabled=!canEdit;
  $("preflight").disabled=!state.hasContext; // inspection even on sealed models
  $("acceptCandidate").disabled=!(canEdit&&state.review&&state.review.status==="pending"&&state.review.applicable&&!(state.review.failed_probes||[]).length&&(!state.review.requires_acknowledgement||checked("ackRisk")));
  $("rejectCandidate").disabled=!(canEdit&&state.review&&state.review.status==="pending");
  for(const id of ["replayRun","openStep","inspectStep"])$(id).disabled=!state.run;
  $("successorForm").querySelector("button").disabled=!(state.status&&state.status.sealed_release&&state.model);
  $("forkForm").querySelector("button").disabled=!state.hasContext;
  $("exportForm").querySelector("button").disabled=!state.hasContext;
}
async function task(label,fn){
  if(state.busy)return;
  state.busy=true;clearNotice();show("busy",true);$("busyText").textContent=label;
  const controls=Array.from(document.querySelectorAll("button,input,select,textarea")),pre=controls.map(e=>e.disabled);
  controls.forEach(e=>e.disabled=true);
  try{await fn()}
  catch(e){notice(e.message||String(e),true)}
  finally{state.busy=false;show("busy",false);controls.forEach((e,i)=>e.disabled=pre[i]);policy()}
}
function on(id,fn){$(id).addEventListener("click",()=>task(id.replace(/([A-Z])/g," $1"),fn))}
function form(id,label,fn){$(id).addEventListener("submit",e=>{e.preventDefault();const submit=e.submitter?.value||"";task(label,()=>fn(submit))})}
function showPage(page){state.view=page;document.querySelectorAll(".page").forEach(p=>p.classList.toggle("hidden",p.id!==page));document.querySelectorAll("[data-page]").forEach(b=>b.classList.toggle("active",b.dataset.page===page));}
async function navigate(page){
  showPage(page);if(!state.hasContext)return;
  if(page==="inference")await loadRuns();
  if(page==="explorer")await loadSnapshot();
  if(page==="data")await loadData();
  if(page==="training"){await loadHistory();await loadProbes()}
  if(page==="audit")await loadAudit();
}
function setSelect(id,options,preferred="",defaultOption="Selected checkpoint"){
  const sel=$(id);const old=preferred||sel.value;sel.replaceChildren();
  if(defaultOption!==null){const opt=node("option",defaultOption);opt.value="";sel.append(opt)}
  for(const [value,label] of options){const opt=node("option",label);opt.value=value;sel.append(opt)}
  if(Array.from(sel.options).some(o=>o.value===old))sel.value=old;
}
function clearContext(){
  state.status=null;state.history=[];state.run=null;state.step=0;state.review=null;state.snapshot=null;state.editing=null;
  for(const id of ["overviewMetrics","overviewCheckpoint","recentRuns","runHistory","initialProbs","traceSteps","runMeta","stepMetrics","stepPredictions","stepComponents","explorerMetrics","tensorGeometry","weightHeatmap","vocabResults","scanResults","snapshotCorpus","tokenizeResult","dataRows","revisionRows","reviewMetrics","probeRows","draftRows","auditRows"])replace(id);
  for(const id of ["stepRaw","weightRaw","snapshotRaw","scaleResult","consolResult","tokenizeRaw","dataAuditResult","trainingResult","reviewResult","probeResults","evalResult","verifyResult","draftResult","replayResult","consoleResult"])output(id,"—");
  $("inferResult").textContent="No inference run selected.";
  $("stepSummary").textContent="Select a recorded token to reconstruct the forward computation.";
  $("reviewSummary").textContent="Select a pending revision to review its measured impact.";
  $("ackRisk").checked=false;show("editDataForm",false);
  for(const id of ["inferRevision","explorerRevision","evalRevision","compareLeft","compareRight"])setSelect(id,[],"");
}
async function refreshCatalog(select=null){
  state.boot=await fetchJSON("/api/bootstrap");$("appVersion").textContent="v"+state.boot.version+" · Same CLI backend";
  state.models=state.boot.catalog_exists?(await api(["model-list"],null)).versions:[];
  show("modelsEmpty",!state.boot.catalog_exists);
  const options=state.models.map(m=>[m.ref,m.ref+" · "+m.state]);
  if(state.boot.workspace_exists)options.push(["__anonymous__","Anonymous development workspace"]);
  let wanted=select||(state.hasContext?(state.model||"__anonymous__"):state.boot.initial_model)||"atlas-tiny@fixture-v1";
  if(!options.some(([v])=>v===wanted))wanted=options.length?options[0][0]:"";
  setSelect("modelSelect",options,wanted,options.length?null:"No model selected");
  const next=wanted==="__anonymous__"?null:wanted||null;
  const changed=next!==state.model||state.hasContext!==!!wanted;
  state.model=next;state.hasContext=!!wanted;if(changed)clearContext();
  renderModelCards();
  await refreshContext();
  const items=state.boot.commands.map(c=>card(c.command,c.description,null,[action("Use in console",()=>{$("consoleCommand").value=c.command+" --help";showPage("console");})]));
  replace("commandList",...items);
}
function renderModelCards(){
  replace("modelCards",...state.models.map(m=>{
    const d=node("div",undefined,"model-card"+(m.ref===state.model?" selected":""));
    d.append(badge(m.state,m.state==="sealed"?"good":"info"),node("h3",m.ref),node("p","Revision "+short(m.selected)+" · "+(m.source.source_model||m.source.kind),"muted mono"));
    const a=node("div",undefined,"actions");a.append(action(m.ref===state.model?"Selected":"Select model",()=>task("Select "+m.ref,async()=>{await selectModel(m.ref)})));d.append(a);return d;
  }));
}
async function selectModel(model){
  state.model=model==="__anonymous__"?null:model;
  state.hasContext=!!model;clearContext();$("modelSelect").value=model;renderModelCards();await refreshContext();
  await navigate(state.view);
}
async function refreshContext(){
  show("emptyOverview",!state.hasContext);show("overviewContent",state.hasContext);
  if(!state.hasContext){$("modelState").textContent="No model";policy();return}
  invalidateReview();state.status=await api(["status"]);renderStatus();
  await loadHistory();
  await loadOverviewRuns();
  policy();
}
function invalidateReview(){state.review=null;$("ackRisk").checked=false;$("reviewSummary").textContent="Review a candidate again before accepting or rejecting.";replace("reviewMetrics");}
function renderStatus(){
  const s=state.status,c=s.config,d=s.draft_config;
  $("modelState").textContent=s.sealed_release?"Sealed version":s.model_identity?"Development":"Anonymous";
  $("modelState").className="pill "+(s.sealed_release?"good":"info");
  $("overviewSeal").textContent=s.sealed_release?"Read-only checkpoint":"Development";$("overviewSeal").className="pill "+(s.sealed_release?"good":"info");
  metrics("overviewMetrics",[["Parameters",number(s.parameters)],["Vocabulary",number(s.vocab_size)],["Rank",number(c.rank)],["Recorded runs",number(s.recorded_runs)],["Pending candidates",number(s.pending_candidates)],["Protected probes",number(s.protected_probes)],["Train examples",number(s.draft_examples.train)],["Draft",s.draft_dirty?"Changed":"Clean"]]);
  replace("overviewCheckpoint",kv([["Model",ctext()],["Checkpoint",s.name],["Revision",s.selected],["Parent",s.parent||"Root"],["Architecture",c.architecture],["Tokenizer",c.tokenizer+" · "+c.normalization],["Temperature",c.temperature]]));
  $("networkEmbed").textContent=s.vocab_size+" × "+c.rank;$("networkProjection").textContent=c.rank+" × "+s.vocab_size;
  $("draftPill").textContent=s.draft_dirty?"Staged changes":"Clean draft";$("draftPill").className="pill "+(s.draft_dirty?"pending":"good");
  for(const [id,key] of [["cfgRank","rank"],["cfgSmoothing","smoothing"],["cfgTemp","temperature"],["cfgTokenizer","tokenizer"],["cfgNormalization","normalization"],["cfgVocab","vocab_policy"]])$(id).value=d[key];
}
async function refreshStatus(){requireContext();invalidateReview();state.status=await api(["status"]);renderStatus();policy()}
async function loadHistory(){
  requireContext();state.history=await api(["history"]);
  const sorted=[...state.history].reverse();
  const options=sorted.map(x=>[x.id,x.name+" · "+x.review_status+" · "+short(x.id)]);
  for(const id of ["inferRevision","explorerRevision","evalRevision"])setSelect(id,options);
  setSelect("compareLeft",options,state.history[0]?.id||"",null);setSelect("compareRight",options,state.status.selected,null);
  replace("revisionRows",...sorted.map(x=>{
    const selected=x.id===state.status.selected;
    const actions=[action("Inspect",()=>task("Inspect revision",async()=>{showPage("explorer");$("explorerRevision").value=x.id;await loadSnapshot()})),
      action("Review",()=>task("Review candidate",()=>reviewCandidate(x.id)))];
    if(!selected&&x.review_status==="accepted"&&!state.status.sealed_release)actions.push(action("Checkout",()=>task("Checkout",async()=>{
      if(!confirmAction("Checkout this accepted revision? Staged changes must first be resolved."))return;
      await api(["checkout",x.id]);await refreshContext();notice("Accepted revision selected.")
    })));
    return card(x.name+(selected?" · CURRENT":""),short(x.id)+" | "+x.operation+" | "+x.vocab_size+" tokens · rank "+x.rank,null,actions,badge(x.review_status,x.review_status==="accepted"?"good":x.review_status==="pending"?"pending":"rejected"))
  }));
}
function runCards(list,overview=false){
  return list.map(r=>card(r.prompt||"(empty prompt)",short(r.id)+" | "+short(r.revision)+" | Seed "+r.seed+" · "+r.steps+" steps",r.text||"(immediate end)",[action("Inspect run",()=>task("Load recorded run",async()=>{showPage("inference");await selectRun(r.id)}))]));
}
async function loadOverviewRuns(){const r=await api(["runs","--limit","4"]);replace("recentRuns",...runCards(r.runs,true));if(!r.runs.length)empty("recentRuns","No recorded inference runs.")}
async function loadRuns(){requireContext();const r=await api(["runs","--limit","60"]);replace("runHistory",...runCards(r.runs));if(!r.runs.length)empty("runHistory","No recorded inference runs.")}
function probs(id,rows){
  const outputRows=rows.map(r=>{const box=node("div",undefined,"prob"),p=node("progress");p.max=1;p.value=r.probability;box.append(node("b",r.token),p,node("span",percent(r.probability)));return box});replace(id,...outputRows);if(!rows.length)empty(id,"No probability results.")
}
function renderRun(record){
  state.run=record;state.step=0;
  $("inferResult").textContent=record.result.text||"(immediate end token)";
  $("runMeta").textContent="Run "+short(record.id)+" · Revision "+short(record.revision)+" · Seed "+record.seed+" · "+record.result.stop_reason;
  replace("traceSteps",...record.result.trace.map((r,i)=>action(i+" · "+r.output,()=>task("Inspect recorded step "+i,async()=>{state.step=i;await inspectStep()}),i===0?"selected":"")));
  empty("initialProbs","Inspect step zero to view its reconstructed distribution.");
  policy();
}
async function selectRun(id){
  const r=await api(["run-show",id]);renderRun(r);await inspectStep();
}
async function inspectStep(){
  if(!state.run)throw new Error("Select a recorded run first");
  const a=["run-step",state.run.id,String(state.step)];
  if(checked("allPredictions"))a.push("--all");if(val("ablateUnit")!=="")a.push("--ablate",val("ablateUnit"));
  const r=await api(a);
  $("stepSummary").textContent="Step "+state.step+": "+r.observed.input+" → "+r.observed.output+" · Revision "+short(r.revision);
  metrics("stepMetrics",[["Observed probability",percent(r.observed.probability)],["Chosen logit",fmt(r.observed.chosen_logit)],["Reconstruction",r.reconstructed.matches_record?"MATCH":"DIFFERS"],["Random draw",fmt(r.observed.random_draw)],["Components",r.components.length],["Ablation TV",r.counterfactual_ablation?percent(r.counterfactual_ablation.distribution_tv):"—"]]);
  probs("stepPredictions",r.predictions);
  if(state.step===0)probs("initialProbs",r.predictions.slice(0,12));
  replace("stepComponents",table(["Unit","Activation","Projection","Contribution"],r.components.map(x=>[x.unit,fmt(x.embedding_activation),fmt(x.projection_weight),fmt(x.chosen_logit_contribution)])));
  output("stepRaw",r);
  [...$("traceSteps").children].forEach((b,i)=>b.classList.toggle("selected",i===state.step));
}
async function loadSnapshot(){
  requireContext();const r=await api(["snapshot-info",...argsRev("explorerRevision")]);state.snapshot=r;
  metrics("explorerMetrics",[["Parameters",number(r.parameters)],["Vocabulary",number(r.vocab_size)],["Rank",r.config.rank],["Tensor payload",number(r.tensor_bytes)+" B"]]);
  replace("tensorGeometry",kv(r.tensors.map(t=>[t.name,t.shape.join(" × ")+" · "+number(t.bytes)+" B"])));
  output("snapshotRaw",r);
  replace("weightHeatmap");output("weightRaw","Choose tensor and row.");replace("vocabResults");replace("scanResults");replace("snapshotCorpus");
}
function dataCard(r,edit=false){
  const actions=[];
  if(edit&&!state.status.sealed_release){
    actions.push(action("Edit",()=>{state.editing=r.id;$("editDataId").textContent=r.id;for(const [id,k] of [["editText","text"],["editPrompt","prompt"],["editSource","source"],["editWeight","weight"],["editSplit","split"]])$(id).value=r[k];show("editDataForm",true);$("editDataForm").scrollIntoView({block:"nearest"})}));
    actions.push(action("Remove",()=>task("Remove draft example",async()=>{if(!confirmAction("Remove this example from the draft? The journal preserves its prior state."))return;await api(["data-remove",r.id]);await refreshStatus();await loadData();notice("Draft example removed.")}),"danger"));
  }
  return card(r.kind+" · "+r.split+" · weight "+r.weight,r.id+" | "+r.source,(r.prompt?r.prompt+" → ":"")+r.text,actions);
}
async function loadData(){requireContext();const a=["data-list","--limit",val("dataLimit")];if(val("filterSplit"))a.push("--split",val("filterSplit"));const r=await api(a);replace("dataRows",node("p","Showing "+r.examples.length+" of "+r.total,"muted"),...r.examples.map(x=>dataCard(x,true)))}
async function reviewCandidate(id){
  const r=await api(["review",id]);state.review=r;$("ackRisk").checked=false;
  $("reviewSummary").textContent=r.status+" · "+short(r.candidate)+" · "+(r.applicable?"Matches staged inputs and parent":"Not applicable to current draft/parent");
  const d=r.regression;
  metrics("reviewMetrics",[["Worst distribution change",percent(d?.max_tv)],["Mean change",percent(d?.mean_tv)],["Failed protected probes",number((r.failed_probes||[]).length)]]);
  output("reviewResult",r);policy();
}
async function loadProbes(){
  const r=await api(["probe-list"]);replace("probeRows",...r.probes.map(p=>card(p.label,p.id+" | Seed "+p.seed,p.prompt+" → "+p.expected.join(" OR "),state.status.sealed_release?[]:[action("Remove probe",()=>task("Remove protected probe",async()=>{if(!confirmAction("Remove this protected test from the active version? Previous evidence is preserved."))return;await api(["probe-remove",p.id]);state.review=null;await refreshStatus();await loadProbes();notice("Protected probe removed.")}),"danger")])));
  if(!r.probes.length)empty("probeRows","No protected probes yet.")
}
async function loadAudit(){
  requireContext();const a=["audit","--limit",val("auditLimit")];if(val("auditCommand"))a.push("--command",val("auditCommand"));const r=await api(a);
  replace("auditRows",...r.events.map(e=>{
    const detail=node("details"),sum=node("summary","Full event"),pre=node("pre",JSON.stringify(e,null,2),"output");detail.append(sum,pre);
    const ca=card("#"+e.seq+" · "+(e.command||"journal")+" · "+e.phase,e.time,e.error||"",[],badge(e.phase,e.phase==="success"?"good":e.phase==="error"?"rejected":"info"));ca.append(detail);return ca
  }));
}
async function loadDrafts(){
  const r=await api(["draft-history","--limit","50"]);
  replace("draftRows",...r.snapshots.map(s=>card(short(s.id),s.examples+" examples · "+s.config.tokenizer+" · "+s.probes+" probes","Base "+short(s.base_revision),[
    action("Inspect",()=>task("Inspect recovery snapshot",async()=>output("draftResult",await api(["draft-show",s.id])))),
    ...(!state.status.sealed_release?[action("Restore",()=>task("Restore draft",async()=>{if(!confirmAction("Restore this historical draft against its matching base checkpoint?"))return;const a=["draft-restore",s.id];if(checked("restoreProbes"))a.push("--restore-probes");output("draftResult",await api(a));await refreshStatus();notice("Draft restored.")}),"warn")]:[])
  ])));
}
async function initCatalog(){if(!confirmAction("Initialize a new catalog containing the historical sealed Atlas Tiny?"))return;const r=await api(["catalog-init"],null);await refreshCatalog(r.ref);notice("Historical Atlas Tiny registered and selected.")}
document.querySelectorAll("[data-page],[data-goto]").forEach(b=>b.addEventListener("click",()=>task("Open section",()=>navigate(b.dataset.page||b.dataset.goto))));
$("modelSelect").addEventListener("change",()=>task("Select model",()=>selectModel(val("modelSelect"))));
$("explorerRevision").addEventListener("change",()=>task("Inspect checkpoint",loadSnapshot));
$("ackRisk").addEventListener("change",policy);
on("refresh",async()=>{await refreshCatalog();await navigate(state.view);notice("Context refreshed.")});
on("initCatalog",initCatalog);on("modelsInitCatalog",initCatalog);
on("initWorkspace",async()=>{if(!confirmAction("Initialize a new anonymous development workspace from the birth checkpoint?"))return;await api(["init"],null);await refreshCatalog("__anonymous__");notice("Anonymous workspace initialized.")});
on("reloadModels",()=>refreshCatalog());on("overviewRuns",loadOverviewRuns);
form("successorForm","Create successor",async()=>{requireContext();if(!confirmAction("Create a new successor without changing the selected sealed version?"))return;const r=await api(["model-version",val("versionLabel")]);await refreshCatalog(r.ref);notice("Created "+r.ref+"; predecessor unchanged.")});
form("forkForm","Create fork",async()=>{requireContext();if(!confirmAction("Create a distinct model identity from the selected accepted checkpoint?"))return;const r=await api(["model-fork",val("forkName"),val("forkVersion")]);await refreshCatalog(r.ref);notice("Created independent fork "+r.ref)});
form("freshForm","Train new model",async()=>{if(!confirmAction("Train an independent model using this local corpus?"))return;const r=await api(["model-create",val("freshName"),val("freshVersion"),"--corpus",val("freshCorpus"),"--source",val("freshSource"),"--rank",val("freshRank"),"--tokenizer",val("freshTokenizer"),"--normalization",val("freshNormalization")],null);await refreshCatalog(r.ref);notice("Created fresh model "+r.ref)});
form("sealForm","Seal model",async()=>{if(!confirmAction("Seal this version permanently in the workbench? Further development requires a successor or fork."))return;await api(["model-seal","--note",val("sealNote")]);await refreshCatalog();notice("Version sealed. Existing checkpoint remains unchanged.")});
form("exportForm","Export checkpoint",async()=>{requireContext();if(!confirmAction("Export the selected accepted checkpoint to a new directory?"))return;const r=await api(["export",val("exportPath")]);output("catalogResult",r);notice("Export complete: "+r.directory)});
on("verifyCatalog",async()=>output("catalogResult",await api(["catalog-verify"],null)));
form("inferForm","Generate and record",async()=>{requireContext();const r=await api(["infer",val("prompt"),"--seed",val("seed"),"--tokens",val("budget"),"--trace",...argsRev("inferRevision")]);await selectRun(r.run_id);await loadRuns();await refreshStatus();notice("Inference recorded: "+short(r.run_id))});
on("loadRuns",loadRuns);on("replayRun",async()=>{if(state.run)output("replayResult",await api(["run-replay",state.run.id]))});
on("openStep",async()=>{await inspectStep();$("stepPanel").scrollIntoView({block:"start"})});on("inspectStep",inspectStep);
form("weightForm","Inspect weights",async()=>{const r=await api(["weights",val("tensor"),val("weightRow"),...argsRev("explorerRevision")]);replace("weightHeatmap",...r.values.map((x,i)=>{const e=node("div",fmt(x),"cell "+(x>0?"pos":x<0?"neg":"zero"));e.title="Column "+i+": "+x;return e}));output("weightRaw",r)});
form("vocabForm","Inspect vocabulary",async()=>{const r=await api(["vocab","--filter",val("vocabFilter"),"--limit","1024",...argsRev("explorerRevision")]);replace("vocabResults",node("p",r.matches+" matches / "+r.size+" tokens","muted"),...r.tokens.map(t=>node("span",t.id+" · "+t.token,"token")))});
on("scanUnits",async()=>{const r=await api(["scan",...argsRev("explorerRevision")]);replace("scanResults",table(["Unit","Mean TV","Max TV","Active states","Peak activation","Worst input"],r.units.map(x=>[x.unit,percent(x.mean_ablation_tv),percent(x.max_ablation_tv),x.active_states,fmt(x.activation_peak),x.worst_state])))});
on("loadSnapshotCorpus",async()=>{const r=await api(["snapshot-corpus","--limit","1000",...argsRev("explorerRevision")]);replace("snapshotCorpus",node("p",r.examples.length+" / "+r.total+" immutable examples","muted"),...r.examples.map(x=>dataCard(x)))});
form("scaleForm","Component experiment",async mode=>{const a=["scale",val("scaleUnit"),val("scaleFactor"),"--name",val("scaleName")];if(mode==="retain"){if(!confirmAction("Retain this component adjustment as a pending candidate?"))return;a.push("--commit")}output("scaleResult",await api(a));await refreshContext()});
form("consolidateForm","Consolidation experiment",async mode=>{const a=["consolidate","--min-rank",val("minRank"),"--tolerance",val("tolerance"),"--name",val("consolName")];if(mode==="retain"){if(!confirmAction("Retain a passing consolidation as a pending candidate?"))return;a.push("--commit")}output("consolResult",await api(a));await refreshContext()});
form("configForm","Stage configuration",async()=>{await api(["config","--rank",val("cfgRank"),"--smoothing",val("cfgSmoothing"),"--temperature",val("cfgTemp"),"--tokenizer",val("cfgTokenizer"),"--normalization",val("cfgNormalization"),"--vocab-policy",val("cfgVocab")]);await refreshStatus();notice("Configuration staged; current weights unchanged.")});
form("tokenizeForm","Inspect tokenizer",async()=>{const a=["tokenize"];if(checked("tokenizeDraft"))a.push("--draft");a.push("--",val("tokenizeText"));const r=await api(a);replace("tokenizeResult",...r.tokens.map(t=>node("span",t.id+" · "+t.text,"token"+(t.known?"":" unknown"))));output("tokenizeRaw",r)});
form("dataForm","Stage example",async()=>{await api(["data-add",val("dataText"),"--source",val("dataSource"),"--weight",val("dataWeight"),"--split",val("dataSplit")]);await refreshStatus();await loadData();notice("Example staged.")});
form("importForm","Import local corpus",async()=>{await api(["data-import",val("importPath"),"--source",val("importSource"),"--weight",val("importWeight"),"--split",val("importSplit")]);await refreshStatus();await loadData();notice("Local corpus staged.")});
on("loadData",loadData);on("dataAudit",async()=>output("dataAuditResult",await api(["data-audit"])));
form("editDataForm","Edit draft example",async()=>{const a=["data-edit",state.editing,"--text",val("editText"),"--prompt",val("editPrompt"),"--source",val("editSource"),"--weight",val("editWeight"),"--split",val("editSplit")];await api(a);show("editDataForm",false);await refreshStatus();await loadData();notice("Draft edit staged.")});
$("cancelEdit").addEventListener("click",()=>show("editDataForm",false));
form("correctForm","Stage correction examples",async()=>{const desired=val("correctDesired").split("\n").map(s=>s.trim()).filter(Boolean);if(!desired.length)throw new Error("Enter at least one continuation.");const a=["correct",val("correctPrompt"),"--source",val("correctSource"),"--weight",val("correctWeight")];for(const x of desired)a.push("--desired",x);await api(a);await refreshStatus();notice("Correction examples staged. No weights altered.")});
on("preflight",async()=>output("trainingResult",await api(["preflight"])));
form("trainForm","Train experimental candidate",async mode=>{const a=["train","--name",val("trainName")];if(mode==="preview")a.push("--preview");else if(!confirmAction("Train and retain a pending experimental candidate? It will not become selected."))return;const r=await api(a);output("trainingResult",r);await refreshContext();if(r.candidate){await reviewCandidate(r.candidate);notice("Pending candidate created. Inspect or review before acceptance.")}else notice("Preview complete; no retained candidate.")});
on("loadHistory",loadHistory);
on("acceptCandidate",async()=>{const r=state.review;if(!r||!confirmAction("Accept the reviewed candidate into this development version? The parent remains preserved."))return;const a=["accept",r.candidate];if(checked("ackRisk"))a.push("--ack-risk");const result=await api(a);output("reviewResult",result);state.review=null;await refreshContext();notice("Experimental candidate accepted.")});
on("rejectCandidate",async()=>{if(!state.review||!confirmAction("Reject this pending candidate? Its evidence will remain preserved."))return;const r=await api(["reject",state.review.candidate]);output("reviewResult",r);state.review=null;await refreshContext();notice("Candidate rejected; source remains selected.")});
form("probeForm","Add protected regression test",async()=>{const desired=val("probeExpected").split("\n").filter(s=>s.length);if(!desired.length)throw new Error("At least one expected output required.");const a=["probe-add",val("probePrompt"),"--label",val("probeLabel"),"--seed",val("probeSeed"),"--tokens",val("probeBudget")];for(const x of desired)a.push("--expected",x);await api(a);state.review=null;await refreshStatus();await loadProbes();notice("Protected probe added.")});
on("listProbes",loadProbes);on("runProbes",async()=>output("probeResults",await api(["probe-run"])));
form("evaluateForm","Evaluate revision",async()=>output("evalResult",await api(["evaluate","--split",val("evalSplit"),...argsRev("evalRevision")])));
form("compareForm","Compare revisions",async()=>{const a=["compare",val("compareLeft"),val("compareRight")];if(val("comparePrompt"))a.push("--prompt",val("comparePrompt"));output("evalResult",await api(a))});
on("verifyWorkspace",async()=>{output("verifyResult",await api(["verify"]));notice("Workspace integrity verified.")});
on("recoverWorkspace",async()=>{if(confirmAction("Acknowledge and reconcile interrupted operations after verification? No operation is resumed."))output("verifyResult",await api(["recover","--ack-interruption"]))});
on("loadDrafts",loadDrafts);
on("resetDraft",async()=>{if(!confirmAction("Reset staged inputs to the selected checkpoint? Historical drafts remain recoverable."))return;await api(["reset-draft"]);await refreshStatus();await loadDrafts();notice("Draft reset.")});
form("auditForm","Read journal",loadAudit);
form("consoleForm","Execute CLI command",async()=>{const input=val("consoleCommand").trim();if(!input)throw new Error("Enter a workbench command.");const result=await command(input);await refreshCatalog();output("consoleResult",result);notice("CLI command complete.")});
task("Connect to local Python workbench",()=>refreshCatalog());
