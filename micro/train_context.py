"""Adapt only new positional rows; preserve all existing trained values."""
import hashlib,json,random,re,time,urllib.request,os
from pathlib import Path
import torch
from tokenizers import Tokenizer
import model
from weights32 import load_weights,export_weights
torch.set_num_threads(4)
torch.manual_seed(42)
rng=random.Random(42)
model.D,model.L,model.H,model.T=512,9,8,4096
source=Path('context-source')
out=Path('context-out');out.mkdir(exist_ok=True)
m=model.Atlas();load_weights(m,source)
tok=Tokenizer.from_file(str(source/'tokenizer.json'))
for p in m.parameters(): p.requires_grad_(False)
m.pos.weight.requires_grad_(True)
original=m.pos.weight[:256].detach().clone()
m.pos.weight.register_hook(lambda g: torch.cat((torch.zeros_like(g[:256]),g[256:]),0))
opt=torch.optim.AdamW([m.pos.weight],lr=0.001,weight_decay=0)
books={}
provenance=[]
for book in [1342,1400,76,174,805,1661,11,84,98,345,2701,4363]:
    url=f'https://www.gutenberg.org/cache/epub/{book}/pg{book}.txt'
    with urllib.request.urlopen(url,timeout=90) as f: raw=f.read(5000001)
    assert len(raw)<=5000000
    s=raw.decode('utf-8-sig')
    a=re.search(r'^\*\*\* START OF .*?\*\*\*\s*$',s,re.M)
    b=re.search(r'^\*\*\* END OF ',s,re.M)
    assert a and b and b.start()>a.end()
    ids=tok.encode(s[a.end():b.start()]).ids
    assert len(ids)>8192
    books[book]=ids
    provenance.append(dict(book=book,url=url,sha256=hashlib.sha256(raw).hexdigest(),tokens=len(ids),split='validation' if book in (84,345) else 'train'))
(out/'corpus.json').write_text(json.dumps(provenance,indent=2))
def batch(book,n,start):
    return torch.tensor([books[book][start:start+n+1]])
def loss(x):
    z=m(x[:,:-1])
    return torch.nn.functional.cross_entropy(z[:,256:].reshape(-1,8192),x[:,257:].reshape(-1))
def evaluate():
    m.eval()
    with torch.no_grad():
        return {str(n):sum(float(loss(batch(b,n,1024))) for b in (84,345))/2 for n in (512,1024,2048,4096)}
baseline=evaluate();print('baseline',baseline,flush=True)
history=[dict(step=0,nll=baseline)]
best=sum(baseline.values());best_step=0
best_pos=m.pos.weight.detach().clone()
start=time.monotonic()
for step in range(1,81):
    m.train()
    n=[512,1024,2048,4096][(step-1)%4]
    b=rng.choice([b for b in books if b not in (84,345)])
    x=batch(b,n,rng.randrange(len(books[b])-n))
    opt.zero_grad(set_to_none=True)
    v=loss(x);v.backward()
    torch.nn.utils.clip_grad_norm_([m.pos.weight],1.0);opt.step()
    assert torch.equal(original,m.pos.weight[:256])
    print('step',step,'length',n,'loss',float(v.detach()),flush=True)
    if step%8==0 or time.monotonic()-start>1500:
        metrics=evaluate();history.append(dict(step=step,nll=metrics))
        print('validation',history[-1],flush=True)
        if sum(metrics.values())<best and all(metrics[k]<=baseline[k]*1.02 for k in baseline):
            best=sum(metrics.values());best_step=step;best_pos=m.pos.weight.detach().clone()
        torch.save(dict(position=m.pos.weight.detach(),optimizer=opt.state_dict(),step=step,rng=rng.getstate(),torch_rng=torch.get_rng_state(),best_position=best_pos,best_step=best_step,history=history),out/'resume.pt')
        (out/'history.json').write_text(json.dumps(history,indent=2))
        if time.monotonic()-start>1500: break
assert best_step>0,'No improved eligible checkpoint; original retained'
with torch.no_grad(): m.pos.weight.copy_(best_pos)
reference=model.Atlas();load_weights(reference,source)
for k,v in m.state_dict().items():
    assert torch.equal(v[:256] if k=='pos.weight' else v,reference.state_dict()[k][:256] if k=='pos.weight' else reference.state_dict()[k]),k
report=json.loads((source/'report.json').read_text())
report.update(long_context_trained=True,adaptation_step=best_step,adaptation_history=history,adaptation_scope='new positional rows only')
(source/'report.json').write_text(json.dumps(report,indent=2))
dest=out/'model';export_weights(m,dest,source)
cfg=json.loads((dest/'config.json').read_text());cfg.update(max_position_embeddings=4096,parameters=34622464)
(dest/'config.json').write_text(json.dumps(cfg,indent=2))
(dest/'SHA256SUMS').write_text(''.join(hashlib.sha256(p.read_bytes()).hexdigest()+'  '+p.name+'\n' for p in sorted(dest.iterdir()) if p.is_file() and p.name!='SHA256SUMS'))
load_weights(reference,dest)
assert all(torch.equal(v,reference.state_dict()[k]) for k,v in m.state_dict().items())
print('selected',best_step,flush=True)
