"""Exercise the actual training checkpoint helpers without downloading corpora."""
import ast, hashlib, json, random, tempfile
from pathlib import Path
import torch
from model import Atlas,V

torch.set_num_threads(1)
torch.use_deterministic_algorithms(True)
source=Path(__file__).with_name('train.py')
tree=ast.parse(source.read_text())
helpers=ast.Module(body=[n for n in tree.body if isinstance(n,ast.FunctionDef) and n.name in ('save_resume','restore')],type_ignores=[])
assert len(helpers.body)==2

def initialize():
    random.seed(42); torch.manual_seed(42)
    m=Atlas()
    for module in m.modules():
        if isinstance(module,(torch.nn.Embedding,torch.nn.Linear)):
            torch.nn.init.normal_(module.weight,mean=0.,std=.02)
    return m,torch.optim.AdamW(m.parameters(),lr=.001)

def step(m,opt,i):
    if i==3:
        opt=torch.optim.AdamW(m.parameters(),lr=.0001)
    x=torch.randint(0,V,(2,8+random.randrange(4)))
    y=x[:,1:].clone()
    if i>=3 and i%2: y[:,:3]=-100
    loss=torch.nn.functional.cross_entropy(m(x[:,:-1]).flatten(0,1),y.flatten())
    opt.zero_grad(set_to_none=True); loss.backward()
    torch.nn.utils.clip_grad_norm_(m.parameters(),1.)
    opt.step()
    return opt,float(loss.detach())

def equal(a,b):
    if isinstance(a,torch.Tensor): return isinstance(b,torch.Tensor) and torch.equal(a,b)
    if isinstance(a,dict): return a.keys()==b.keys() and all(equal(a[k],b[k]) for k in a)
    if isinstance(a,(tuple,list)): return len(a)==len(b) and all(equal(x,y) for x,y in zip(a,b))
    return a==b

def snapshot(m,opt,losses):
    return dict(model={k:v.clone() for k,v in m.state_dict().items()},optimizer=opt.state_dict(),python=random.getstate(),torch=torch.get_rng_state(),losses=losses)

def run(split,root):
    m,opt=initialize()
    losses=[]
    for i in range(6):
        opt,loss=step(m,opt,i); losses.append(loss)
        if i+1==split:
            env=dict(torch=torch,random=random,m=m,fingerprint=lambda:{'test_fingerprint':'fixed'})
            exec(compile(helpers,str(source),'exec'),env)
            path=root/'resume.pt'
            env['save_resume'](path,'pretrain' if split<=3 else 'mixed',split,opt)
            m,opt=initialize()
            env['m']=m
            state=env['restore'](path,opt)
            assert state['step']==split
            assert state['stage']==('pretrain' if split<=3 else 'mixed')
            env['fingerprint']=lambda:{'test_fingerprint':'changed'}
            try: env['restore'](path,opt)
            except RuntimeError as e: assert 'Incompatible resume' in str(e)
            else: raise AssertionError('Incompatible checkpoint accepted')
    return snapshot(m,opt,losses)

with tempfile.TemporaryDirectory() as tmp:
    root=Path(tmp)
    baseline=run(0,root)
    results=[]
    for split in (2,3,4):
        resumed=run(split,root)
        checks={k:equal(v,resumed[k]) for k,v in baseline.items()}
        results.append({'split':split,'checks':checks})
        assert all(checks.values()),checks
    report={'parameters':sum(v.numel() for v in baseline['model'].values()),'steps':6,'results':results,'losses':baseline['losses'],'scope':'Actual checkpoint helper functions; synthetic batches; not full train.py orchestration'}
    print(json.dumps(report,indent=2))
    Path('resume-test.json').write_text(json.dumps(report,indent=2))
