import tempfile
from pathlib import Path
import torch
import model
from weights32 import load_weights,export_weights
model.D,model.L,model.H=512,9,8
torch.set_num_threads(2)
torch.manual_seed(42)
source=Path('migration-source')
m=model.Atlas()
load_weights(m,source)
x=torch.randint(8192,(1,16))
opt=torch.optim.AdamW(m.parameters(),lr=1e-4)
def step(m,opt):
    opt.zero_grad()
    loss=torch.nn.functional.cross_entropy(m(x[:,:-1]).flatten(0,1),x[:,1:].flatten())
    loss.backward()
    opt.step()
    return loss.detach()
step(m,opt)
with tempfile.TemporaryDirectory() as d:
    p=Path(d)
    torch.save({'model':m.state_dict(),'optimizer':opt.state_dict(),'rng':torch.get_rng_state()},p/'resume.pt')
    expected=step(m,opt)
    n=model.Atlas()
    o=torch.optim.AdamW(n.parameters(),lr=1e-4)
    state=torch.load(p/'resume.pt',weights_only=True)
    n.load_state_dict(state['model']); o.load_state_dict(state['optimizer']); torch.set_rng_state(state['rng'])
    torch.testing.assert_close(step(n,o),expected,rtol=0,atol=0)
    for a,b in zip(m.parameters(),n.parameters()): torch.testing.assert_close(a,b,rtol=0,atol=0)
    export_weights(n,p/'export',source)
    restored=model.Atlas(); load_weights(restored,p/'export')
    for a,b in zip(n.parameters(),restored.parameters()): torch.testing.assert_close(a,b,rtol=0,atol=0)
print('32M optimizer resume and SafeTensors roundtrip PASS')
