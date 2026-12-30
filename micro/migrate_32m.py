"""Isolated function-preserving widening; never publishes production weights."""
import argparse, hashlib, json
from pathlib import Path
import torch
from safetensors.torch import save_file, load_file
import model as architecture

def widen(old, new):
    s=old.state_dict()
    t=new.state_dict()
    for name,w in s.items():
        if name in ('emb.weight','pos.weight'):
            v=w.repeat(1,2)
        elif name.startswith('norm.'):
            v=w.repeat(2)*0.5
        elif '.n1.' in name or '.n2.' in name:
            v=w.repeat(2)
        elif name.endswith('qkv.weight'):
            v=w.reshape(3,256,256).repeat(1,2,2).reshape(1536,512)*0.5
        else:
            assert w.ndim==2,name
            v=w.repeat(2,2)*0.5
        assert v.shape==t[name].shape,name
        t[name]=v
    for i in (7,8):
        for suffix in ('o.weight','down.weight'):
            t[f'blocks.{i}.{suffix}'].zero_()
    new.load_state_dict(t,strict=True)

def main():
    p=argparse.ArgumentParser()
    p.add_argument('--source',type=Path)
    a=p.parse_args()
    torch.manual_seed(42)
    torch.set_num_threads(2)
    old=architecture.Atlas().eval()
    out=Path('migration-out'); out.mkdir(exist_ok=True)
    report={'source':'synthetic','scope':'forward parity, gradient and serialization; not training retention'}
    if a.source:
        from tokenizers import Tokenizer
        checkpoint=a.source/'checkpoint.pt'
        tokenizer=a.source/'tokenizer.json'
        old.load_state_dict(torch.load(checkpoint,map_location='cpu',weights_only=True),strict=True)
        tok=Tokenizer.from_file(str(tokenizer))
        assert tok.get_vocab_size()==8192
        report.update(source='trained',checkpoint_sha256=hashlib.sha256(checkpoint.read_bytes()).hexdigest(),tokenizer_sha256=hashlib.sha256(tokenizer.read_bytes()).hexdigest())
        (out/'tokenizer.json').write_bytes(tokenizer.read_bytes())
    architecture.D,architecture.L,architecture.H=512,9,8
    new=architecture.Atlas().eval()
    widen(old,new)
    assert sum(p.numel() for p in new.parameters())==32656384
    assert all(torch.isfinite(p).all() for p in new.parameters())
    # Block.forward uses global H; switch for the old forward.
    batches=[torch.randint(8192,(1,n)) for n in (1,8,64,256)]
    if a.source:
        batches += [torch.tensor([tok.encode(s).ids[:256]]) for s in ('User: Hello!\\nAtlas:','It was a bright cold day in April.','The piano is a musical instrument.')]
    errors=[]
    with torch.no_grad():
        for ids in batches:
            architecture.D,architecture.H=256,4
            x=old(ids)
            architecture.D,architecture.H=512,8
            y=new(ids)
            errors.append(float((x-y).abs().max()))
            torch.testing.assert_close(x,y,atol=2e-4,rtol=2e-4)
    report['max_logit_error']=max(errors)
    if a.source:
        comparisons=[]
        with torch.no_grad():
            for prompt in ('User: Hello!\nAtlas:', 'User: What is a piano?\nAtlas:', 'User: What is your favorite color?\nAtlas:'):
                initial=tok.encode(prompt).ids
                def generate(m,d,h):
                    architecture.D,architecture.H=d,h
                    ids=list(initial)
                    for _ in range(24):
                        token=int(m(torch.tensor([ids[-256:]]))[0,-1].argmax())
                        ids.append(token)
                        if token==1: break
                    return ids[len(initial):]
                x=generate(old,256,4)
                y=generate(new,512,8)
                comparisons.append({'prompt':prompt,'old':tok.decode(x),'new':tok.decode(y),'identical_tokens':x==y})
                assert x==y, comparisons[-1]
        report['generation_comparisons']=comparisons
        architecture.D,architecture.H=512,8
        import shutil
        archive=out/'original-7m'
        archive.mkdir(exist_ok=True)
        shutil.copy2(checkpoint,archive/'checkpoint.pt')
        shutil.copy2(tokenizer,archive/'tokenizer.json')
        assert hashlib.sha256((archive/'checkpoint.pt').read_bytes()).hexdigest()==report['checkpoint_sha256']
        assert hashlib.sha256((archive/'tokenizer.json').read_bytes()).hexdigest()==report['tokenizer_sha256']
    new.train()
    loss=new(batches[1]).square().mean()
    loss.backward()
    for i in (7,8):
        assert new.blocks[i].o.weight.grad.abs().sum()>0
        assert new.blocks[i].down.weight.grad.abs().sum()>0
    report['new_residual_gradients']=True
    state=new.state_dict()
    shards=[]; group={}; size=0
    for k,v in state.items():
        v=v.detach().contiguous()
        n=v.numel()*v.element_size()
        if group and size+n>24_000_000:
            shards.append(group); group={}; size=0
        assert n<=24_000_000
        group[k]=v; size+=n
    if group: shards.append(group)
    index={}
    for i,group in enumerate(shards,1):
        name=f'model-{i:05d}-of-{len(shards):05d}.safetensors'
        save_file(group,str(out/name))
        for k,v in load_file(str(out/name)).items():
            assert torch.equal(v,state[k])
            index[k]=name
    assert set(index)==set(state)
    (out/'model.safetensors.index.json').write_text(json.dumps({'weight_map':index},indent=2))
    report.update(parameters=32656384,shards=len(shards),roundtrip=True)
    (out/'report.json').write_text(json.dumps(report,indent=2))
    print(json.dumps(report,indent=2))
if __name__=='__main__': main()
