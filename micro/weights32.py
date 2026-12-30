import hashlib,json,shutil
from pathlib import Path
import torch
from safetensors.torch import load_file,save_file

def load_weights(model,root):
    root=Path(root)
    index=json.loads((root/'model.safetensors.index.json').read_text())['weight_map']
    state={}
    for name in sorted(set(index.values())):
        assert Path(name).name==name
        group=load_file(str(root/name))
        assert set(group)=={k for k,v in index.items() if v==name}
        assert all(torch.isfinite(v).all() for v in group.values())
        state.update(group)
    model.load_state_dict(state,strict=True)

def export_weights(model,root,source):
    root=Path(root); root.mkdir(parents=True,exist_ok=True)
    state=model.state_dict()
    groups=[]; group={}; size=0
    for k,v in state.items():
        v=v.detach().cpu().contiguous()
        n=v.numel()*v.element_size()
        assert n<19_990_000
        if group and size+n>19_990_000:
            groups.append(group); group={}; size=0
        group[k]=v; size+=n
    if group: groups.append(group)
    index={}
    for i,g in enumerate(groups,1):
        name=f'model-{i:05d}-of-{len(groups):05d}.safetensors'
        p=root/name
        save_file(g,str(p))
        assert p.stat().st_size<=20_000_000
        for k,v in load_file(str(p)).items():
            assert torch.equal(v,state[k])
            index[k]=name
    assert set(index)==set(state)
    (root/'model.safetensors.index.json').write_text(json.dumps({'weight_map':index},indent=2))
    (root/'config.json').write_text(json.dumps(dict(vocab_size=8192,hidden_size=512,num_hidden_layers=9,num_attention_heads=8,max_position_embeddings=256,parameters=32656384,dtype='float32'),indent=2))
    shutil.copy2(source/'tokenizer.json',root/'tokenizer.json')
    shutil.copy2(source/'report.json',root/'migration-report.json')
    (root/'SHA256SUMS').write_text(''.join(hashlib.sha256(p.read_bytes()).hexdigest()+'  '+p.name+'\n' for p in sorted(root.iterdir()) if p.is_file() and p.name!='SHA256SUMS'))
