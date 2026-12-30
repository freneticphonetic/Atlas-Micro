"""Export unmodified repository FP32 SafeTensors weights to original state_dict-order flat binary."""
import argparse,hashlib,json
from pathlib import Path
import model
from weights32 import load_weights

def convert(root,output):
    root=Path(root);cfg=json.loads((root/'config.json').read_text())
    d,l,h=cfg['hidden_size'],cfg['num_hidden_layers'],cfg['num_attention_heads']
    t=cfg['max_position_embeddings']
    assert cfg['vocab_size']==8192 and t in (256,4096)
    assert (d,l,h) in ((256,7,4),(512,9,8))
    model.D,model.L,model.H,model.T=d,l,h,t
    m=model.Atlas();load_weights(m,root)
    state=m.state_dict();n=sum(t.numel() for t in state.values())
    assert n==cfg['parameters']
    digest=hashlib.sha256()
    with open(output,'wb') as out:
        for key,v in state.items():
            raw=v.detach().cpu().contiguous().numpy().astype('<f4',copy=False).tobytes()
            out.write(raw);digest.update(raw)
    assert Path(output).stat().st_size==n*4
    return {'architecture':{'D':d,'L':l,'H':h,'V':8192,'T':t},'parameters':n,'sha256':digest.hexdigest()}
if __name__=='__main__':
    a=argparse.ArgumentParser();a.add_argument('weights');a.add_argument('output');v=a.parse_args()
    print(json.dumps(convert(v.weights,v.output),indent=2))
