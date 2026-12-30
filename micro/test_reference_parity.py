"""Compare all 8192 logits of trained 32M PyTorch and C99 reference inference."""
import argparse,json,subprocess,tempfile
from pathlib import Path
import torch,numpy as np,model
from weights32 import load_weights
from export_reference import convert

def run(root,cc,atol):
    root=Path(root);cfg=json.loads((root/'config.json').read_text())
    model.D,model.L,model.H=cfg['hidden_size'],cfg['num_hidden_layers'],cfg['num_attention_heads']
    m=model.Atlas().eval();load_weights(m,root);torch.set_num_threads(2)
    records=[]
    with tempfile.TemporaryDirectory() as td:
        td=Path(td);flat=td/'weights.bin';meta=convert(root,flat);binary=td/'infer'
        subprocess.run([cc,'-O2','-std=c99','-Wall','-Wextra','-o',str(binary),str(Path(__file__).with_name('infer.c')),'-lm'],check=True)
        with torch.no_grad():
            for ids in ([1],[1,25,47,102]):
                pt=m(torch.tensor([ids]))[0,-1].numpy()
                native=np.fromstring(subprocess.check_output([str(binary),str(flat),*map(str,ids)],text=True),sep=' ')
                assert native.shape==(8192,) and np.isfinite(native).all()
                diff=float(np.max(np.abs(native-pt)));greedy=int(native.argmax())==int(pt.argmax())
                records.append({'ids':ids,'max_abs_logit_error':diff,'greedy_equal':greedy,'pass':diff<=atol and greedy})
        assert all(x['pass'] for x in records),json.dumps(records)
    return {'checkpoint':str(root),'architecture':meta['architecture'],'tolerance':atol,'cases':records,'passed':True}
if __name__=='__main__':
    a=argparse.ArgumentParser();a.add_argument('weights');a.add_argument('--cc',default='cc');a.add_argument('--atol',type=float,default=.002);v=a.parse_args()
    print(json.dumps(run(v.weights,v.cc,v.atol),indent=2))
