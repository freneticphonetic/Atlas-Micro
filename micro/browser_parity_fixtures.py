"""Extract independent 8,192-logit PyTorch fixtures for the browser engine."""
import argparse,json
from pathlib import Path
import torch
import model
from weights32 import load_weights
def main():
    parser=argparse.ArgumentParser();parser.add_argument('weights');parser.add_argument('output');parser.add_argument('--atol',type=float,default=.002);args=parser.parse_args()
    root=Path(args.weights);c=json.loads((root/'config.json').read_text())
    model.D,model.L,model.H=c['hidden_size'],c['num_hidden_layers'],c['num_attention_heads']
    torch.set_num_threads(2);m=model.Atlas().eval();load_weights(m,root)
    cases=[]
    with torch.no_grad():
        for ids in ([1],[1,25,47,102],[20,30,40,50,60,70,80,90]):
            z=m(torch.tensor([ids]))[0,-1].tolist()
            cases.append({'ids':ids,'greedy':max(range(len(z)),key=z.__getitem__),'logits':z})
    Path(args.output).write_text(json.dumps({'atol':args.atol,'cases':cases}))
    print(f'wrote {len(cases)} PyTorch fixtures of {c["vocab_size"]} logits',flush=True)
if __name__=='__main__':main()
