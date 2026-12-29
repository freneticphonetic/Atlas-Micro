#!/usr/bin/env python3
"""Train a distinctly named future revision with the original bigram/SVD method."""
import argparse, csv, hashlib, json, pathlib, re, struct
import numpy as np

parser=argparse.ArgumentParser(description=__doc__)
parser.add_argument('--corpus',required=True,type=pathlib.Path)
parser.add_argument('--revision',required=True)
parser.add_argument('--output',required=True,type=pathlib.Path)
parser.add_argument('--rank',type=int,default=32)
args=parser.parse_args()
if not re.fullmatch(r'[a-zA-Z0-9][a-zA-Z0-9._-]*',args.revision) or args.revision=='fixture-v1':
    parser.error('Choose a distinct revision identifier (fixture-v1 is preserved)')
original=pathlib.Path(__file__).resolve().parents[1]/'dist/models'
output=args.output.resolve()
if output==original or original in output.parents:
    parser.error('Original checkpoint directory cannot be modified')
if output.exists(): parser.error('Output directory already exists; select a new revision directory')
raw=args.corpus.read_bytes()
corpus=raw.decode('utf-8').strip()
sentences=re.split(r'(?<=[.!?])\s+',corpus.lower())
tokenize=lambda s:re.findall(r'[a-z0-9]+|[.,!?]',s.lower())
vocab=['<start>','<end>','<unknown>']+sorted({t for s in sentences for t in tokenize(s)})
if len(vocab)==3 or not 1<=args.rank<=len(vocab):
    parser.error('The corpus must contain tokens and rank must be between 1 and vocabulary size')
n=len(vocab); rank=args.rank; ix={t:i for i,t in enumerate(vocab)}
counts=np.full((n,n),.02); counts[:,0]=1e-8
for s in sentences:
    a=['<start>']+tokenize(s)+['<end>']
    for x,y in zip(a,a[1:]): counts[ix[x],ix[y]]+=1
logits=np.log(counts/counts.sum(axis=1,keepdims=True))
u,s,v=np.linalg.svd(logits,full_matrices=False)
weights={'token_embedding.weight':(u[:,:rank]*np.sqrt(s[:rank])).astype('<f4'),'lm_head.weight':(np.sqrt(s[:rank])[:,None]*v[:rank,:]).astype('<f4')}
output.mkdir(parents=True)
header={}; offset=0
for name,a in weights.items():
    header[name]={'dtype':'F32','shape':list(a.shape),'data_offsets':[offset,offset+a.nbytes]};offset+=a.nbytes
h=json.dumps(header,separators=(',',':')).encode(); h+=b' '*((-len(h))%8)
start=8+len(h); checkpoint=output/'atlas-tiny.safetensors'
checkpoint.write_bytes(struct.pack('<Q',len(h))+h+b''.join(a.tobytes() for a in weights.values()))
tensors=[]
for i,(name,a) in enumerate(weights.items()):
    shard=f'atlas-tiny-{i}.bin'; (output/shard).write_bytes(a.tobytes());lo,hi=header[name]['data_offsets']
    tensors.append(dict(name=name,dtype='F32',shape=list(a.shape),file=checkpoint.name,url='./models/'+checkpoint.name,offset=start+lo,length=hi-lo,sourceSize=checkpoint.stat().st_size,shardUrl='./models/'+shard))
manifest=dict(model='Atlas Tiny / learned word predictor',revision=args.revision,format='safetensors',source='User-supplied revision corpus; smoothed token transitions factorized by SVD',vocab=vocab,tensors=tensors)
(output/'atlas-tiny.json').write_text(json.dumps(manifest,indent=2))
(output/'atlas-tiny-corpus.txt').write_bytes(raw)
record={'revision':args.revision,'architecture':'factorized bigram','rank':rank,'vocabulary_size':n,'dtype':'float32','smoothing':.02,'start_column_smoothing':1e-8,'numpy':np.__version__,'corpus_sha256':hashlib.sha256(raw).hexdigest(),'checkpoint_sha256':hashlib.sha256(checkpoint.read_bytes()).hexdigest(),'parameter_count':sum(a.size for a in weights.values())}
(output/'training-record.json').write_text(json.dumps(record,indent=2)+'\n')
print(json.dumps(record,indent=2))
