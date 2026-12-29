import json, struct, pathlib, re, csv
import numpy as np
p=pathlib.Path('dist/models'); p.mkdir(exist_ok=True)
corpus='''Atlas locates a tensor by name. Atlas loads the required data. Atlas retains reusable weights. Atlas releases cold weights. Atlas measures the time spent waiting. Eliza is a browser experiment. Eliza runs a small local language model. Eliza observes the execution trace. The resolver finds the address of a tensor. The engine executes the next operation when its data arrives. The cache retains the most recent tensors. The cache releases data under a memory budget. The model predicts the next token. The model uses a learned representation. A cold run starts without retained weights. A warm run reuses retained weights. Streaming can reduce working memory. Streaming can overlap transfer and computation. Dense models still need their weights. A manifest describes the location of each tensor. A byte range retrieves only part of a file. A trace records the actual requests. A measurement is evidence, not a promise. A small baseline makes the experiment inspectable. A model is not its downloader. A useful experiment compares the same model in two modes. The browser performs the computation locally. The next step is to measure. A good question leads to another question. The engine is Atlas. The application is Eliza. Hello, this is Eliza. Hello, let us inspect the model. What happens when the weights arrive in stages? We measure the time to the first token. Why use a cache? The cache avoids repeated transfers. How does a tensor resolver work? The resolver maps a name to a location. What is Atlas? Atlas is the name resolver and execution engine. What is Eliza? Eliza is a local inference laboratory.''' 
sentences=re.split(r'(?<=[.!?])\s+',corpus.lower()); toks=lambda s:re.findall(r"[a-z0-9]+|[.,!?]",s.lower())
vocab=['<start>','<end>','<unknown>']+sorted(set(t for s in sentences for t in toks(s))); ix={t:i for i,t in enumerate(vocab)}; n=len(vocab)
counts=np.full((n,n),.02); counts[:,0]=1e-8
for s in sentences:
 a=['<start>']+toks(s)+['<end>']
 for x,y in zip(a,a[1:]):counts[ix[x],ix[y]]+=1
logits=np.log(counts/counts.sum(axis=1,keepdims=True)); u,s,v=np.linalg.svd(logits,full_matrices=False); k=min(32,n); weights={'token_embedding.weight':(u[:,:k]*np.sqrt(s[:k])).astype('<f4'),'lm_head.weight':(np.sqrt(s[:k])[:,None]*v[:k,:]).astype('<f4')}
header={}; offset=0
for name,a in weights.items():header[name]={'dtype':'F32','shape':list(a.shape),'data_offsets':[offset,offset+a.nbytes]}; offset+=a.nbytes
h=json.dumps(header,separators=(',',':')).encode(); h+=b' '*((-len(h))%8); start=8+len(h); f=p/'atlas-tiny.safetensors'; f.write_bytes(struct.pack('<Q',len(h))+h+b''.join(a.tobytes() for a in weights.values()))
tensors=[]
for i,(name,a) in enumerate(weights.items()):
 shard=f'atlas-tiny-{i}.bin'; (p/shard).write_bytes(a.tobytes()); lo,hi=header[name]['data_offsets']; tensors.append(dict(name=name,dtype='F32',shape=list(a.shape),file='atlas-tiny.safetensors',url='./models/atlas-tiny.safetensors',offset=start+lo,length=hi-lo,sourceSize=f.stat().st_size,shardUrl='./models/'+shard))
manifest=dict(model='Atlas Tiny / learned word predictor',revision='fixture-v1',format='safetensors',source='Original lab-note corpus; smoothed token transitions factorized by SVD',vocab=vocab,tensors=tensors)
(p/'atlas-tiny.json').write_text(json.dumps(manifest,indent=2)); (p/'atlas-tiny-corpus.txt').write_text(corpus+'\n');print(f'{n} tokens; {offset} bytes of learned weights; {len(tensors)} tensors')
