"""Immutable, memory-mapped prose windows; no dialogue supervision."""
import hashlib,json
from pathlib import Path
import numpy as np

ARCHIVE=Path(__file__).resolve().parents[1]/'corpus/archive/52654417438'

def passages(split):
    for p in sorted(ARCHIVE.glob('books/*/prose-*.jsonl')):
        with p.open() as f:
            for line in f:
                row=json.loads(line)
                if row['split']==split: yield row['text']

def build(tok, directory, split):
    directory=Path(directory)
    directory.mkdir(parents=True,exist_ok=True)
    h=hashlib.sha256(tok.to_str().encode())
    h.update((ARCHIVE/'manifest.json').read_bytes())
    for p in sorted(ARCHIVE.glob('books/*/prose-*.jsonl')):
        h.update(str(p.relative_to(ARCHIVE)).encode())
        with p.open('rb') as f:
            for block in iter(lambda:f.read(1048576),b''): h.update(block)
    h.update(('windows-v1:'+split).encode())
    key=h.hexdigest()
    path=directory/(key+'.bin')
    meta=directory/(key+'.json')
    if not meta.exists():
        tmp=path.with_suffix('.tmp')
        count=0
        with tmp.open('wb') as f:
            batch=[]
            def emit(texts):
                nonlocal count
                for e in tok.encode_batch(texts):
                    ids=e.ids+[1]
                    for i in range(0,len(ids)-1,127):
                        w=ids[i:i+128]
                        if len(w)<32: continue
                        np.asarray(w+[-100]*(128-len(w)),dtype='<i4').tofile(f)
                        count+=1
            for t in passages(split):
                batch.append(t)
                if len(batch)==256: emit(batch); batch=[]
            if batch: emit(batch)
        assert count>0
        tmp.replace(path)
        mt=meta.with_suffix('.tmp')
        mt.write_text(json.dumps({'windows':count,'key':key}))
        mt.replace(meta)
    info=json.loads(meta.read_text())
    assert info['key']==key and path.stat().st_size==info['windows']*128*4
    return np.memmap(path,dtype='<i4',mode='r',shape=(info['windows'],128)),key
