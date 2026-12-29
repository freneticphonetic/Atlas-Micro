import json, random, struct, hashlib, urllib.request, os
from pathlib import Path
import torch
from tokenizers import Tokenizer, models, trainers, pre_tokenizers, decoders
from model import Atlas,V,T
torch.manual_seed(42); random.seed(42); torch.set_num_threads(min(4,len(os.sched_getaffinity(0)) if hasattr(os,'sched_getaffinity') else (os.cpu_count() or 2)))
out=Path('out'); out.mkdir(exist_ok=True)
# Original, synthetic research examples; hold out distinct entities and phrasing.
facts=[('a robin','a bird'),('a violin','an instrument'),('a rose','a flower'),('a whale','a mammal'),('a bicycle','a vehicle'),('a cedar','a tree'),('a carrot','a vegetable'),('a trout','a fish')]
rows=[]
for a,b in facts:
    for q in [f'What is {a}?',f'Classify {a}.',f'Tell me what {a} is.']:
        rows.append((q,f'{a.capitalize()} is {b}.'))
for n in range(1,30):
    rows.extend([(f'What is {n} plus one?',str(n+1)),(f'Repeat the number {n}.',str(n))])
for q,a in [('Hello','Hello! How can I help?'),('Thank you','You are welcome.'),('What is my name?','I do not know your name.'),('I feel tired.','Would you like to rest?'),('Do you know everything?','No. I have limited knowledge.'),('Goodbye','Goodbye!'),('What are you?','I am Atlas Micro, an experimental language model.')]:
    rows.append((q,a))
# SQuAD v1.1 training split, CC BY-SA 4.0 (Rajpurkar et al.).
# Context-grounded extractive QA, not general conversational supervision.
url='https://rajpurkar.github.io/SQuAD-explorer/dataset/train-v1.1.json'
with urllib.request.urlopen(url,timeout=90) as response:
    raw=response.read(50_000_001)
assert len(raw)<=50_000_000
data=json.loads(raw)
external=[]
for article in data['data']:
    for paragraph in article['paragraphs']:
        context=paragraph['context']
        for qa in paragraph['qas']:
            if not qa['answers']: continue
            answer_text=qa['answers'][0]['text']
            if len(context)<=650 and len(qa['question'])<=150 and len(answer_text)<=100:
                external.append(('Context: '+context+'\nQuestion: '+qa['question'],answer_text))
random.Random(42).shuffle(external)
external=external[:4000]
assert len(external)>=1000
# Additional original conversational examples, independent of external corpus.
for n in range(100,300):
    rows.extend([(f'What is {n} plus one?',str(n+1)),(f'Please repeat {n}.',str(n))])
local_count=len(rows)
rows.extend(external)
(out/'corpus-provenance.json').write_text(json.dumps({'source':url,'sha256':hashlib.sha256(raw).hexdigest(),'license':'CC BY-SA 4.0','attribution':'Pranav Rajpurkar, Jian Zhang, Konstantin Lopyrev, Percy Liang; SQuAD (2016)','external_examples':len(external),'original_examples':local_count,'selection':'seed 42; context-grounded QA; length filtered'},indent=2))
texts=[f'User: {q}\nAtlas: {a}' for q,a in rows]
tok=Tokenizer(models.BPE(unk_token='[UNK]')); tok.pre_tokenizer=pre_tokenizers.ByteLevel(add_prefix_space=False); tok.decoder=decoders.ByteLevel()
tok.train_from_iterator(texts,trainers.BpeTrainer(vocab_size=V,special_tokens=['[UNK]','[EOS]'],initial_alphabet=pre_tokenizers.ByteLevel.alphabet()))
# Reserve unused vocabulary slots; mask them at generation.
tok.add_tokens([f'[RESERVED_{i}]' for i in range(V-tok.get_vocab_size())])
assert tok.get_vocab_size()==V
tok.save(str(out/'tokenizer.json'))
seq=[]
for s in texts:
    ids=tok.encode(s).ids+[1]
    if len(ids)<=T: seq.append(torch.tensor(ids))
buckets={}
for ids in seq: buckets.setdefault((len(ids)-1)//16,[]).append(ids)
groups=list(buckets.values())
group_weights=[len(g) for g in groups]
assert len(seq)>=1000
m=Atlas(); opt=torch.optim.AdamW(m.parameters(),lr=0.001)
for step in range(int(os.environ.get('ATLAS_STEPS','2400'))):
    group=random.choices(groups,weights=group_weights,k=1)[0]
    batch=random.choices(group,k=8); x=torch.nn.utils.rnn.pad_sequence(batch,batch_first=True,padding_value=-100)
    inputs=x[:,:-1].clamp_min(0)
    logits=m(inputs); loss=torch.nn.functional.cross_entropy(logits.flatten(0,1),x[:,1:].flatten())
    opt.zero_grad(); loss.backward(); opt.step()
    if step%100==0: print(step,float(loss),flush=True)
torch.save(m.state_dict(),out/'checkpoint.pt')
with open(out/'weights.bin','wb') as f:
    for p in m.parameters(): f.write(p.detach().numpy().astype('<f4').tobytes())
def answer(q):
    ids=tok.encode('User: '+q+'\nAtlas:').ids; start=len(ids)
    with torch.no_grad():
        for _ in range(40):
            z=m(torch.tensor([ids[-T:]]))[0,-1]; z[tok.get_vocab_size(with_added_tokens=False):]=-float('inf')
            i=int(z.argmax())
            if i==1: break
            ids.append(i)
    return tok.decode(ids[start:])
tests=['What kind of thing is a robin?','What is a piano?','What is 31 plus one?','Hi there!','What is my favorite color?']
report={'parameters':sum(p.numel() for p in m.parameters()),'training_examples':len(seq),'external_examples_selected':len(external),'held_out':[{'prompt':q,'output':answer(q)} for q in tests]}
(out/'evaluation.json').write_text(json.dumps(report,indent=2))
print(report)
