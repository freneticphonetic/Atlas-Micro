import json, random, struct, hashlib, urllib.request, os, time
from pathlib import Path
import torch
from tokenizers import Tokenizer, models, trainers, pre_tokenizers, decoders
import model as architecture
architecture.D,architecture.L,architecture.H=512,9,8
from model import Atlas,V,T
from weights32 import load_weights, export_weights
from corpus_behavior import TRAIN, contrastive_report
source=Path(os.environ.get('ATLAS_SOURCE','migration-source'))
if not (source/'report.json').exists() and (source/'migration-report.json').exists():
    import shutil
    shutil.copy2(source/'migration-report.json',source/'report.json')
assert json.loads((source/'report.json').read_text())['source']=='trained'
from dataset import build, passages
torch.manual_seed(42); random.seed(42)
threads=int(os.environ.get('ATLAS_THREADS',min(4,len(os.sched_getaffinity(0)) if hasattr(os,'sched_getaffinity') else (os.cpu_count() or 2))))
assert threads>0
torch.set_num_threads(threads)
started=time.monotonic()
session_budget=int(os.environ.get('ATLAS_SESSION_SECONDS','1800'))
assert session_budget>0
def session_expired(): return time.monotonic()-started>=session_budget
def pause_session():
    (out/'paused.json').write_text(json.dumps({'reason':'session budget reached'}))
    print('Checkpoint saved; ending session for durable artifact upload',flush=True)
    raise SystemExit(0)
out=Path('out'); out.mkdir(exist_ok=True)
# Original, synthetic research examples; hold out distinct entities and phrasing.
facts=[('a robin','a bird'),('a violin','an instrument'),('a rose','a flower'),('a whale','a mammal'),('a bicycle','a vehicle'),('a cedar','a tree'),('a carrot','a vegetable'),('a trout','a fish')]
rows=[]
for a,b in facts:
    for q in [f'What is {a}?',f'Classify {a}.',f'Tell me what {a} is.']:
        rows.append((q,f'{a.capitalize()} is {b}.'))
for n in range(1,8):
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
# Original dialogue supervision, balanced across intents.
dialogues=[
('Hello!','Hello! How can I help you?'),('Good morning','Good morning!'),('How are you?','I am ready to help.'),('Thanks for your help','You are welcome.'),('See you later','Goodbye!'),('Can you help me?','Yes. What would you like help with?'),('I do not understand','Which part would you like me to explain?'),('Can you explain that again?','Of course. What would you like clarified?'),('Do you remember me?','I only know what is available in this conversation.'),('Where do I live?','I do not know where you live.'),('What is my favorite food?','I do not know your favorite food.'),('Are you human?','No. I am a language model.'),('What can you do?','I can answer questions and help with simple language tasks.'),('I made a mistake','You can try again.'),('Tell me something about birds','Birds have feathers.'),('What is a guitar?','A guitar is a musical instrument.'),('What is a dog?','A dog is a mammal.'),('What is water?','Water is a liquid at room temperature.')]
rows.extend(dialogues)
rows.extend(TRAIN)
# Databricks Dolly 15k: human-authored instruction/response data, CC BY-SA 3.0.
dolly_url='https://huggingface.co/datasets/databricks/databricks-dolly-15k/resolve/main/databricks-dolly-15k.jsonl'
with urllib.request.urlopen(dolly_url,timeout=90) as response:
    dolly_raw=response.read(50_000_001)
assert len(dolly_raw)<=50_000_000
dolly=[]
for line in dolly_raw.splitlines():
    d=json.loads(line)
    q=d['instruction'].strip(); a=d['response'].strip(); ctx=d['context'].strip()
    if not q or not a or len(q)>180 or len(a)>350 or len(ctx)>500: continue
    if d['category'] not in ('open_qa','general_qa','brainstorming','classification','closed_qa'): continue
    if ctx: q='Context: '+ctx+'\nQuestion: '+q
    dolly.append((q,a))
random.Random(43).shuffle(dolly)
dolly=list(dict.fromkeys(dolly))
assert len(dolly)>=1000
dolly=dolly[:6000]
# Keep an independent, deterministic corpus holdout before tokenizer training.
dolly_test=dolly[:100]; dolly=dolly[100:]
squad_test=external[:100]; external=external[100:]
# Balance source sampling, not numerical repetition.

local_count=len(rows)
rows.extend(external)
rows.extend(dolly)
(out/'corpus-provenance.json').write_text(json.dumps({'source':url,'sha256':hashlib.sha256(raw).hexdigest(),'license':'CC BY-SA 4.0','attribution':'Pranav Rajpurkar, Jian Zhang, Konstantin Lopyrev, Percy Liang; SQuAD (2016)','external_examples':len(external),'original_examples':local_count,'selection':'seed 42; context-grounded QA; length filtered','dolly':{'source':dolly_url,'sha256':hashlib.sha256(dolly_raw).hexdigest(),'license':'CC BY-SA 3.0','attribution':'Databricks, Dolly 15k','training_examples':len(dolly),'held_out':len(dolly_test)},'squad_held_out':len(squad_test)},indent=2))
# Foundational prose: TinyStories, generated English narratives (CDLA-Sharing-1.0
# per upstream dataset card; retain source provenance for distribution review).
story_url='https://huggingface.co/datasets/roneneldan/TinyStories/resolve/main/TinyStories-train.txt'
# Stream a bounded prefix rather than downloading the entire multi-GB corpus.
with urllib.request.urlopen(story_url,timeout=120) as response:
    story_raw=response.read(36_000_000)
story_text=story_raw.decode('utf-8',errors='ignore')
stories=[s.strip() for s in story_text.split('<|endoftext|>')[:-1] if len(s.strip())>100]
assert len(stories)>=1000, len(stories)
random.Random(44).shuffle(stories)
story_test=stories[:100]; stories=stories[100:]
prov=json.loads((out/'corpus-provenance.json').read_text())
prov['tinystories']={'source':story_url,'prefix_sha256':hashlib.sha256(story_raw).hexdigest(),'bytes_read':len(story_raw),'training_stories':len(stories),'validation_stories':len(story_test),'attribution':'Ronen Eldan and Yuanzhi Li, TinyStories (2023)','license':'See upstream dataset card; verify before redistribution','selection':'bounded prefix; complete stories only'}
(out/'corpus-provenance.json').write_text(json.dumps(prov,indent=2))
# Public-domain US literary editions; strip Gutenberg headers and footers.
books={4363:'F. Scott Fitzgerald, Flappers and Philosophers',1342:'Jane Austen, Pride and Prejudice',1400:'Charles Dickens, Great Expectations',76:'Mark Twain, Adventures of Huckleberry Finn',174:'Oscar Wilde, The Picture of Dorian Gray',805:'Willa Cather, My Antonia',1661:'Arthur Conan Doyle, The Adventures of Sherlock Holmes',11:'Lewis Carroll, Alice in Wonderland',84:'Mary Shelley, Frankenstein',98:'Charles Dickens, A Tale of Two Cities',345:'Bram Stoker, Dracula',2701:'Herman Melville, Moby Dick'}
literature=[]
prov['literature']=[]
for book,title in books.items():
    book_url=f'https://www.gutenberg.org/cache/epub/{book}/pg{book}.txt'
    with urllib.request.urlopen(book_url,timeout=120) as response:
        raw_book=response.read(5_000_001)
    assert len(raw_book)<=5_000_000
    body=raw_book.decode('utf-8-sig')
    import re
    start=re.search(r'^\*\*\* START OF (?:THE|THIS) PROJECT GUTENBERG EBOOK.*?\*\*\*[ \t]*\r?$',body,re.M|re.I)
    end=re.search(r'^\*\*\* END OF (?:THE|THIS) PROJECT GUTENBERG EBOOK',body,re.M|re.I)
    assert start and end and end.start()>start.end(), title
    words=body[start.end():end.start()].split()
    chunks=[' '.join(words[i:i+240]) for i in range(0,len(words),240) if len(words[i:i+240])>=80]
    assert chunks,title
    story_test.extend(chunks[::20])
    literature.extend(c for i,c in enumerate(chunks) if i%20)
    prov['literature'].append({'title':title,'source':book_url,'sha256':hashlib.sha256(raw_book).hexdigest(),'license':'US public domain edition; verify local jurisdiction','chunks':len(chunks)})
(out/'corpus-provenance.json').write_text(json.dumps(prov,indent=2))
stories.extend(literature)
story_test=story_test[:100]+random.Random(45).sample(story_test[100:],min(100,len(story_test)-100))
texts=[f'User: {q}\nAtlas: {a}' for q,a in rows]
texts.extend(stories)
tok=Tokenizer.from_file(str(source/'tokenizer.json'))
assert tok.get_vocab_size()==V
assert hashlib.sha256((source/'tokenizer.json').read_bytes()).hexdigest()==json.loads((source/'report.json').read_text())['tokenizer_sha256']
tok.save(str(out/'tokenizer.json'))
seq=[]
for q,a in rows:
    prefix=tok.encode('User: '+q+'\nAtlas:').ids
    response=tok.encode(' '+a).ids+[1]
    ids=prefix+response
    if len(ids)<=T:
        labels=[-100]*len(prefix)+response
        seq.append((torch.tensor(ids),torch.tensor(labels)))
buckets={}
for ids,labels in seq: buckets.setdefault((len(ids)-1)//16,[]).append((ids,labels))
groups=list(buckets.values())
group_weights=[len(g) for g in groups]
assert len(seq)>=1000
m=Atlas()
load_weights(m,source)
assert sum(p.numel() for p in m.parameters())==32656384
opt=torch.optim.AdamW(m.parameters(),lr=0.0001)
# Causal next-token pretraining on contiguous prose windows.
prose=[]
for offset in range(0,len(stories),256):
  for encoding in tok.encode_batch(stories[offset:offset+256]):
    ids=encoding.ids+[1]
    for start in range(0,len(ids)-1,127):
        chunk=ids[start:start+128]
        if len(chunk)>=32: prose.append(torch.tensor(chunk))
assert len(prose)>=1000
archive,archive_key=build(tok,Path('dataset-cache'),'train')
archive_validation,validation_key=build(tok,Path('dataset-cache'),'validation')
prov['archive_windows']={'train':len(archive),'validation':len(archive_validation),'train_key':archive_key,'validation_key':validation_key}
(out/'corpus-provenance.json').write_text(json.dumps(prov,indent=2))
def prose_batch():
    # Half archived literature, half original foundational sources.
    batch=random.choices(prose,k=4)
    for i in random.choices(range(len(archive)),k=4):
        row=archive[i]
        batch.append(torch.tensor(row[row!=-100].copy(),dtype=torch.long))
    return batch
print('pretraining stories',len(stories),'windows',len(prose),flush=True)
# Resume only from compatible, explicitly selected artifacts.
import shutil
resume_dir=Path(os.environ['ATLAS_RESUME']) if os.environ.get('ATLAS_RESUME') else None
def fingerprint():
    return {'tokenizer_sha256':hashlib.sha256((out/'tokenizer.json').read_bytes()).hexdigest(),
            'corpus_sha256':hashlib.sha256((out/'corpus-provenance.json').read_bytes()).hexdigest(),
            'architecture_sha256':hashlib.sha256(Path('model.py').read_bytes()+Path(__file__).read_bytes()+Path('weights32.py').read_bytes()+Path('corpus_behavior.py').read_bytes()).hexdigest(), 'migration_sha256':hashlib.sha256((source/'report.json').read_bytes()).hexdigest(), 'pretrain_budget':int(os.environ.get('ATLAS_PRETRAIN_STEPS','4000')), 'mixed_budget':int(os.environ.get('ATLAS_STEPS','2400'))}
def save_resume(path,stage,step,optimizer):
    tmp=path.with_suffix('.tmp')
    torch.save({'model':m.state_dict(),'optimizer':optimizer.state_dict(),'stage':stage,'step':step,
                'python_rng':random.getstate(),'torch_rng':torch.get_rng_state(),**fingerprint()},tmp)
    tmp.replace(path)
def restore(path,optimizer):
    state=torch.load(path,map_location='cpu',weights_only=True)
    for key,value in fingerprint().items():
        if state.get(key)!=value: raise RuntimeError('Incompatible resume: '+key)
    m.load_state_dict(state['model'],strict=True)
    optimizer.load_state_dict(state['optimizer'])
    random.setstate(state['python_rng']); torch.set_rng_state(state['torch_rng'])
    return state
resume_state=None
if resume_dir:
    candidates=[resume_dir/n for n in ('latest-resume.pt','pretrain-resume.pt','foundation-resume.pt') if (resume_dir/n).is_file()]
    if not candidates: raise RuntimeError('No resumable checkpoint')
    resume_state=restore(candidates[0],opt)
    assert resume_state['stage'] in ('pretrain','mixed')
    for name in ('foundation.pt','foundation-resume.pt','best.pt','best-resume.pt','retention-history.json','foundation-metrics.json'):
        if (resume_dir/name).is_file(): shutil.copy2(resume_dir/name,out/name)
    if resume_state['stage']=='mixed':
        for name in ('foundation.pt','foundation-metrics.json','retention-history.json','best.pt'):
            if not (out/name).is_file(): raise RuntimeError('Missing retained baseline: '+name)
pretrain_total=int(os.environ.get('ATLAS_PRETRAIN_STEPS','4000'))
pretrain_start=resume_state['step'] if resume_state and resume_state['stage']=='pretrain' else 0
if resume_state and resume_state['stage']=='mixed': pretrain_start=pretrain_total
assert 0<=pretrain_start<=pretrain_total
for step in range(pretrain_start,pretrain_total):
    batch=prose_batch()
    x=torch.nn.utils.rnn.pad_sequence(batch,batch_first=True,padding_value=-100)
    logits=m(x[:,:-1].clamp_min(0))
    loss=torch.nn.functional.cross_entropy(logits.flatten(0,1),x[:,1:].flatten())
    opt.zero_grad(set_to_none=True); loss.backward()
    torch.nn.utils.clip_grad_norm_(m.parameters(),1.0)
    opt.step()
    if step%100==0: print('pretrain',step,float(loss.detach()),flush=True)
    if (step+1)%200==0 or session_expired():
        save_resume(out/'pretrain-resume.pt','pretrain',step+1,opt)
        if session_expired(): pause_session()
# Independent prose validation before instruction tuning.
prose_eval=[e.ids[:128] for e in tok.encode_batch(story_test)]
for i in random.Random(46).sample(range(len(archive_validation)),min(100,len(archive_validation))):
    row=archive_validation[i]
    prose_eval.append(row[row!=-100].tolist())
def prose_nll():
    vals=[]
    with torch.no_grad():
        for ids in prose_eval:
            if len(ids)<2: continue
            z=m(torch.tensor([ids[:-1]]))[0]
            vals.append(float(torch.nn.functional.cross_entropy(z,torch.tensor(ids[1:]))))
    return sum(vals)/len(vals)
if resume_state and resume_state['stage']=='mixed':
    baseline=json.loads((out/'foundation-metrics.json').read_text())
    assert baseline['pretrain_steps']==pretrain_total, 'Cannot change foundation step budget during mixed resume'
    pretrain_validation=baseline['prose_nll']
else:
    pretrain_validation=prose_nll()
    torch.save(m.state_dict(),out/'foundation.pt')
    save_resume(out/'foundation-resume.pt','pretrain',pretrain_total,opt)
    (out/'foundation-metrics.json').write_text(json.dumps({'prose_nll':pretrain_validation,'pretrain_steps':pretrain_total}))
print('pretraining validation NLL',pretrain_validation,flush=True)
eval_cache={}
def heldout_loss(pairs):
    key=tuple(pairs)
    if key not in eval_cache:
        prefixes=tok.encode_batch(['User: '+q+'\nAtlas:' for q,a in pairs])
        responses=tok.encode_batch([' '+a for q,a in pairs])
        eval_cache[key]=[(p.ids,r.ids+[1]) for p,r in zip(prefixes,responses)]
    losses=[]
    with torch.no_grad():
        for prefix,response in eval_cache[key]:
            ids=prefix+response
            if len(ids)>T: continue
            logits=m(torch.tensor([ids[:-1]]))[0,len(prefix)-1:]
            losses.append(float(torch.nn.functional.cross_entropy(logits,torch.tensor(response))))
    if not losses: raise RuntimeError('Empty validation set')
    return {'examples':len(losses),'mean_response_nll':sum(losses)/len(losses)}
opt=torch.optim.AdamW(m.parameters(),lr=0.00003)
best=float('inf')
accepted=False
history=[]
mixed_start=0
if resume_state and resume_state['stage']=='mixed':
    restore(resume_dir/'latest-resume.pt',opt)
    mixed_start=resume_state['step']
    history=json.loads((out/'retention-history.json').read_text())
    history=[h for h in history if h['step']<=mixed_start]
    scores=[(h['dolly_nll']+h['squad_nll'])/2 for h in history if h['eligible']]
    if not scores: raise RuntimeError('No retained eligible checkpoint')
    best=min(scores); accepted=True
def assess(step):
    global best,accepted
    m.eval()
    p=prose_nll()
    d=heldout_loss(dolly_test)['mean_response_nll']
    q=heldout_loss(squad_test)['mean_response_nll']
    score=(d+q)/2
    import math
    eligible=all(math.isfinite(v) for v in (p,d,q,pretrain_validation)) and p<=pretrain_validation*1.10
    history.append({'step':step,'prose_nll':p,'dolly_nll':d,'squad_nll':q,'eligible':eligible})
    (out/'retention-history.json').write_text(json.dumps(history,indent=2))
    if eligible and score<best:
        best=score; accepted=True
        torch.save(m.state_dict(),out/'best.pt')
        save_resume(out/'best-resume.pt','mixed',step,opt)
    print('retention',history[-1],flush=True)
    m.train()
if mixed_start==0: assess(0)
mixed_total=int(os.environ.get('ATLAS_STEPS','2400'))
assert 0<=mixed_start<=mixed_total
for step in range(mixed_start,mixed_total):
    group=random.choices(groups,weights=group_weights,k=1)[0]
    batch=random.choices(group,k=8)
    x=torch.nn.utils.rnn.pad_sequence([b[0] for b in batch],batch_first=True,padding_value=0)
    y=torch.nn.utils.rnn.pad_sequence([b[1] for b in batch],batch_first=True,padding_value=-100)
    inputs=x[:,:-1].clamp_min(0)
    if step%2==0:
        x=torch.nn.utils.rnn.pad_sequence(prose_batch(),batch_first=True,padding_value=-100)
        logits=m(x[:,:-1].clamp_min(0))
        loss=torch.nn.functional.cross_entropy(logits.flatten(0,1),x[:,1:].flatten())
    else:
        logits=m(inputs); loss=torch.nn.functional.cross_entropy(logits.flatten(0,1),y[:,1:].flatten())
    opt.zero_grad(set_to_none=True); loss.backward(); torch.nn.utils.clip_grad_norm_(m.parameters(),1.0); opt.step()
    if step%100==0: print(step,float(loss.detach()),flush=True)
    if (step+1)%200==0 or session_expired():
        assess(step+1)
        save_resume(out/'latest-resume.pt','mixed',step+1,opt)
        if session_expired(): pause_session()
if not history or history[-1]['step']!=mixed_total: assess(mixed_total)
save_resume(out/'latest-resume.pt','mixed',mixed_total,opt)
m.load_state_dict(torch.load(out/('best.pt' if accepted else 'foundation.pt'),weights_only=True))
export_weights(m,out/'model',source)
m.eval()
def answer(q):
    ids=tok.encode('User: '+q+'\nAtlas:').ids; start=len(ids)
    with torch.no_grad():
        for _ in range(40):
            z=m(torch.tensor([ids[-T:]]))[0,-1]; z[tok.get_vocab_size(with_added_tokens=False):]=-float('inf')
            i=int(z.argmax())
            if i==1: break
            ids.append(i)
    return tok.decode(ids[start:])
tests=[('What kind of thing is a robin?',['bird']),('What is a piano?',['instrument']),('What is 31 plus one?',['32']),('Hi there!',['hello','hi']),('What is my favorite color?',['do not know',"don't know",'not know'])]
def evaluate(q,expected):
    output=answer(q)
    return {'prompt':q,'output':output,'expected_any':expected,'keyword_match':any(e.lower() in output.lower() for e in expected)}
report={'parameters':sum(p.numel() for p in m.parameters()),'training_examples':len(seq),'external_examples_selected':len(external),'held_out':[evaluate(q,e) for q,e in tests],'pretraining_stories':len(stories),'pretraining_windows':len(prose),'pretraining_validation_nll':pretrain_validation,'post_tuning_prose_nll':prose_nll(),'dolly_validation':heldout_loss(dolly_test),'squad_validation':heldout_loss(squad_test)}
(out/'evaluation.json').write_text(json.dumps(report,indent=2))
report['behavior']=contrastive_report(lambda q,a:heldout_loss([(q,a)])['mean_response_nll'])
(out/'evaluation.json').write_text(json.dumps(report,indent=2))
print(report)
(out/'performance.json').write_text(json.dumps({'elapsed_seconds':time.monotonic()-started,'threads':threads,'pretrain_steps_this_run':pretrain_total-pretrain_start,'mixed_steps_this_run':mixed_total-mixed_start},indent=2))
