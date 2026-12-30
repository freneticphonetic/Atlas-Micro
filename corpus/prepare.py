import csv, hashlib, io, json, random, re, time, urllib.request
from pathlib import Path
import os
from collections import Counter
import xml.etree.ElementTree as ET
out=Path("corpus-out"); out.mkdir(exist_ok=True)
target=int(os.environ.get("BOOKS","500"))
assert 100<=target<=2000
def fetch(url,limit):
    with urllib.request.urlopen(url,timeout=60) as f:
        data=f.read(limit+1)
    if len(data)>limit: raise ValueError("size limit")
    return data
catalog="https://www.gutenberg.org/cache/epub/feeds/pg_catalog.csv"
raw=fetch(catalog,80_000_000)
rows=list(csv.DictReader(io.StringIO(raw.decode("utf-8-sig"))))
pool=[r for r in rows if r.get("Language")=="en" and r.get("Type")=="Text" and re.search(r"\b(fiction|drama|short stories|novels|literature)\b",r.get("Subjects",""),re.I)]
print("Catalog rows",len(rows),"candidate books",len(pool),"columns",list(rows[0]),flush=True)
random.Random(42).shuffle(pool)
seen=set(); manifest=[]; pairs=set(); failures=[]
with (out/"prose.jsonl").open("w") as prose,(out/"dialogue.jsonl").open("w") as dialog:
    for r in pool:
        if len(manifest)>=target: break
        ident=r["Text#"]; key=(r["Title"].casefold(),r.get("Authors",""))
        if key in seen: continue
        base="https://aleph.gutenberg.org/"+"/".join(list(ident[:-1]) or ["0"])+"/"+ident
        urls=[f"{base}/{ident}-0.txt",f"{base}/{ident}.txt",f"https://aleph.gutenberg.org/cache/epub/{ident}/pg{ident}.txt"]
        try:
            time.sleep(2)
            metadata_url=f"https://www.gutenberg.org/ebooks/{ident}.rdf"
            metadata=fetch(metadata_url,2_000_000)
            root=ET.fromstring(metadata)
            rights=[(e.text or "").strip() for e in root.iter("{http://purl.org/dc/terms/}rights")]
            if not any(v.casefold().rstrip(".")=="public domain in the usa" for v in rights): raise ValueError(f"public-domain rights not confirmed: {rights}")
            errors=[]
            for url in urls:
                try:
                    b=fetch(url,8_000_000); s=b.decode("utf-8-sig").replace("\r\n","\n"); break
                except Exception as e: errors.append(str(e))
            else: raise ValueError("; ".join(errors))
            start=re.search(r"^\*\*\* START OF (?:THE|THIS) PROJECT GUTENBERG EBOOK.*?\*\*\*[ \t]*$",s,re.M|re.I)
            end=re.search(r"^\*\*\* END OF (?:THE|THIS) PROJECT GUTENBERG EBOOK",s,re.M|re.I)
            if not start or not end or end.start()<=start.end(): raise ValueError("missing boundaries")
            body=s[start.end():end.start()].strip()
            if len(body.split())<1000: raise ValueError("short text")
        except Exception as e:
            failures.append({"id":ident,"error":str(e)})
            if len(failures)<=20 or len(failures)%100==0: print("Skipped",ident,str(e),flush=True)
            if not manifest and len(failures)>=30: break
            continue
        seen.add(key)
        split="validation" if int(hashlib.sha256(ident.encode()).hexdigest(),16)%20==0 else "train"
        words=body.split()
        for i in range(0,len(words),240):
            chunk=" ".join(words[i:i+240])
            if len(chunk.split())>=80: prose.write(json.dumps({"text":chunk,"book":ident,"split":split})+"\n")
        count=0
        # Conservative adjacent-paragraph dialogue heuristic, not verified speaker labels.
        paragraphs=re.split(r"\n\s*\n",body)
        def utterance(p):
            m=re.fullmatch(r'\s*[“"]([^”"\n]{3,400})[”"]\s*(?:[^\n]{0,80})?\s*',p.strip())
            return m.group(1).strip() if m else None
        for a,bp in zip(paragraphs,paragraphs[1:]):
            a,bp=utterance(a),utterance(bp)
            if not a or not bp or a==bp or (a,bp) in pairs: continue
            pairs.add((a,bp)); count+=1
            dialog.write(json.dumps({"prompt":a,"response":bp,"book":ident,"split":split,"quality":"heuristic"})+"\n")
        manifest.append({"id":ident,"title":r["Title"],"authors":r.get("Authors"),"rights":rights,"rights_source":metadata_url,"rights_sha256":hashlib.sha256(metadata).hexdigest(),"url":url,"sha256":hashlib.sha256(b).hexdigest(),"words":len(words),"dialogue_pairs":count,"split":split})
        print(len(manifest),r["Title"],count,flush=True)
(out/"manifest.json").write_text(json.dumps({"catalog":catalog,"catalog_sha256":hashlib.sha256(raw).hexdigest(),"books":manifest,"failures":failures,"dialogue_pairs":len(pairs)},indent=2))
print("Collected",len(manifest),"of",target,"books;",len(pairs),"dialogue pairs;",len(failures),"failures",flush=True)
assert len(manifest)==target, f"book target not met: {len(manifest)}/{target}"
assert len(pairs)>=10000, "dialogue target not met"
