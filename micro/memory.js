export function retrieve(query, entries, limit=3){
 const words=s=>new Set(s.toLowerCase().match(/[\p{L}\p{N}]+/gu)||[]);
 const q=words(query);
 return entries.map((entry,index)=>{const e=words(entry);let n=0;for(const w of q)if(e.has(w))n++;return {entry,index,score:n/Math.sqrt(Math.max(1,q.size*e.size))};}).filter(x=>x.score>0).sort((a,b)=>b.score-a.score||a.index-b.index).slice(0,limit);
}
