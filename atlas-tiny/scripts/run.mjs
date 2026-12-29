#!/usr/bin/env node
// Local filesystem transport adapter. Reuses original learned weights and generate().
import fs from 'node:fs/promises';
import path from 'node:path';
import {fileURLToPath} from 'node:url';
import {Atlas,generate} from '../dist/atlas.js';
const root=path.resolve(path.dirname(fileURLToPath(import.meta.url)),'..');
const args=process.argv.slice(2);let prompt,mode='full',seed=42,tokens=24,trace=false,manifestFile=path.join(root,'dist/models/atlas-tiny.json');
for(let i=0;i<args.length;i++){
 const a=args[i];
 if(a==='--help'){console.log('Usage: node scripts/run.mjs "Hello" [--mode full|stream] [--seed 42] [--tokens 24] [--trace] [--manifest path]');process.exit(0);}
 if(a==='--mode')mode=args[++i];else if(a==='--seed')seed=Number(args[++i]);else if(a==='--tokens')tokens=Number(args[++i]);else if(a==='--manifest')manifestFile=path.resolve(args[++i]);else if(a==='--trace')trace=true;else if(a.startsWith('--'))throw Error('Unknown option: '+a);else if(prompt===undefined)prompt=a;else throw Error('Quote a multiword prompt');
}
if(prompt===undefined)prompt='Hello';if(!['full','stream'].includes(mode)||!Number.isInteger(seed)||seed<0||seed>4294967295||!Number.isInteger(tokens)||tokens<1||tokens>1000)throw Error('Invalid mode, seed, or token limit');
const manifest=JSON.parse(await fs.readFile(manifestFile,'utf8'));
const parent=path.dirname(manifestFile);
const allowed=new Map(manifest.tensors.filter(t=>t.shardUrl).map(t=>[t.shardUrl,path.join(parent,path.basename(t.shardUrl))]));
globalThis.fetch=async(url,{signal}={})=>{if(signal?.aborted)throw new DOMException('Stopped','AbortError');const file=allowed.get(url);if(!file)throw Error('Unexpected local tensor URL: '+url);return new Response(await fs.readFile(file));};
const total=manifest.tensors.reduce((a,t)=>a+t.length,0),budget=mode==='full'?total:Math.max(...manifest.tensors.map(t=>t.length));const atlas=new Atlas(manifest,{budget,transport:'shard'});
let output='';const result=await generate(atlas,prompt,{mode,seed,tokens,onToken:t=>{output+=/^[.,!?]$/.test(t)?t:(output?' ':'')+t;}});
console.log(output||(result.tokens===0?'[immediate end token]':''));
if(trace)console.log(JSON.stringify({model:manifest.model,revision:manifest.revision,prompt,seed,mode,tokens:result.tokens,acceptedBytes:atlas.downloaded,peakRetainedBytes:atlas.peak,cacheHits:atlas.hits,trace:atlas.trace},null,2));
