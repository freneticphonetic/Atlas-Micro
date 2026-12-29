import assert from 'node:assert/strict';
import fs from 'node:fs/promises';
import {Atlas,generate} from '../dist/atlas.js';
import {tokenize,seedToken} from '../src/tokenizer.mjs';
const manifest=JSON.parse(await fs.readFile(new URL('../dist/models/atlas-tiny.json',import.meta.url),'utf8'));
globalThis.fetch=async url=>new Response(await fs.readFile(new URL('../dist/'+url.replace(/^\.\//,''),import.meta.url)));
assert.equal(manifest.vocab.length,138);assert.equal(seedToken('Hello',manifest.vocab),43);assert.equal(seedToken('Hello 👋',manifest.vocab),43);
assert.deepEqual(tokenize('Hello 👋'),['hello']);assert.deepEqual(tokenize('HELLO!'),['hello','!']);assert.equal(seedToken('zzzzzz',manifest.vocab),0);
for(const [prompt,seed,expected] of [['Hello',42,', let part of a browser experiment.'],['Hello 👋',42,', let part of a browser experiment.'],['Hello',123,', not a learned laboratory.'],['Atlas',42,'is a small budget.']]){
 for(const mode of ['full','stream']){
  const a=new Atlas(manifest,{budget:mode==='full'?35328:20480,transport:'shard'});let output='';
  const result=await generate(a,prompt,{mode,seed,tokens:24,onToken:t=>{output+=/^[.,!?]$/.test(t)?t:(output?' ':'')+t;}});
  assert.equal(output,expected);assert.equal(a.peak,mode==='full'?35328:17664);
  if(prompt==='Hello'&&seed===42){assert.equal(result.tokens,8);assert.equal(a.downloaded,mode==='full'?35328:317952);}
  console.log('PASS',JSON.stringify({prompt,mode,seed,output,acceptedBytes:a.downloaded,peakRetainedBytes:a.peak}));
 }
}
