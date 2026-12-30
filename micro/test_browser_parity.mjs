/* Node.js numerical parity against actual preserved PyTorch logits.
   Avoid node-specific model implementation differences: use the exact browser module. */
import fs from 'node:fs';
import {loadFlat,forward} from './inference-reference.mjs';
const [weights,fixtures,report]=process.argv.slice(2);
if(!weights||!fixtures||!report)throw Error('usage: node test_browser_parity.mjs weights.bin fixtures.json report.json');
const binary=fs.readFileSync(weights);
const floats=new Float32Array(binary.buffer,binary.byteOffset,binary.byteLength/4);
const meta=loadFlat(floats),tests=JSON.parse(fs.readFileSync(fixtures,'utf8'));
const records=[];
for(const test of tests.cases){
  loadFlat(floats);
  const cold=forward(test.ids);
  loadFlat(floats);
  let z;
  for(let n=1;n<=test.ids.length;n++)z=forward(test.ids.slice(0,n));
  if(z.some((v,i)=>v!==cold[i]))throw Error('Incremental prefix cache differs from cold forward');
  const target=test.logits;
  if(z.length!==target.length)throw Error('vocabulary mismatch');
  let max=0;
  for(let i=0;i<z.length;i++){
    if(!Number.isFinite(z[i]))throw Error('non-finite logit');
    max=Math.max(max,Math.abs(z[i]-target[i]));
  }
  let greedy=0;
  for(let i=1;i<z.length;i++)if(z[i]>z[greedy])greedy=i;
  const pass=max<=tests.atol&&greedy===test.greedy;
  records.push({ids:test.ids,max_abs_logit_error:max,greedy_equal:greedy===test.greedy,pass});
}
const result={architecture:meta,atol:tests.atol,cases:records,passed:records.every(x=>x.pass)};
fs.writeFileSync(report,JSON.stringify(result,null,2));
console.log(JSON.stringify(result,null,2));
if(!result.passed)process.exitCode=1;
