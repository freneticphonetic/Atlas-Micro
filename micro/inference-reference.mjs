/* Atlas Micro reference FP32 engine (7M/32M), shared by browser and Node parity.
   Weight layout is unmodified PyTorch state_dict order, exported by export_reference.py.
   No trained values are changed. Deliberately not a fast inference backend. */
const V=8192;
let T=256;
let W=null,D=0,L=0,H=0;
let previous=[],cache=[],last=null;
function reset(){previous=[];cache=[];last=null;}
export function loadFlat(weights) {
  if (!(weights instanceof Float32Array)) throw Error("Expected Float32Array");
  T=256;
  if (weights.length===7675392) {D=256;L=7;H=4;}
  else if (weights.length===32656384) {D=512;L=9;H=8;}
  else if (weights.length===34622464) {D=512;L=9;H=8;T=4096;}
  else throw Error("Unsupported FP32 weight count: "+weights.length);
  W=weights;reset();
  return {vocab_size:V,hidden_size:D,num_hidden_layers:L,num_attention_heads:H,max_position_embeddings:T,parameters:W.length};
}
export function architecture(){return W?{D,L,H,V,T,parameters:W.length}:null;}
function norm(s,g,b){
  let mean=0,variance=0;
  for(let i=0;i<D;i++)mean+=s[i];
  mean/=D;
  for(let i=0;i<D;i++){const z=s[i]-mean;variance+=z*z;}
  const inv=1/Math.sqrt(variance/D+1e-5);
  const o=new Float32Array(D);
  for(let i=0;i<D;i++)o[i]=(s[i]-mean)*inv*W[g+i]+W[b+i];
  return o;
}
function mat(s,p,n){
  const o=new Float32Array(n),ni=s.length;
  for(let j=0;j<n;j++){
    let v=0,off=p+j*ni;
    for(let i=0;i<ni;i++)v+=s[i]*W[off+i];
    o[j]=v;
  }
  return o;
}
export function forward(ids){
  if(!W)throw Error("Load FP32 weights first");
  if(!Array.isArray(ids)||ids.length<1||ids.length>T)throw Error("Token count must be 1.."+T);
  for(const id of ids)if(!Number.isInteger(id)||id<0||id>=V)throw Error("Invalid token ID");
  if(previous.length>ids.length||previous.some((id,i)=>id!==ids[i]))reset();
  const start=previous.length;
  if(start===ids.length&&last)return last.slice();
  let x=ids.slice(start).map((id,t)=>Float32Array.from({length:D},(_,i)=>W[id*D+i]+W[V*D+(t+start)*D+i]));
  let p=(V+T)*D;
  for(let l=0;l<L;l++){
    let g=p,b=p+D,g2=p+2*D,b2=p+3*D;p+=4*D;
    let qw=p;p+=3*D*D;let ow=p;p+=D*D;let up=p;p+=4*D*D;let down=p;p+=4*D*D;
    const q=cache[l]??(cache[l]=[]);
    for(const s of x)q.push(mat(norm(s,g,b),qw,3*D));
    const next=[];
    for(let t=start;t<ids.length;t++){
      const attention=new Float32Array(D);
      for(let k=0;k<H;k++){
        const width=D/H,off=k*width,scores=new Float64Array(t+1);
        let mx=-Infinity,sum=0;
        for(let j=0;j<=t;j++){
          let z=0;
          for(let i=0;i<width;i++)z+=q[t][off+i]*q[j][D+off+i];
          scores[j]=z/Math.sqrt(width);if(scores[j]>mx)mx=scores[j];
        }
        for(let j=0;j<=t;j++){scores[j]=Math.exp(scores[j]-mx);sum+=scores[j];}
        for(let i=0;i<width;i++){
          let z=0;
          for(let j=0;j<=t;j++)z+=(scores[j]/sum)*q[j][2*D+off+i];
          attention[off+i]=z;
        }
      }
      const attnOut=mat(attention,ow,D);
      const y=new Float32Array(D);
      for(let i=0;i<D;i++)y[i]=x[t-start][i]+attnOut[i];
      const pre=mat(norm(y,g2,b2),up,4*D);
      for(let i=0;i<pre.length;i++){
        const z=pre[i];
        pre[i]=0.5*z*(1+Math.tanh(0.7978845608*(z+0.044715*z*z*z)));
      }
      const ff=mat(pre,down,D);
      for(let i=0;i<D;i++)y[i]+=ff[i];
      next.push(y);
    }
    x=next;
  }
  last=mat(norm(x.at(-1),p,p+D),0,V);
  previous=ids.slice();
  return last.slice();
}
