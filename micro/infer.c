/* Atlas Micro FP32 token-ID reference: original 7M and trained 32M.
 * Flat binary weights are in PyTorch model.state_dict() order.
 * Not optimized; use to establish parity before performance changes. */
#include <stdio.h>
#include <stdlib.h>
#include <stdint.h>
#include <math.h>
#define V 8192
#define T 256
static int D,L,H;
static float *w,*x,*y,*q,*a,*h,*logits;
static void norm(float *o,const float *s,const float *g,const float *b){
 double m=0,v=0;for(int i=0;i<D;i++)m+=s[i];m/=D;
 for(int i=0;i<D;i++){double z=s[i]-m;v+=z*z;}v=1.0/sqrt(v/D+1e-5);
 for(int i=0;i<D;i++)o[i]=(float)((s[i]-m)*v*g[i]+b[i]);
}
static void mat(float *o,const float *s,const float *p,int ni,int no){
 for(int j=0;j<no;j++){double z=0;for(int i=0;i<ni;i++)z+=(double)p[(size_t)j*ni+i]*s[i];o[j]=(float)z;}
}
int atlas_load(const char *path){
 FILE *f=fopen(path,"rb");if(!f)return 0;
 if(fseek(f,0,SEEK_END)){fclose(f);return 0;}
 long sz=ftell(f);if(sz<0||fseek(f,0,SEEK_SET)){fclose(f);return 0;}
 if(sz==7675392L*4L)D=256,L=7,H=4;
 else if(sz==32656384L*4L)D=512,L=9,H=8;
 else{fclose(f);return 0;}
 size_t nw=(size_t)sz/sizeof(float);
 w=malloc(nw*sizeof(float));
 x=calloc((size_t)T*D,sizeof(float));y=calloc((size_t)T*D,sizeof(float));
 q=calloc((size_t)T*3*D,sizeof(float));a=calloc((size_t)T*D,sizeof(float));
 h=calloc((size_t)4*D,sizeof(float));logits=calloc(V,sizeof(float));
 if(!w||!x||!y||!q||!a||!h||!logits){fclose(f);return 0;}
 size_t got=fread(w,sizeof(float),nw,f);int extra=fgetc(f);fclose(f);
 return got==nw&&extra==EOF;
}
float *atlas_forward(const int *ids,int n){
 if(n<1||n>T)return NULL;
 for(int t=0;t<n;t++){
  if(ids[t]<0||ids[t]>=V)return NULL;
  for(int i=0;i<D;i++)x[(size_t)t*D+i]=w[(size_t)ids[t]*D+i]+w[(size_t)V*D+(size_t)t*D+i];
 }
 const float *p=w+(size_t)(V+T)*D;
 for(int l=0;l<L;l++){
  const float *g=p,*b=p+D,*g2=p+2*D,*b2=p+3*D;p+=4*D;
  const float *qw=p;p+=(size_t)3*D*D;
  const float *ow=p;p+=(size_t)D*D;
  const float *up=p;p+=(size_t)4*D*D;
  const float *down=p;p+=(size_t)4*D*D;
  for(int t=0;t<n;t++){norm(y+(size_t)t*D,x+(size_t)t*D,g,b);mat(q+(size_t)t*3*D,y+(size_t)t*D,qw,D,3*D);}
  for(int t=0;t<n;t++)for(int k=0;k<H;k++){
   float scores[T],mx=-INFINITY;double sum=0;int width=D/H,off=k*width;
   for(int j=0;j<=t;j++){double z=0;for(int i=0;i<width;i++)z+=(double)q[(size_t)t*3*D+off+i]*q[(size_t)j*3*D+D+off+i];scores[j]=(float)(z/sqrt((double)width));if(scores[j]>mx)mx=scores[j];}
   for(int j=0;j<=t;j++){scores[j]=expf(scores[j]-mx);sum+=scores[j];}
   for(int i=0;i<width;i++){double z=0;for(int j=0;j<=t;j++)z+=(scores[j]/sum)*q[(size_t)j*3*D+2*D+off+i];a[(size_t)t*D+off+i]=(float)z;}
  }
  for(int t=0;t<n;t++){
   mat(y+(size_t)t*D,a+(size_t)t*D,ow,D,D);
   for(int i=0;i<D;i++)x[(size_t)t*D+i]+=y[(size_t)t*D+i];
   norm(y+(size_t)t*D,x+(size_t)t*D,g2,b2);mat(h,y+(size_t)t*D,up,D,4*D);
   for(int i=0;i<4*D;i++){float z=h[i];h[i]=0.5f*z*(1+tanhf(0.7978845608f*(z+0.044715f*z*z*z)));}
   mat(y+(size_t)t*D,h,down,4*D,D);
   for(int i=0;i<D;i++)x[(size_t)t*D+i]+=y[(size_t)t*D+i];
  }
 }
 norm(y,x+(size_t)(n-1)*D,p,p+D);mat(logits,y,w,D,V);return logits;
}
#ifndef ATLAS_LIBRARY
int main(int argc,char **argv){
 int ids[T];if(argc<3||argc-2>T||!atlas_load(argv[1]))return 1;
 for(int i=2;i<argc;i++){char *end;long v=strtol(argv[i],&end,10);if(*end||v<0||v>=V)return 2;ids[i-2]=(int)v;}
 float *z=atlas_forward(ids,argc-2);if(!z)return 3;
 for(int i=0;i<V;i++)printf("%.9g\n",z[i]);
 return 0;
}
#endif
