/* Atlas Micro FP32 reference inference. Token IDs in, logits out. */
#include <stdio.h>
#include <stdlib.h>
#include <math.h>
#define D 256
#define V 8192
#define T 256
#define L 7
static float w[7675392], x[T][D], y[T][D], q[T][3*D], a[T][D], h[(4*D)], logits[V];
static void norm(float *o,const float *s,const float *g,const float *b){
 float m=0,v=0;for(int i=0;i<D;i++)m+=s[i];m/=D;
 for(int i=0;i<D;i++){float z=s[i]-m;v+=z*z;}v=1/sqrtf(v/D+1e-5f);
 for(int i=0;i<D;i++)o[i]=(s[i]-m)*v*g[i]+b[i];
}
static void mat(float *o,const float *s,const float *p,int ni,int no){
 for(int j=0;j<no;j++){float z=0;for(int i=0;i<ni;i++)z+=p[j*ni+i]*s[i];o[j]=z;}
}
int atlas_load(const char *path){FILE *f=fopen(path,"rb");if(!f)return 0;size_t n=fread(w,4,sizeof(w)/4,f);int extra=fgetc(f);fclose(f);return n==sizeof(w)/4&&extra==EOF;}
float *atlas_forward(const int *ids,int n){
 if(n<1||n>T)return NULL;
 for(int t=0;t<n;t++){if(ids[t]<0||ids[t]>=V)return NULL;for(int i=0;i<D;i++)x[t][i]=w[ids[t]*D+i]+w[V*D+t*D+i];}
 const float *p=w+V*D+T*D;
 for(int l=0;l<L;l++){
 const float *g=p,*b=p+D,*g2=p+2*D,*b2=p+3*D;p+=4*D;
 const float *qw=p;p+=3*D*D;const float *ow=p;p+=D*D;const float *up=p;p+=4*D*D;const float *down=p;p+=4*D*D;
 for(int t=0;t<n;t++){norm(y[t],x[t],g,b);mat(q[t],y[t],qw,D,3*D);}
 for(int t=0;t<n;t++)for(int k=0;k<4;k++){
 float s[T],mx=-INFINITY,sum=0;int off=k*(D/4);
 for(int j=0;j<=t;j++){float z=0;for(int i=0;i<(D/4);i++)z+=q[t][off+i]*q[j][D+off+i];s[j]=z/sqrtf((D/4));if(s[j]>mx)mx=s[j];}
 for(int j=0;j<=t;j++){s[j]=expf(s[j]-mx);sum+=s[j];}
 for(int i=0;i<(D/4);i++){float z=0;for(int j=0;j<=t;j++)z+=s[j]*q[j][2*D+off+i];a[t][off+i]=z/sum;}
 }
 for(int t=0;t<n;t++){mat(y[t],a[t],ow,D,D);for(int i=0;i<D;i++)x[t][i]+=y[t][i];norm(y[t],x[t],g2,b2);mat(h,y[t],up,D,(4*D));for(int i=0;i<(4*D);i++){float z=h[i];h[i]=0.5f*z*(1+tanhf(0.7978845608f*(z+0.044715f*z*z*z)));}mat(y[t],h,down,(4*D),D);for(int i=0;i<D;i++)x[t][i]+=y[t][i];}
 }
 norm(y[0],x[n-1],p,p+D);mat(logits,y[0],w,D,V);return logits;
}
#ifndef ATLAS_LIBRARY
int main(int argc,char **argv){int ids[T];if(argc<3||argc-2>T||!atlas_load(argv[1]))return 1;for(int i=2;i<argc;i++)ids[i-2]=atoi(argv[i]);float *z=atlas_forward(ids,argc-2);if(!z)return 2;for(int i=0;i<V;i++)printf("%.9g\n",z[i]);return 0;}
#endif
