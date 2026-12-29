import torch
from torch import nn
import torch.nn.functional as F
V,D,L,H,T=4096,128,7,4,256
class Block(nn.Module):
    def __init__(self):
        super().__init__()
        self.n1=nn.LayerNorm(D); self.n2=nn.LayerNorm(D)
        self.qkv=nn.Linear(D,3*D,bias=False); self.o=nn.Linear(D,D,bias=False)
        self.up=nn.Linear(D,4*D,bias=False); self.down=nn.Linear(4*D,D,bias=False)
    def forward(self,x):
        b,t,d=x.shape
        q,k,v=self.qkv(self.n1(x)).reshape(b,t,3,H,D//H).permute(2,0,3,1,4).unbind(0)
        x=x+self.o(F.scaled_dot_product_attention(q,k,v,is_causal=True).transpose(1,2).reshape(b,t,d))
        return x+self.down(F.gelu(self.up(self.n2(x)),approximate='tanh'))
class Atlas(nn.Module):
    def __init__(self):
        super().__init__()
        self.emb=nn.Embedding(V,D); self.pos=nn.Embedding(T,D)
        self.blocks=nn.ModuleList(Block() for _ in range(L)); self.norm=nn.LayerNorm(D)
    def forward(self,ids):
        x=self.emb(ids)+self.pos(torch.arange(ids.shape[1],device=ids.device))
        for block in self.blocks: x=block(x)
        return F.linear(self.norm(x),self.emb.weight)
if __name__=='__main__':
    m=Atlas(); n=sum(p.numel() for p in m.parameters())
    print(n,n*4); assert n*4<=8000000
    assert m(torch.zeros(1,8,dtype=torch.long)).shape==(1,8,V)
