"""Conditional autoregressive character model with a joint vocabulary and source pointer."""
import math,torch
from torch import nn
import torch.nn.functional as F
from codec156 import START,EOS,LENGTH
H=128
class Attention(nn.Module):
    def __init__(self,cross=False):
        super().__init__()
        self.norm=nn.LayerNorm(H)
        self.cross=cross
        if cross:
            self.q=nn.Linear(H,H)
            self.kv=nn.Linear(H,2*H)
        else:self.qkv=nn.Linear(H,3*H)
        self.out=nn.Linear(H,H)
    def forward(self,x,source=None,mask=None,rope=None,causal=False):
        h=self.norm(x);b,l,_=h.shape
        def heads(v):return v.view(b,-1,4,32).transpose(1,2)
        if self.cross:q=self.q(h);k,v=self.kv(source).chunk(2,-1)
        else:q,k,v=self.qkv(h).chunk(3,-1)
        q,k,v=map(heads,(q,k,v))
        if rope is not None:
            c,s=rope
            def rot(a):
                lo,hi=a.chunk(2,-1)
                return torch.cat([lo*c-hi*s,lo*s+hi*c],-1)
            q,k=rot(q),rot(k)
        a=F.scaled_dot_product_attention(q,k,v,attn_mask=mask,is_causal=causal)
        return x+self.out(a.transpose(1,2).reshape(b,l,H))
class Layer(nn.Module):
    def __init__(self,cross=False):
        super().__init__()
        self.att=Attention()
        self.cross=Attention(True) if cross else None
        self.ff=nn.Sequential(nn.LayerNorm(H),nn.Linear(H,H*3),nn.GELU(),nn.Dropout(.08),nn.Linear(H*3,H))
    def forward(self,x,mask,source=None,rope=None):
        x=self.att(x,mask=mask if source is None else None,rope=rope,causal=source is not None)
        if self.cross is not None:x=self.cross(x,source=source,mask=mask)
        return x+self.ff(x)
class Speller(nn.Module):
    def __init__(self):
        super().__init__()
        self.emb=nn.Embedding(106,48,padding_idx=0)
        self.group=nn.Linear(48*3,H)
        self.mix=nn.Sequential(nn.LayerNorm(3*H),nn.Linear(3*H,H),nn.GELU(),nn.Linear(H,H))
        self.encoded=nn.ModuleList(Layer() for _ in range(3))
        self.norm=nn.LayerNorm(H)
        self.tag=nn.Linear(H,3)
        self.positions=nn.Parameter(torch.randn(LENGTH,H)*.24)
        self.input=nn.Linear(48,H)
        self.decoded=nn.ModuleList(Layer(True) for _ in range(2))
        self.tnorm=nn.LayerNorm(H)
        self.word=nn.Linear(H,97)
        self.query=nn.Linear(H,64)
        self.key=nn.Linear(H,3*64)
        w=torch.arange(100)[:,None]*(1000.**(-torch.arange(16)[None,:]/16.))
        self.register_buffer('cos',w.cos(),persistent=False)
        self.register_buffer('sin',w.sin(),persistent=False)
    def encode(self,ids):
        b,n=ids.shape
        assert n%3==0
        src=self.emb(ids).reshape(b,n//3,-1)
        x=self.group(src)
        mask=ids.view(b,-1,3).ne(0).any(2)[:,None,None,:]
        pre=F.pad(x,(0,0,1,1))
        x=x+self.mix(torch.cat([pre[:,:-2],x,pre[:,2:]],-1))
        rope=self.cos[:n//3].to(x.dtype),self.sin[:n//3].to(x.dtype)
        for block in self.encoded:x=block(x,mask,rope=rope)
        h=self.norm(x)
        return self.tag(h[:,0]).float(),(h,mask,self.key(h).view(b,n,64),((ids<1)|(ids>95))[:,None,:])
    def decode(self,token,state):
        h,mask,keys,block=state
        x=self.input(self.emb(token))
        x=x+self.positions[:token.shape[1]].to(x.dtype)
        for layer in self.decoded:x=layer(x,mask,h)
        x=self.tnorm(x)
        logits=self.word(x).float()
        copy=(self.query(x)@keys.transpose(1,2)).float()/8.
        return torch.cat([logits,copy.masked_fill(block,-1.e4)],-1)
    def forward(self,ids,target):
        tags,state=self.encode(ids)
        prev=F.pad(target[:,:-1],(1,0),value=START)
        return tags,self.decode(prev,state)
def objective(ids,target,flags,output):
    tags,logits=output
    weight=torch.where(flags==2,.7,1.4)
    ce=(F.cross_entropy(tags,flags,reduction='none')*weight).mean()
    direct=logits[:,:,:97].gather(-1,target[:,:,None])
    same=ids[:,None,:].eq(target[:,:,None])
    positive=torch.cat([direct,logits[:,:,97:].masked_fill(~same,-1.e4)],-1)
    nll=logits.logsumexp(-1)-positive.logsumexp(-1)
    seen=target.ne(0)
    row=(nll*seen).sum(-1)/seen.sum(-1).clamp_min(1)
    return torch.stack([ce,row.mean()])
@torch.inference_mode()
def generate(net,x,minimum=-5.):
    # A shared global threshold on the model's rewrite score, never on a domain name.
    with torch.autocast(device_type=x.device.type,dtype=torch.bfloat16,enabled=x.is_cuda,cache_enabled=False):
        tag,state=net.encode(x)
        score=tag[:,2]-tag[:,:2].logsumexp(-1)
        ix=(score>=minimum).nonzero().flatten()
        if ix.numel()==0:return []
        state=tuple(v.index_select(0,ix) for v in state)
        ids=x.index_select(0,ix);b=len(ids)
        prev=torch.full((b,1),START,dtype=torch.long,device=x.device)
        lp=torch.zeros(b,device=x.device)
        stop=torch.zeros(b,device=x.device,dtype=torch.bool)
        for step in range(LENGTH):
            p=net.decode(prev,state)[:,-1].softmax(-1)
            q=p[:,:97].clone()
            q.scatter_add_(1,ids.clamp(max=96),p[:,97:])
            q[:,0]=0
            value,tok=q.max(-1)
            lp+=torch.where(stop,0.,value.clamp_min(1.e-20).log())
            stop|=tok.eq(EOS)
            prev=torch.cat([prev,tok[:,None]],1)
            if step>=7 and step%4==3 and stop.all():break
        return list(zip(ix.tolist(),prev[:,1:].tolist(),score[ix].tolist(),lp.tolist()))
