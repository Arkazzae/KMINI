"""Shared UTF-8 argument writer with marginal copy and generation probabilities."""
from features18 import *
import math
from torch import nn
import torch.nn.functional as F
DIM=192
HEADS=4

def split(x):
    return x.view(x.size(0),x.size(1),HEADS,DIM//HEADS).transpose(1,2)
def join(x):
    return x.transpose(1,2).reshape(x.size(0),-1,DIM)
def attention(q,k,v,attn_mask=None,is_causal=False):
    # ROCm failed in BmmBackward on bfloat16. Limit mixed precision to linear projections.
    with torch.autocast(device_type=q.device.type,enabled=False):
        score=(q.float().contiguous()@k.float().transpose(-1,-2).contiguous())/math.sqrt(q.size(-1))
        if is_causal:
            attn_mask=torch.ones((q.size(-2),k.size(-2)),device=q.device,dtype=torch.bool).tril()
        if attn_mask is not None:score=score.masked_fill(~attn_mask,-1e5)
        return score.softmax(-1)@v.float().contiguous()
class Step(nn.Module):
    def __init__(self):
        super().__init__()
        self.norm=nn.LayerNorm(DIM)
        self.qkv=nn.Linear(DIM,3*DIM)
        self.proj=nn.Linear(DIM,DIM)
        self.query=nn.Sequential(nn.LayerNorm(DIM),nn.Linear(DIM,DIM))
        self.kv=nn.Linear(DIM,DIM*2)
        self.read=nn.Linear(DIM,DIM)
        self.ff=nn.Sequential(nn.LayerNorm(DIM),nn.Linear(DIM,DIM*3),nn.GELU(),
                              nn.Linear(DIM*3,DIM))
    def memory(self,h):
        return tuple(split(v) for v in self.kv(h).chunk(2,-1))
    def forward(self,x,kv,mask,past=None):
        q,k,v=map(split,self.qkv(self.norm(x)).chunk(3,-1))
        if past is not None:k,v=(torch.cat((old,z),2) for old,z in zip(past,(k,v)))
        out=attention(q,k,v,is_causal=(past is None))
        x=x+self.proj(join(out))
        out=attention(split(self.query(x)),*kv,attn_mask=mask)
        x=x+self.read(join(out))
        return x+self.ff(x),(k,v)

class Writer18(nn.Module):
    def __init__(self):
        super().__init__()
        self.byte=nn.Embedding(VOCAB,48,padding_idx=0)
        self.obs=nn.Linear(48*5,DIM)
        self.history=nn.Linear(48,DIM)
        self.kind=nn.Embedding(32,DIM)
        self.place=nn.Embedding(5,DIM,padding_idx=0)
        self.offset=nn.Embedding(SRC,DIM)
        self.time=nn.Embedding(LIMIT,DIM)
        self.field=nn.Sequential(nn.LayerNorm(384),nn.Linear(384,DIM))
        self.word=nn.Sequential(nn.LayerNorm(384),nn.Linear(384,DIM))
        self.norm=nn.LayerNorm(DIM)
        self.blocks=nn.ModuleList(Step() for _ in range(3))
        self.final=nn.LayerNorm(DIM)
        self.key=nn.Linear(DIM,96,bias=False)
        self.ptr=nn.Linear(DIM,96)
        self.head=nn.Linear(DIM,VOCAB+1)
        nn.init.normal_(self.offset.weight,std=.10)
        nn.init.normal_(self.time.weight,std=.15)
        nn.init.normal_(self.kind.weight,std=.25)
        nn.init.normal_(self.place.weight,std=.25)
    def encode(self,h,f,s):
        # The features of the answer field are independent of any previous output.
        fld=self.field(h[f[:,0]].float())+self.kind(f[:,1])
        typ=s[:,:,2];id=s[:,:,1]
        z=self.word(h[s[:,:,0]].float())
        b,n,_=z.shape
        char=F.pad(self.byte(id),(0,0,2,2))
        context=torch.cat([char[:,i:i+n] for i in range(5)],-1)
        enc=self.norm(z+self.obs(context)+self.place(typ)+self.offset.weight[:n])
        mask=typ.ne(0)[:,None,None,:]
        copy=id.ge(OFF)[:,None,:]
        return fld,tuple(block.memory(enc) for block in self.blocks),mask,self.key(enc).transpose(1,2),copy,id
    def decode(self,info,prefix,at=0,past=None):
        fld,mem,mask,keys,copy,ids=info
        x=self.history(self.byte(prefix))+fld[:,None]+self.time.weight[at:at+prefix.size(1)]
        stack=[]
        for i,block in enumerate(self.blocks):
            x,kv=block(x,mem[i],mask,None if past is None else past[i])
            stack.append(kv)
        z=self.final(x)
        query=self.ptr(z)
        with torch.autocast(device_type=z.device.type,enabled=False):
            scores=(query.float()@keys.float())/math.sqrt(96)
        scores=scores.masked_fill(~copy,-1e5)
        raw=self.head(z).float()
        mass=raw[:,:,-1:].sigmoid()*copy.any(-1,keepdim=True)
        gen=raw[:,:,:-1].softmax(-1)*(1.-mass)
        ids=ids.long().unsqueeze(1).expand_as(scores)
        prob=gen.scatter_add(-1,ids,scores.softmax(-1)*mass)
        return prob,stack
    def forward(self,h,f,s,y):
        prefix=F.pad(y[:,:-1],(1,0),value=START)
        return self.decode(self.encode(h,f,s),prefix)[0]

def pick(info,idx):
    if isinstance(info,tuple):return tuple(pick(x,idx) for x in info)
    return info.index_select(0,idx)

@torch.inference_mode()
def generate(net,h,f,s):
    # Cache the self-attention keys and values and retire finished sequences.
    info=net.encode(h,f,s)
    b=len(f);dev=f.device
    cur=torch.full((b,1),START,dtype=torch.long,device=dev)
    seq=torch.zeros((b,LIMIT),dtype=torch.long,device=dev)
    confidence=torch.zeros((b,LIMIT,2),device=dev)
    idx=torch.arange(b,device=dev);cache=None
    for j in range(LIMIT):
        prob,cache=net.decode(info,cur,j,cache)
        top,ans=prob[:,0].topk(2,-1)
        confidence[idx,j]=top;seq[idx,j]=ans[:,0]
        more=(ans[:,0]!=EOS).nonzero().flatten()
        if not len(more):break
        cur=ans[more,:1];idx=idx[more]
        cache=pick(tuple(cache),more);info=pick(info,more)
    return seq,confidence

def objective(prob,y):
    mask=y.ne(PAD);n=mask.sum(-1).float().clamp_min(1.)
    nll=-(prob.gather(-1,y.long()[:,:,None]).squeeze(-1).clamp_min(1e-12).log()*mask).sum(-1)
    # Interpolate between per-byte and per-field emphasis.
    return (nll/n.sqrt()).mean(),nll.detach()
