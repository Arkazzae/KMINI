"""Frozen KMINI v13.1 with a LoRA cross-encoder, schema heads and a learned catalog selector."""
import sys,copy
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'typed'))
from typed_model import combine,TypedTokens,propose
from safetensors.torch import load_file,save_file
import torch
from torch import nn
import torch.nn.functional as F
from schema14 import *
from base14 import *

def style(c,t):
    v=t.get('parameters') or {}
    return (c.ids(t.get('description') or '')[:32]+c.ids(' '.join(split_name(k) for k in (v.get('properties') or {})))[:48]) or (1,)

class LowRank(nn.Module):
    def __init__(self,w,r):
        super().__init__()
        self.down=nn.Parameter(torch.randn(r,w.size(1))*.02)
        self.up=nn.Parameter(torch.zeros(w.size(0),r))
    def forward(self,w):
        return w+(self.up@self.down).to(w.dtype)
class Transfer(nn.Module):
    def __init__(self,base,r=8):
        super().__init__()
        object.__setattr__(self,'base',base)
        self.deltas=nn.ModuleList()
        self.path=[]
        for i,b in enumerate(base.enc.blocks):
            for name in ('qkv','o','w12','w3'):
                self.deltas.append(LowRank(getattr(b,name).weight,r))
                self.path.append((i,name))
        self.special=nn.Parameter(base.enc.emb.weight[:16].detach().clone())
        self.word=copy.deepcopy(base.word).requires_grad_(True)
        self.field=copy.deepcopy(base.field).requires_grad_(True)
        def mlp(d,k):
            return nn.Sequential(nn.LayerNorm(d),nn.Linear(d,128),nn.SiLU(),nn.Linear(128,k))
        self.rank=mlp(384,1);self.boolean=mlp(384,3)
        self.rep_field=nn.Linear(384,128);self.rep_word=nn.Linear(384,128)
        self.switch=mlp(768,1)
    def catalog(self,ids):
        mask=ids.ne(0)[:,:,None]
        e=self.base.enc.emb(ids)
        u=(e*mask).sum(1)/mask.sum(1).clamp_min(1)
        v=e.masked_fill(~mask,-1e5).amax(1)
        return torch.cat([F.normalize(u),F.normalize(v)],-1)
    def hidden(self,ids):
        enc=self.base.enc
        state={'emb.weight':torch.cat([self.special,enc.emb.weight[16:]])}
        for (i,k),a in zip(self.path,self.deltas):
            state[f'blocks.{i}.{k}.weight']=a(getattr(enc.blocks[i],k).weight)
        with torch.autocast(device_type=ids.device.type,dtype=torch.bfloat16,enabled=ids.is_cuda,cache_enabled=False):
            return torch.func.functional_call(enc,state,(ids,ids.ne(0))).float()
    def forward(self,ids,pos,lens,tags,en):
        b,n=ids.shape
        h=self.hidden(ids)
        fields=h.gather(1,pos[:,:,None].expand(-1,-1,384))
        def att(query,key,d):
            q=query(fields).view(b,-1,2,d).transpose(1,2)
            k=key(h).view(b,n,2,d).permute(0,2,3,1)
            return (q@k).transpose(1,2)/math.sqrt(d)
        score=self.rank(h[:,0]).squeeze(-1)
        z=att(self.field,self.word,96)
        ok=torch.arange(n,device=z.device)[None,None,:]<lens[:,None,None]
        mask=torch.zeros((b,pos.size(1),n),dtype=torch.bool,device=z.device)
        mask.scatter_(-1,en,True);mask[:,:,0]=True
        allow=torch.where(en[:,:,:1]>0,mask,ok)
        z=z.masked_fill(~allow[:,:,None,:],-1.e5)
        a=att(self.rep_field,self.rep_word,64)-3.
        return score,z,self.boolean(fields),a
def restore(folder,head,weights,device):
    base=combine(Path(folder)/'net.safetensors',head,device)
    net=Transfer(base).to(device)
    net.load_state_dict(load_file(str(weights)));return net.eval()
