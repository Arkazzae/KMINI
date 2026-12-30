"""Request-aware branch choice and contextual Boolean readout. No domains or labels."""
import math
import re
import torch
from torch import nn
import numpy as np
import torch.nn.functional as F

def features(text,tools):
    ts=re.findall(r"\w+",text.casefold())
    words=set(ts)
    a=np.zeros(15,np.float32)
    for t in tools:
        t=t.get('function',t);p=t['parameters'];props=p.get('properties') or {}
        n=max(1,len(props))
        v=[sum(f.get('type')==k for f in props.values()) for k in ('string','integer','number','boolean','object','array')]
        en=sum(bool(f.get('enum')) for f in props.values())
        desc=sum(bool(f.get('description')) for f in props.values())
        keys=[set(re.findall(r"\w+",k.lower().replace('_',' '))) for k in props]
        a+=np.asarray([len(props)/10,len(p.get('required') or [])/10,len(p.get('required') or [])/n,
                       en/n,desc/n,sum(bool(x & words) for x in keys)/n,sum(x<=words for x in keys)/n,
                       min(2.,len(ts)/(5*n)),len(t.get('description','').split())/24]+[x/5 for x in v],np.float32)
    return list(a/len(tools))+[len(ts)/64,len(text)/320,sum(t.isdigit() for t in ts)/10,
             sum(c.isdigit() for c in text)/40,sum(c.isupper() for c in text)/20,
             len(words)/50,sum(not (c.isalnum() or c.isspace()) for c in text)/24]

class Switch(nn.Module):
    def __init__(self):
        super().__init__()
        self.net=nn.Sequential(nn.Linear(22,24),nn.SiLU(),nn.Linear(24,12),nn.SiLU(),nn.Linear(12,1))
    def forward(self,x):return self.net(x).flatten()

class Binary(nn.Module):
    def __init__(self):
        super().__init__()
        self.pre=nn.LayerNorm(384)
        self.words=nn.Linear(384,48)
        self.query=nn.Linear(384,16)
        self.mix=nn.Sequential(nn.Linear(80,40),nn.SiLU(),nn.Dropout(.10),nn.Linear(40,2))
    def forward(self,h,pos,length):
        h=self.pre(h)
        b,n,_=h.shape
        idx=torch.arange(b,device=h.device)
        q=self.query(h[idx,pos.long()])
        z=self.words(h)
        keep=torch.arange(n,device=h.device)[None,:]<length[:,None]
        # Two key banks. The first is field-conditioned, the second is a learned token signal.
        weights=((z[:,:,:16]*q[:,None]).sum(-1)*.25+z[:,:,16]).masked_fill(~keep,-1.e4).softmax(-1)
        w=(weights[:,:,None]*z[:,:,16:]).sum(1)
        return self.mix(torch.cat([w,z[idx,pos.long(),16:],q],1))

def question(card,name):
    t=card.get('function',card)
    spec=t['parameters']['properties'][name]
    return dict(name=t['name'],description=t.get('description',''),parameters=dict(type='object',properties={name:spec},required=[name]))
