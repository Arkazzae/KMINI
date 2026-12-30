"""Shared-weight field updates over soft spans. Supports a single existing KMINI encoder."""
import os,sys,math,copy,types
from pathlib import Path
import numpy as np
import torch
from torch import nn
import torch.nn.functional as F
from safetensors.torch import load_file
D17=(Path(__file__).resolve().parents[2]/'offline')
W17=Path(os.environ.get('KMINI17_RUN',D17/'runs/unfreeze-v17'))
E17=Path(os.environ.get('KMINI17_BASE',D17/'runs/mine-v16-6-export/KMINI-37.33M-v16.6-research'))
sys.path.insert(0,str(E17/'k2/mine166'))
from offline166 import Offline166
from runtime166 import decide
from features161 import value_at,assemble
from schema14 import inputs,as_json,parse_span
from model import rotary
def count(root):
    seen=set();params=set();encs=set()
    def visit(o):
        if id(o) in seen or o is None:return
        seen.add(id(o))
        if o.__class__.__name__=='Encoder':encs.add(id(o))
        if isinstance(o,nn.Parameter):params.add((o.data_ptr(),o.numel()));return
        if isinstance(o,torch.Tensor) or type(o) in (str,int,float,bool,type,types.FunctionType,types.ModuleType):return
        if isinstance(o,(tuple,list)):seq=o
        elif isinstance(o,dict):seq=o.values()
        elif hasattr(o,'__dict__'):seq=vars(o).values()
        else:return
        for c in seq:visit(c)
    visit(root)
    return sum(k for p,k in params),len(encs)
def backbone(device):
    m=Offline166(E17,device=device)
    assert m.config['margin']==1.0 and count(m)==(37330921,1)
    # The locked threshold makes the v16.6 value-edit path an exact no-op.
    del m.head,m.loop
    assert count(m)==(37056501,1)
    m.model.requires_grad_(False)
    m.model.base.requires_grad_(False)
    return m

class Pointer(nn.Module):
    def __init__(self):
        super().__init__()
        self.encode=nn.Sequential(nn.LayerNorm(384),nn.Linear(384,96),nn.Tanh())
        self.mix=nn.Linear(96*3+4,96)
        self.update=nn.GRUCell(96*2,96)
        self.delta=nn.Linear(96,192)
        self.key=nn.Linear(384,192)
        self.keep=nn.Linear(96,2)
        self.cls=nn.Linear(96,3)
        self.scale=nn.Parameter(torch.tensor(-.5))
        nn.init.zeros_(self.delta.weight);nn.init.zeros_(self.delta.bias)
        nn.init.zeros_(self.cls.weight);nn.init.zeros_(self.cls.bias)
    def forward(self,transfer,h,pos,lens,tags,en):
        b,n,_=h.shape;f=pos.shape[1]
        fields=h.gather(1,pos[:,:,None].expand(-1,-1,384))
        def att(q,k):
            q=q.reshape(b,f,2,96).transpose(1,2)
            k=k.reshape(b,n,2,96).permute(0,2,3,1)
            return (q@k).transpose(1,2)/math.sqrt(96)
        base=att(transfer.field(fields),transfer.word(h))
        boolean=transfer.boolean(fields)
        # 0 is an omitted field. Index n is the independent KEEP decision.
        mask=torch.zeros((b,f,n),dtype=torch.bool,device=h.device)
        mask.scatter_(-1,en,True);mask[:,:,0]=True
        allow=torch.where(en[:,:,:1]>0,mask,torch.arange(n,device=h.device)[None,None,:]<lens[:,None,None])
        u=self.encode(h);keys=self.key(h)
        state=u.gather(1,pos[:,:,None].expand(-1,-1,96));real=tags.ne(0).unsqueeze(-1)
        path=[]
        for i in range(3):
            logits=self.scale.exp()*base+att(self.delta(state),keys)
            z=torch.cat((logits.masked_fill(~allow[:,:,None,:],-1.e5),self.keep(state).unsqueeze(-1)),-1)
            cl=boolean+self.cls(state)
            path.append((z,cl))
            if i==2:break
            prob=z.softmax(-1)
            reads=(prob[:,:,:,:n].reshape(b,2*f,n)@u).reshape(b,f,192)
            # Other fields receive only predicted context. No teacher forcing.
            msg=self.mix(torch.cat([state,reads,prob[:,:,:,-1].mean(2,keepdim=True),cl.softmax(-1)],-1)).tanh()*real
            others=(msg.sum(1,keepdim=True)-msg)/(real.sum(1,keepdim=True)-1).clamp_min(1)
            update=torch.cat([msg,others],-1)
            state=self.update(update.reshape(-1,192),state.reshape(-1,96)).reshape(b,f,96)
        return path
class Readout(nn.Module):
    def __init__(self,teacher,depth=0):
        super().__init__()
        self.ptr=Pointer()
        blocks=teacher.base.enc.blocks
        self.extra=nn.ModuleList()
        for i in range(depth):
            new=copy.deepcopy(blocks[(len(blocks)-depth+i)%len(blocks)]).requires_grad_(True)
            nn.init.zeros_(new.o.weight);nn.init.zeros_(new.w3.weight)
            self.extra.append(new)
    def forward(self,net,ids,pos,lens,tags,en):
        h=net.hidden(ids)
        if self.extra:
            c=net.base.enc.c
            cs=rotary(ids.shape[1],c.dim//c.heads,c.rope_theta,ids.device)
            valid=ids.ne(0)[:,None,None,:]
            with torch.autocast(device_type=ids.device.type,dtype=torch.bfloat16,enabled=ids.is_cuda,cache_enabled=False):
                for block in self.extra:h=block(h,valid,*cs)
        return self.ptr(net,h.float(),pos,lens,tags,en)
def apply_weights(m,readout,path):
    d=load_file(str(path),device='cpu')
    readout.load_state_dict({k[5:]:v for k,v in d.items() if k.startswith('head.')},strict=True)
    enc={k[4:]:v for k,v in d.items() if k.startswith('enc.')}
    if enc:m.model.base.enc.load_state_dict(enc,strict=True)
    readout.eval()
