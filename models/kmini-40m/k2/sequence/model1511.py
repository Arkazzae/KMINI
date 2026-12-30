"""Second reading for homogeneous collections with learned row and element boundaries."""
from pathlib import Path
import sys,copy,math
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'fusion'))
from runtime159 import *
from model import rotary
from shape15 import shape
from model14 import nn,F,torch
from lists1511 import project,position_labels,decode_list
from safetensors.torch import load_file,save_file
def input_features(pack):
    n=len(pack[0]);f=np.zeros((n,16),np.float32)
    a=np.asarray(shape(pack))
    f[:len(a),:9]=((np.maximum(a-1,0)[:,None]>>np.arange(9))&1)
    for i,(l,r) in enumerate(pack[5][1:],1):
        token=pack[6][l:r]
        f[i,9:]=[int(token in group) for group in ('[]','()','{}','.,','+-','"\'',';|')]
    return f
class Sequence(nn.Module):
    def __init__(self,writer):
        super().__init__()
        object.__setattr__(self,'base',writer.base)
        self.deltas=copy.deepcopy(writer.deltas).requires_grad_(True)
        self.special=nn.Parameter(writer.special.detach().clone())
        self.letter=copy.deepcopy(writer.letter).requires_grad_(True)
        self.extra=nn.Linear(7,384,bias=False);nn.init.zeros_(self.extra.weight)
        self.mark=nn.Linear(6,384,bias=False);nn.init.zeros_(self.mark.weight)
        self.rep_field=copy.deepcopy(writer.rep_field).requires_grad_(True)
        self.rep_word=copy.deepcopy(writer.rep_word).requires_grad_(True)
        self.row=nn.Linear(384,64);self.start=nn.Linear(384,64)
        self.flag=nn.Sequential(nn.LayerNorm(384),nn.Linear(384,96),nn.SiLU(),nn.Linear(96,3))
        self.local=nn.Sequential(nn.Linear(6,32),nn.SiLU(),nn.Linear(32,3))
        nn.init.zeros_(self.local[-1].weight);nn.init.zeros_(self.local[-1].bias)
    def forward(self,ids,pos,lens,flags,depth,feedback,observe):
        b,n=ids.shape;dev=ids.device;enc=self.base.enc
        f=pos.size(1)
        word=F.embedding(ids,torch.cat([self.special,enc.emb.weight[16:]]))
        mask=(torch.arange(n,device=dev)[None,:]<lens[:,None])&ids.gt(0)
        seen=observe[:,None,None,None]*depth.gt(0)[:,:,None,None]
        draft=feedback.transpose(2,3).clamp(-12.,12.)
        previous=torch.cat((draft/8.,draft.sigmoid()),-1)*seen
        feat=torch.cat([previous,depth[:,:,None,None].eq(2).expand(-1,-1,n,1),seen.expand(-1,-1,n,1)],-1)
        summ=previous.sum(1)*mask[:,:,None]
        inp=F.pad(summ,(0,2))
        tags=F.pad(torch.stack([depth.eq(1),depth.eq(2)],-1).float(),(4,0))
        extra=inp.scatter_add(1,pos[:,:,None].expand(-1,-1,6),tags)
        x=word+self.letter(flags[:,:,:9])+self.extra(flags[:,:,9:])+self.mark(extra)
        cos,sin=rotary(n,enc.c.dim//enc.c.heads,enc.c.rope_theta,dev)
        pad=ids.ne(0)[:,None,None,:]
        with torch.autocast(device_type=dev.type,dtype=torch.bfloat16,enabled=ids.is_cuda,cache_enabled=False):
            for i,block in enumerate(enc.blocks):
                update={}
                for j,name in enumerate(('qkv','o','w12','w3')):
                    w=getattr(block,name).weight
                    update[name+'.weight']=self.deltas[i*4+j](w)
                x=torch.func.functional_call(block,update,(x,pad,cos,sin))
            h=enc.norm(x).float()
        fields=h.gather(1,pos[:,:,None].expand(-1,-1,384))
        def att(query,key,heads):
            q=query(fields).view(b,-1,heads,64).transpose(1,2)
            k=key(h).view(b,n,heads,64).permute(0,2,3,1)
            return (q@k).transpose(1,2)/8.
        z=torch.cat([att(self.rep_field,self.rep_word,2)-3.,att(self.row,self.start,1)],2)
        return z+self.local(feat).transpose(2,3),self.flag(fields)
def load1511(writer,path,dev):
    m=Sequence(writer)
    m.load_state_dict(load_file(str(path)))
    return m.to(dev).eval()
def encode_lists(teacher,items,device):
    packs=[item[0] for item in items]
    data=inputs(packs);b,n=data[0].shape
    m=max(len(js) for _,js in items)
    positions=np.zeros((b,m),np.int64);depth=np.zeros_like(positions);idx=np.zeros_like(positions)
    flags=np.zeros((b,n,16),np.float32)
    for i,(p,js) in enumerate(items):
        flags[i,:len(p[0])]=input_features(p)
        for k,(j,d) in enumerate(js):
            positions[i,k]=p[1][j];depth[i,k]=d;idx[i,k]=j
    t=lambda x:torch.from_numpy(x).to(device)
    args=list(map(t,data))
    with torch.no_grad():
        raw=teacher(*args)[3]
        hints=raw.gather(1,t(idx)[:,:,None,None].expand(-1,-1,2,n))
    return args[0],t(positions),args[2],t(flags),t(depth),hints.half().float()
