"""Encode the first pass, before validation or thresholding, even for incomplete calls."""
from root15 import *
from runtime14 import combine,restore,Engine,torch,nn,F
def compact(first,tags,lens):
    r,z,c,a=first
    v,s=z.topk(2,-1)
    conf=(v[:,:,:,0]-v[:,:,:,1]).clamp(0,12)
    ix=torch.arange(z.size(3),device=z.device)
    hits=(a>0)&(ix>0)&(ix<lens[:,None,None,None])
    total=hits.sum(-1)
    beg=hits[:,:,0].int().argmax(-1)
    end=(hits[:,:,1]*ix).amax(-1)
    ptr=s[:,:,:,0]
    ptr=torch.where((tags>=5)[:,:,None],torch.stack([beg,end],-1),ptr)
    ptr=torch.where((tags==4)[:,:,None],torch.zeros_like(ptr),ptr)
    b,d=c.topk(2,-1)
    cl=torch.where(tags==4,d[:,:,0],0)
    conf=torch.where((tags==4)[:,:,None],(b[:,:,0]-b[:,:,1]).clamp(0,12).unsqueeze(-1),conf)
    info=torch.cat([ptr.float(),cl.unsqueeze(-1).float(),conf,(total*(tags>=5).unsqueeze(-1)).float()],-1)
    return r,info
def original(dev):
    return restore(BASE,TYPED/'typed.safetensors',V14/'adapter.safetensors',dev).requires_grad_(False)
