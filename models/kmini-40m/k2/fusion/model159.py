"""Symmetric listwise scoring and absolute evidence for field correctness."""
import torch
from torch import nn
from torch.nn import functional as F
class Judge(nn.Module):
    def __init__(self):
        super().__init__()
        def project():
            return nn.Sequential(nn.LayerNorm(384),nn.Dropout(.25),nn.Linear(384,48),nn.SiLU())
        self.slot=project()
        self.value=project()
        self.raw=nn.Sequential(nn.Linear(128,144),nn.SiLU(),nn.Dropout(.08),nn.Linear(144,80),nn.SiLU())
        self.mix=nn.Sequential(nn.Linear(224,144),nn.SiLU(),nn.Dropout(.18),nn.Linear(144,80),nn.SiLU())
        self.output=nn.Sequential(nn.Linear(400,128),nn.SiLU(),nn.Dropout(.13),nn.Linear(128,2))
        self.fast=nn.Linear(80,2)
    def forward(self,features,fields,reps,mask):
        f=self.raw(features.float())
        a=self.slot(fields.float())[:,None,:].expand(-1,f.shape[1],-1)
        b=self.value(reps.float())
        j=self.mix(torch.cat([f,a,b,a*b],dim=-1))
        m=mask[:,:,None]
        high=j.masked_fill(~m,-1.e4).amax(1,keepdim=True)
        mean=(j*m).sum(1,keepdim=True)/m.sum(1,keepdim=True).clamp_min(1)
        incumbent=(j*features[:,:,90:91].float()*m).sum(1,keepdim=True)
        z=self.output(torch.cat([j,j-high,j-mean,j-incumbent,f],dim=-1))+self.fast(f)
        return z.masked_fill(~m,-1.e4)
def objective(z,mask,y,w):
    # A missing target leaves all candidates negative in the second head.
    cls=torch.arange(mask.shape[-1],device=mask.device)
    want=cls[None,:].eq(y[:,None]);valid=y>=0
    loss=F.cross_entropy(z[:,:,0],y,reduction='none',ignore_index=-100)
    single=F.binary_cross_entropy_with_logits(z[:,:,1],want.float(),reduction='none')
    aux=(single*(1.+2.*want)*mask).sum(-1)/mask.sum(-1).clamp_min(1).sqrt()
    return (loss*w).sum()/(valid*w).sum().clamp_min(.01)+.4*(aux*w).sum()/w.sum().clamp_min(.01)
