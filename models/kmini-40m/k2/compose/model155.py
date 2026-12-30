"""Permutation-equivariant selection within each field, including omission."""
import torch
from torch import nn
class ChoiceNet(nn.Module):
    def __init__(self):
        super().__init__()
        def project():
            return nn.Sequential(nn.LayerNorm(384),nn.Dropout(.22),nn.Linear(384,48),nn.SiLU())
        self.slot=project()
        self.value=project()
        self.raw=nn.Sequential(nn.Linear(64,96),nn.SiLU(),nn.Linear(96,64),nn.SiLU())
        self.joint=nn.Sequential(nn.Linear(208,128),nn.SiLU(),nn.Dropout(.18),nn.Linear(128,64),nn.SiLU())
        self.output=nn.Sequential(nn.Linear(256,96),nn.SiLU(),nn.Dropout(.12),nn.Linear(96,1))
        self.fast=nn.Linear(64,1)
    def forward(self,features,fields,reps,mask):
        f=self.raw(features.float())
        a=self.slot(fields.float())[:,None,:].expand(-1,f.shape[1],-1)
        b=self.value(reps.float())
        joint=self.joint(torch.cat((a,b,a*b,f),-1))
        m=mask[:,:,None]
        high=joint.masked_fill(~m,-1.e4).amax(1,keepdim=True)
        mean=(joint*m).sum(1,keepdim=True)/m.sum(1,keepdim=True).clamp_min(1)
        score=self.output(torch.cat((joint,joint-high,joint-mean,f),-1))+self.fast(f)
        return score.squeeze(-1).masked_fill(~mask,-1.e4)
