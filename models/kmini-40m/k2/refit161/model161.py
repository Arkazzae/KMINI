"""One weight-tied refinement cell. No teacher modules or service-name features at inference."""
from features161 import SIDE,HIDDEN,OPTIONS
from torch import nn
import torch
from safetensors.torch import load_file
import torch.nn.functional as F
STEPS=3
D=96
class Loop161(nn.Module):
    def __init__(self):
        super().__init__()
        self.semantic=nn.Sequential(nn.LayerNorm(HIDDEN),nn.Linear(HIDDEN,48),nn.Tanh())
        self.content=nn.Sequential(nn.Linear(SIDE+48*4,160),nn.SiLU(),nn.Dropout(.10),nn.Linear(160,D),nn.LayerNorm(D))
        self.query=nn.Linear(2*D,48)
        self.outside=nn.Sequential(nn.Linear(2*D,48),nn.SiLU(),nn.Linear(48,1))
        self.mix=nn.Sequential(nn.Linear(4*D+2+48,D),nn.SiLU(),nn.Dropout(.08))
        self.cell=nn.GRUCell(D,D)
        self.readout=nn.Sequential(nn.LayerNorm(D),nn.Linear(D,64),nn.SiLU(),nn.Linear(64,1))
        self.present=nn.Linear(D,1)
    def forward(self,x,words,fields,valid,ctx,attend,steps=STEPS,feedback=True,refresh=True):
        if not 1<=steps<=STEPS:raise ValueError('Bad iteration count')
        mask=valid.unsqueeze(-1);active=valid.any(-1,keepdim=True)
        a=self.semantic(fields.float()).unsqueeze(-2)
        b=self.semantic(words.float())
        state=self.content(torch.cat([x.float(),a.expand_as(b),b,a*b,a-b],-1)).masked_fill(~mask,0.)
        obs=state
        keys=self.semantic(ctx.float()).masked_fill(~attend.unsqueeze(-1),0.)
        cached=None
        # The first choice is the incumbent. Later iterations see the previous posterior.
        initial=x[...,0].float()*valid
        prob=initial
        steps_out=[]
        for _ in range(steps):
            selected=(state*prob[...,None]).sum(-2)
            others=(selected.sum(1,keepdim=True)-selected)/(active.sum(1,keepdim=True)-1).clamp_min(1)
            local=selected.unsqueeze(-2).expand_as(state)
            global_=others.unsqueeze(-2).expand_as(state)
            if refresh or cached is None:
                query=self.query(torch.cat([selected,others],-1))
                att=(query@keys.transpose(1,2))/(48**.5)
                cached=att.masked_fill(~attend[:,None,:],-1.e4).softmax(-1)@keys
            context=cached.unsqueeze(-2).expand(-1,-1,state.shape[-2],-1)
            evidence=self.mix(torch.cat([obs,local,state-local,global_,context,prob[...,None],(prob-initial)[...,None]],-1))
            state=self.cell(evidence.reshape(-1,D),state.reshape(-1,D)).reshape_as(state).masked_fill(~mask,0.)
            raw=self.readout(state).squeeze(-1).float().masked_fill(~valid,-1.e4)
            outside=self.outside(torch.cat([state[:,:,0],state.sum(-2)/valid.sum(-1,keepdim=True).clamp_min(1)],-1))
            raw=torch.cat([raw,outside.float()],-1)
            post=raw.softmax(-1)[...,:OPTIONS]*valid
            pres=self.present((state*post[...,None]).sum(-2)).squeeze(-1).float()
            steps_out.append((raw,pres))
            prob=post if feedback else initial
        return steps_out
def load161(path,device):
    m=Loop161();m.load_state_dict(load_file(str(path)))
    return m.to(device).eval().requires_grad_(False)
def loss161(outputs,x,valid,targets,soft,weights,coefficient):
    # Unknown truth cannot be taught as an omission or as an instruction to keep the draft.
    known=(targets>=0)&valid.any(-1)
    edit=targets>0
    weighted=weights[:,None]
    gold=targets.clamp_min(0)
    target=torch.where(known,targets,OPTIONS)
    present=1.-x[...,1].gather(-1,gold.unsqueeze(-1)).squeeze(-1)
    hard_w=weighted*valid.any(-1)*(1.+4.*edit)
    # Reduce the influence of a teacher that contradicts a reachable label.
    agrees=soft.gather(-1,gold.unsqueeze(-1)).squeeze(-1)
    teach_w=weighted*(soft.sum(-1)>.99)*known*(.08+.92*agrees)
    teach_w=teach_w*(1.+2.*(soft.argmax(-1)!=0))
    def mean(z,w):return (z*w).sum()/w.sum().clamp_min(1.)
    total=0.
    for fraction,(logits,exist) in zip((.15,.25,.60),outputs,strict=True):
        logp=logits.log_softmax(-1)
        hard=mean(-logp.gather(-1,target.unsqueeze(-1)).squeeze(-1),hard_w)
        auxiliary=mean(F.binary_cross_entropy_with_logits(exist,present,reduction='none'),hard_w*known)
        softloss=mean(-(soft*logp).sum(-1),teach_w)
        total=total+fraction*(hard+.15*auxiliary+coefficient*softloss)
    with torch.no_grad():
        guess=logits.argmax(-1)
        stats=torch.stack([total.detach(),hard.detach(),auxiliary.detach(),softloss.detach(),
           ((guess==targets)&edit).sum(),edit.sum(),((guess!=0)&(guess!=OPTIONS)&(targets==0)&known).sum(),((targets==0)&known).sum()])
    return total,stats
