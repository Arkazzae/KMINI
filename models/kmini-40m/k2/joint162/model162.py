"""Score KEEP, legal single edits and none-correct as mutually exclusive outcomes."""
from offers162 import FEATURES,HIDDEN,N
from torch import nn
import torch
from torch.nn import functional as F
from safetensors.torch import load_file
NEG=-1.e4
def block(a,b,c):
    return nn.Sequential(nn.Linear(a,b),nn.SiLU(),nn.Dropout(.10),nn.Linear(b,c),nn.LayerNorm(c))
def pool(z,v):
    mean=z.masked_fill(~v[...,None],0.).sum(-2)/v.sum(-1,keepdim=True).clamp_min(1)
    best=z.masked_fill(~v[...,None],NEG).amax(-2).masked_fill(~v.any(-1,keepdim=True),0.)
    return torch.cat([mean,best],-1)
class Decision(nn.Module):
    def __init__(self):
        super().__init__()
        self.semantic=nn.Sequential(nn.LayerNorm(HIDDEN),nn.Linear(HIDDEN,20),nn.Tanh())
        self.option=block(FEATURES+80,112,48)
        self.slot=block(144,80,48)
        self.context=block(96,64,32)
        self.read=block(48*4+32,96,48)
        self.local=nn.Linear(48,1);self.missing=nn.Linear(48,1)
        self.special=nn.Linear(32,2)
        self.edit=nn.Sequential(nn.Linear(48*2+32,48),nn.SiLU(),nn.Linear(48,1))
    def forward(self,x,valid,words,fields):
        w=self.semantic(words.float());q=self.semantic(fields.float()).unsqueeze(-2).expand_as(w)
        feat=self.option(torch.cat([x.float(),q,w,q*w,(q-w).abs()],-1)).masked_fill(~valid[...,None],0.)
        live=valid[...,0]
        field=self.slot(torch.cat([feat[:,:,0],pool(feat,valid)],-1)).masked_fill(~live[...,None],0.)
        context=self.context(pool(field,live))
        draft=feat[:,:,:1].expand_as(feat)
        global_=context[:,None,None,:].expand(*feat.shape[:-1],-1)
        hidden=self.read(torch.cat([feat,draft,feat-draft,field.unsqueeze(-2).expand_as(feat),global_],-1))
        local=self.local(hidden).squeeze(-1).masked_fill(~valid,NEG)
        local=torch.cat([local,self.missing(field)],-1)
        special=self.special(context)
        z=self.edit(torch.cat([hidden,hidden[:,:,:1].expand_as(hidden),global_],-1)).squeeze(-1)
        scores=(z[:,:,1:]+local[:,:,1:N+1]-local[:,:,:1]).masked_fill(~valid[:,:,1:],NEG)
        joint=torch.cat([special[:,:1],scores.flatten(1),special[:,1:]],1)
        return joint,local
def load162(path,device):
    m=Decision()
    m.load_state_dict(load_file(str(path)))
    return m.to(device).eval().requires_grad_(False)
def targets(y,win,keep):
    edit=win>0
    slot=edit.float().argmax(1)
    code=slot*N+win.gather(1,slot[:,None]).squeeze(1)
    target=torch.where(keep,0,torch.where(edit.any(1),code,1+N*win.size(1)))
    return target,torch.where(y<0,N+1,y)
def loss162(pred,v,y,win,keep,weights,joint_training):
    scores,local=pred;target,point=targets(y,win,keep)
    def mean(z,w):return (z*w).sum()/w.sum().clamp_min(1.)
    live=v[...,0];can=(win>0).any(1)
    w=weights*(1.+2.*can)
    full=mean(F.cross_entropy(scores,target,reduction='none'),w)
    per=F.cross_entropy(local.flatten(0,1),point.flatten(),reduction='none').view_as(y)
    local_loss=mean(per,weights[:,None]*live*(1.+2.*(y>0)))
    total=local_loss*.55+full if joint_training else local_loss
    with torch.no_grad():
        gain=gains(pred,v,joint_training).flatten(1)
        value,action=gain.max(1);changed=value>0.
        metrics=torch.stack([total.detach(),full.detach(),local_loss.detach(),
            (changed&(action+1==target)).sum(),(changed&keep).sum(),changed.sum(),can.sum(),keep.sum()])
    return total,metrics
def gains(pred,valid,joint=True):
    # With loss 1 per wrong call, the expected gain is P(correct after) - P(correct before).
    # The unrepairable outcome remains in the normalizer.
    if joint:
        p=pred[0].softmax(-1)
        g=(p[:,1:-1]-p[:,:1]).view(*valid.shape[:2],N)
    else:
        p=pred[1].softmax(-1)
        g=p[:,:,1:N+1]-p[:,:,:1]
    return g.masked_fill(~valid[:,:,1:],-2.)
