"""An edit always spoils a strictly exact draft in the training labels."""
import sys
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'joint162'))
import math
from model162 import Decision,load162,targets,torch,F,N,NEG
ARMS=('risk','unit','offset','v162')
def probabilities(pred,v,method):
    s=pred[0]
    valid=v[:,:,1:]
    if method=='risk':
        damage=s[:,:1].sigmoid()
        repair=(-s[:,:1]).sigmoid()*(s[:,1:-1]-s[:,-1:]).sigmoid()
    else:
        assert method in ('unit','offset','v162')
        if method=='offset':
            s=s.clone()
            s[:,1:-1]-=math.log(3.)
        p=s.softmax(-1)
        damage=p[:,:1]
        repair=p[:,1:-1]
    return repair.reshape_as(valid).masked_fill(~valid,0.),damage[:,None,:]
def gains(pred,v,method):
    repair,damage=probabilities(pred,v,method)
    return (repair-damage).masked_fill(~v[:,:,1:],-2.)
def loss163(pred,v,y,win,keep,weights,method):
    s,local=pred
    target,point=targets(y,win,keep)
    def mean(z,w):return (z*w).sum()/w.sum().clamp_min(1.)
    if method=='risk':
        damage=F.binary_cross_entropy_with_logits(s[:,0],keep.float(),reduction='none')
        truth=(win.unsqueeze(-1)==torch.arange(1,N+1,device=win.device)).flatten(1)
        legal=v[:,:,1:].flatten(1)
        cost=F.binary_cross_entropy_with_logits(s[:,1:-1]-s[:,-1:],truth.float(),reduction='none')
        conditional=(cost*legal).sum(1)/legal.sum(1).clamp_min(1)
        full=mean(damage+(~keep)*conditional,weights)
    else:
        assert method=='unit'
        full=mean(F.cross_entropy(s,target,reduction='none'),weights)
    per=F.cross_entropy(local.flatten(0,1),point.flatten(),reduction='none').view_as(y)
    local_loss=mean(per,weights[:,None]*v[...,0])
    total=full+.55*local_loss
    with torch.no_grad():
        gain=gains(pred,v,method).flatten(1)
        value,action=gain.max(1);changed=value>0.
        metrics=torch.stack([total.detach(),full.detach(),local_loss.detach(),
            (changed&(action+1==target)).sum(),(changed&keep).sum(),changed.sum(),(win>0).any(1).sum(),keep.sum()])
    return total,metrics
