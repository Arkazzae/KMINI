"""One shared scorer across all arguments. Complete draft context, no schema-specific rules."""
from bank181 import *
from torch.nn import functional as F
OPS=('replace','add','remove')
def block(n,d):
    return nn.Sequential(nn.Linear(n,d),nn.SiLU(),nn.Dropout(.12),nn.Linear(d,d),nn.SiLU())
class Selector181(nn.Module):
    def __init__(self):
        super().__init__()
        self.item=block(WIDTH181,96);self.field=block(FIELD,64)
        self.draft=block(64+96,80)
        self.fuse=block(64+96*2+80*2,112)
        self.logit=nn.Linear(112,1);self.none=nn.Linear(112,1)
        self.effect=nn.Sequential(nn.Linear(224,64),nn.SiLU(),nn.Linear(64,3))
    def forward(self,x,f,valid):
        v=self.item(x);h=self.field(f)
        summary=v.masked_fill(~valid[...,None],-1.e4).amax(2)
        q=self.draft(torch.cat([h,v[:,:,0]],-1))
        # The input batches contain only calls with the same number of fields. No padded field.
        avg=q.mean(1,keepdim=True).expand_as(q)
        state=torch.cat([h,q,avg,summary],-1)
        state=state[:,:,None,:].expand(-1,-1,SIZE,-1)
        joint=self.fuse(torch.cat([state,v],-1))
        best=joint.masked_fill(~valid[...,None],-1.e4).amax(2)
        logits=self.logit(joint).squeeze(-1).masked_fill(~valid,-1.e4)
        scores=torch.cat((logits,self.none(best)),-1)
        effect=self.effect(torch.cat([joint,best[:,:,None,:].expand_as(joint)],-1))
        return scores,effect
def batch_tensors(a,device):
    return {k:torch.as_tensor(v,device=device) for k,v in a.items() if k in ('fields','x','greedy','wide','y')}
def read181(a,idx,arm):
    mode={'B':'greedy','D':'wide'}[arm]
    count=a[mode][idx]
    valid=torch.arange(SIZE,device=idx.device)<count[...,None]
    x=a['x'][idx].float()
    if arm=='B':x[:,:,:,WIDTH+3:WIDTH+6]=0
    return x,a['fields'][idx].float(),valid
def order181(a,limit=144):
    n=(a['idx']>=0).sum(-1)
    for k in sorted(set(n)-{0}):
        rows=np.flatnonzero(n==k)
        for start in range(0,len(rows),limit):yield a['idx'][rows[start:start+limit],:k]
@torch.inference_mode()
def ordering(net,arm,a):
    dev=next(net.parameters()).device
    d=batch_tensors(a,dev)
    n=len(a['x']);col=np.zeros(n,np.int32);gain=np.zeros(n,np.float32)
    for group in order181(a):
        idx=torch.as_tensor(group,device=dev)
        x,f,valid=read181(d,idx,arm)
        logits,effect=net(x,f,valid)
        p=logits.softmax(-1);e=effect.softmax(-1)
        s=.5*(p[:,:,:SIZE]-p[:,:,:1])+.5*(e[...,1]-e[...,2])
        s=s.masked_fill(~valid,-1.e4)
        g,j=s[:,:,1:].max(2)
        gain[group]=g.cpu().numpy();col[group]=j.cpu().numpy()+1
    assert np.isfinite(gain).all()
    null=a['x'][:,:,0]>.5
    op=np.where(null[np.arange(n),col],2,np.where(null[:,0],1,0))
    return dict(cols=col,gain=gain,op=op)
def edits181(v,cfg):
    if cfg is None:ok=v['gain']>-2.
    else:
        z=np.asarray(cfg['coeff'])[v['op']]
        p=1./(1.+np.exp(-np.clip(z[:,0]*v['gain']+z[:,1],-40.,40.)))
        ok=(v['gain']>-2.)&(p>=cfg['threshold'])
    return [(int(k),int(v['cols'][k])) for k in np.flatnonzero(ok)]
def infer181(bank,net,arm,cfg):
    v=ordering(net,arm,bank.a)
    return bank.change(edits181(v,cfg))
