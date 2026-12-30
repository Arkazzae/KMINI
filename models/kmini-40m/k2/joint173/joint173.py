"""Trainable joint evaluation. No per-service rules. A always masks cross-field information."""
from table173 import *
from collections import defaultdict
MODES173='ABCD'
SEEDS173=(17301,17302,17303)
OPS=('replace','add','remove')
def block(d,z):
    return nn.Sequential(nn.Linear(d,z),nn.SiLU(),nn.Dropout(.12),nn.Linear(z,z),nn.SiLU())
class Joint(nn.Module):
    def __init__(self):
        super().__init__()
        self.item=block(WIDTH,64)
        self.field=block(FIELD,64)
        self.actor=block(128,64)
        self.query=nn.Linear(128,48)
        self.key=nn.Linear(64,48)
        self.value=nn.Linear(64,48)
        self.context=block(64+64+64+48+REL,96)
        self.no_match=nn.Linear(96,1)
        self.choice=nn.Linear(96,1)
        self.effect=nn.Sequential(nn.Linear(192,48),nn.SiLU(),nn.Linear(48,3))
    def forward(self,x,fields,valid,mode):
        # x holds a slate for every argument of the SAME draft, including keep at position 0.
        assert mode in MODES173
        rich=mode=='D';joint=mode!='A'
        rel=x[...,LOCAL:LOCAL+REL] if joint else torch.zeros_like(x[...,LOCAL:LOCAL+REL])
        extra=x[...,LOCAL+REL:-WORD] if rich else torch.zeros_like(x[...,LOCAL+REL:-WORD])
        v=self.item(torch.cat([x[...,:LOCAL],rel,extra,x[...,-WORD:]],-1))
        f=self.field(fields);b,s,n,_=v.shape
        own=self.actor(torch.cat([f,v[:,:,0]],-1))
        q=self.query(torch.cat([v,f[:,:,None].expand_as(v)],-1))
        links=(q.reshape(b,s*n,48)@self.key(own).transpose(1,2)).view(b,s,n,s)/math.sqrt(48.)
        allowed=valid[:,:,0][:,None,None,:]&~torch.eye(s,dtype=torch.bool,device=x.device)[None,:,None,:]
        p=links.masked_fill(~allowed,-1.e4).softmax(-1)*allowed
        other=(p.view(b,s*n,s)@self.value(own)).view(b,s,n,48)
        if not joint:other=other*0.
        h=self.context(torch.cat([v,f[:,:,None].expand_as(v),own[:,:,None].expand_as(v),other,rel],-1))
        z=self.choice(h).squeeze(-1).masked_fill(~valid,-1.e4)
        summary=h.masked_fill(~valid[...,None],-1.e4).amax(2)
        summary=torch.where(valid[:,:,:1],summary,0.)
        logits=torch.cat([z,self.no_match(summary)],-1)
        effects=self.effect(torch.cat([h,summary[:,:,None].expand_as(h)],-1))
        return logits,effects

def batches(idx,batch=128):
    size=(idx>=0).sum(1)
    groups=defaultdict(list)
    for i,n in enumerate(size):
        if n:groups[next(q for q in (1,2,3,4,6,8,12,16,20) if q>=n)].append(i)
    for width,ids in sorted(groups.items()):
        for t in range(0,len(ids),batch):yield idx[ids[t:t+batch],:width]
def tensors(a,device):
    return {k:torch.as_tensor(a[k],device=device) for k in ('fields','x','wide','narrow','y','outcome') if k in a}
def inputs_joint(a,idx,mode):
    size=a['wide' if mode=='D' else 'narrow'][idx]
    valid=(idx>=0)[...,None]&(torch.arange(M,device=idx.device)<size[...,None])
    return a['x'][idx].float(),a['fields'][idx].float(),valid
@torch.inference_mode()
def score_all(net,mode,a):
    dev=next(net.parameters()).device
    data=tensors(a,dev)
    score=np.full((len(a['fields']),M),-1.e4,np.float32)
    for group in batches(a['idx']):
        idx=torch.as_tensor(group,device=dev)
        x,f,valid=inputs_joint(data,idx,mode)
        logits,effect=net(x,f,valid,mode)
        # Compare KEEP, the alternative and the probability that none of the options is supported.
        p=logits.softmax(-1)
        q=effect.softmax(-1)
        g=.60*(p[:,:,:M]-p[:,:,:1])+.40*(q[...,1]-q[...,2])
        g=g.masked_fill(~valid,-1.e4);g[:,:,0]=-1.e4
        score[group[group>=0]]=g.cpu().numpy()[group>=0]
    assert np.isfinite(score).all()
    return score
def propose(a,score):
    # Stable ranking. One winning alternative for every editable field.
    cols=np.argmax(score,axis=1);slots=np.arange(len(cols));g=score[slots,cols]
    by=np.full(len(slots),-1,np.int32)
    i,j=np.where(a['idx']>=0);by[a['idx'][i,j]]=i
    assert (by>=0).all()
    null=a['x'][:,:,0]>.5
    op=np.where(null[slots,cols],2,np.where(null[:,0],1,0))
    ranked=np.argsort(-g,kind='stable')
    ranked=ranked[g[ranked]>-2.]
    first=ranked[np.sort(np.unique(by[ranked],return_index=True)[1])]
    return dict(by=by,ranked=ranked,first=first,op=op,cols=cols,gain=g)
def calibrated(v,params):
    co=np.asarray(params)
    return 1/(1+np.exp(-np.clip(co[v['op'],0]*v['gain'].astype(np.float64)+co[v['op'],1],-40,40)))
def picked(v,prob,threshold,limit):
    kept=[];used=defaultdict(int)
    # First rank is fixed before calibration. The policy never moves an inferior edit ahead of a rejected winner.
    for k in v['ranked']:
        i=v['by'][k]
        if used[i]>=limit:continue
        if prob[k]<=threshold:
            used[i]=limit;continue
        used[i]+=1;kept.append((int(k),int(v['cols'][k])))
    return kept
def predict173(t,net,mode,config):
    v=propose(t.a,score_all(net,mode,t.a))
    prob=calibrated(v,config['coeff'])
    return t.change(picked(v,prob,config['threshold'],config['limit']))
