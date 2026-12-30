"""One draft plus the best three changes across all (field, value) pairs. No reference data here."""
import sys
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parent.parent/'joint173'))
from joint173 import *
ARMS174='BCWD'
SEEDS174=(17401,17402,17403)
def mode174(arm):return 'D' if arm in ('W','D') else 'B'

def slate(a,scores):
    # Stable ties follow the original order of fields, then the order of options in each field.
    ids=a['idx'];n=len(ids)
    pos=np.zeros((n,4),np.int64);cols=pos.copy()
    valid=np.zeros((n,4),bool);valid[:,0]=True
    gain=np.zeros((n,4),np.float32)
    if len(scores):
        for start in range(0,n,4096):
            sub=slice(start,start+4096);g=ids[sub]
            values=np.where((g>=0)[...,None],scores[g],-1.e4).reshape(len(g),-1)
            for c in (1,2,3):
                j=values.argmax(1);v=values[np.arange(len(g)),j]
                good=v>-2.
                valid[sub,c]=good;gain[sub,c]=np.where(good,v,0)
                pos[sub,c]=np.where(good,j//M,0);cols[sub,c]=np.where(good,j%M,0)
                values[np.arange(len(g)),j]=-1.e4
    keys=ids[np.arange(n)[:,None],pos]
    assert (keys[valid[:,1:].nonzero()[0],valid[:,1:].nonzero()[1]+1]>=0).all()
    assert ((cols[:,1:]>0)==valid[:,1:]).all()
    return dict(pos=pos,cols=cols,keys=keys,valid=valid,gain=gain)
def representation(a,b,device):
    return {k:torch.as_tensor(z,device=device) for k,z in
        dict(x=a['x'],fields=a['fields'],idx=a['idx'],**b).items()}

class Judge(nn.Module):
    """Field summaries are recomputed for the four complete assignments with shared weights."""
    def __init__(self):
        super().__init__()
        self.slot=block(FIELD,48);self.evidence=block(WIDTH,64)
        self.row=block(48+64,64)
        self.q=nn.Linear(64,32);self.k=nn.Linear(64,32);self.v=nn.Linear(64,32)
        self.mix=block(96,48)
        self.truth=nn.Linear(48,1)
        self.vote=block(48*3+4,64)
        self.choose=nn.Sequential(nn.Linear(64*3,64),nn.SiLU(),nn.Linear(64,1))
        self.unknown=nn.Sequential(nn.Linear(64*2,48),nn.SiLU(),nn.Linear(48,1))
    def forward(self,data,sel,width,rich):
        ix=data['idx'][sel,:width];keep=(ix>=0)
        pos=data['pos'][sel];valid=data['valid'][sel];value=data['cols'][sel]
        gain=data['gain'][sel];n=len(sel)
        changed=(torch.arange(width,device=ix.device)[None,None,:]==pos[...,None])&(value>0)[...,None]
        columns=changed.long()*value[...,None]
        # Sibling features refer to the unmodified siblings of this field. Pooling below uses the new assignment.
        x=data['x'][ix[:,None,:],columns].float()
        if not rich:x[...,LOCAL+REL:-WORD]=0.
        f=self.slot(data['fields'][ix].float())
        h=self.row(torch.cat((f[:,None].expand(-1,4,-1,-1),self.evidence(x)),-1))
        att=(self.q(h)@self.k(h).transpose(-1,-2))/math.sqrt(32.)
        att=att.masked_fill(~keep[:,None,None,:],-1.e4).softmax(-1)
        h=self.mix(torch.cat([h,att@self.v(h)],dim=-1))
        pred=self.truth(h).squeeze(-1)
        denom=keep.sum(-1,keepdim=True).clamp(min=1).float()
        mean=(h*keep[:,None,:,None]).sum(-2)/denom[:,:,None]
        peak=h.masked_fill(~keep[:,None,:,None],-1.e4).amax(-2)
        focus=(h*changed[...,None]).sum(-2)
        minor=pred.masked_fill(~keep[:,None,:],1.e4).amin(-1)
        summary=(pred*keep[:,None,:]).sum(-1)/denom
        extras=torch.stack([gain,changed.any(-1).float(),minor,summary],dim=-1)
        z=self.vote(torch.cat([mean,peak,focus,extras],dim=-1))
        context=z.masked_fill(~valid[:,:,None],-1.e4).amax(1)
        first=z[:,0]
        vote=self.choose(torch.cat([z,first[:,None].expand_as(z),context[:,None].expand_as(z)],dim=-1))
        scores=vote.squeeze(-1).masked_fill(~valid,-1.e4)
        other=self.unknown(torch.cat([context,first],dim=-1))
        return torch.cat([scores,other],dim=-1),pred,columns,keep
def by_width(a,b,size=256):
    widths=(a['idx']>=0).sum(-1)
    for width in sorted(set(widths)-{0}):
        rows=np.flatnonzero((widths==width)&b['valid'][:,1])
        for start in range(0,len(rows),size):yield rows[start:start+size],int(width)

@torch.inference_mode()
def score174(a,b,judge,arm):
    device=next(judge.parameters()).device
    data=representation(a,b,device)
    g=np.full(b['gain'].shape,-1.e4,np.float32)
    for rows,width in by_width(a,b):
        sel=torch.as_tensor(rows,device=device)
        logits=judge(data,sel,width,mode174(arm)=='D')[0]
        prob=logits.softmax(-1)
        g[rows,1:]=(prob[:,1:4]-prob[:,:1]).cpu().numpy()
    g[~b['valid']]=-1.e4
    assert np.isfinite(g).all()
    return g
def winners(a,b,g):
    # Keep one incumbent alternative per request. Keeping the original wins below the learned cut.
    g=np.where(b['valid'],g,-1.e4)
    j=1+g[:,1:].argmax(1);rows=np.flatnonzero(b['valid'][:,1])
    choices=j[rows];slots=b['keys'][rows,choices];cols=b['cols'][rows,choices]
    gains=g[rows,choices];null=a['x'][:,:,0]>.5
    op=np.where(null[slots,cols],2,np.where(null[slots,0],1,0))
    rank=np.argsort(-gains,kind='stable')
    return dict(rows=rows,slots=slots,cols=cols,op=op,gain=gains,rank=rank,place=choices)
def select174(v,config,count=None):
    if count is None:
        score=calibrated(v,config['coeff'])
        take=np.flatnonzero(score>config['threshold'])
    else:take=v['rank'][:count]
    return [(int(k),int(l)) for k,l in zip(v['slots'][take],v['cols'][take])]
def analyze174(a,first,judge,arm):
    b=slate(a,score_all(first,mode174(arm),a))
    return b,dict(first=winners(a,b,b['gain']),judge=winners(a,b,score174(a,b,judge,arm)))
def predict174(table,first,judge,arm,cfg):
    if not table.keys:return table.base.copy()
    b,out=analyze174(table.a,first,judge,arm)
    return table.change(select174(out['judge'],cfg))
