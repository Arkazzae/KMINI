"""One-to-one reversal of the option spans, retaining order inside each span."""
from pathlib import Path
import sys
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'literal'))
from runtime1513 import *
def reverse(ids,pos):
    end=(ids!=0).long().sum(1,keepdim=True)-1
    active=pos>0
    start=torch.where(active,pos,end).min(1,keepdim=True).values
    edge=torch.cat((torch.where(active,pos,end),end),dim=1).sort(1).values
    j=(pos[:,:,None]==edge[:,None,:-1]).long().argmax(2)
    stop=edge.gather(1,j+1)
    target=torch.where(active,start+end-stop,0)
    idx=torch.arange(ids.size(1),device=ids.device)[None,:].expand_as(ids)
    m=(idx[:,None,:]>=target[:,:,None])&(idx[:,None,:]<(target+stop-pos)[:,:,None])&active[:,:,None]
    src=idx+((pos-target)[:,:,None]*m).sum(1)
    return ids.gather(1,src),target
def paired_views(ids,field,pos,attrs):
    ids2,pos2=reverse(ids,pos)
    return torch.cat((ids,ids2)),field.repeat(2),torch.cat((pos,pos2)),attrs.repeat(2,1,1)
def test_reverse(ids,pos):
    x,p=reverse(ids,pos);a,b=reverse(x,p)
    assert torch.equal(a,ids) and torch.equal(b,pos)
    for old,pts,new,rev in zip(ids.tolist(),pos.tolist(),x.tolist(),p.tolist(),strict=True):
        end=sum(v!=0 for v in old)-1;starts=sorted(v for v in pts if v>0)
        assert len(starts)>=2 and starts[0]>0
        out=old[:starts[0]]
        for i,k in reversed(list(zip(starts,starts[1:]+[end],strict=True))):
            assert rev[pts.index(i)]==len(out)
            out+=old[i:k]
        assert out+old[end:]==new
class TwoViews(Recheck):
    def __init__(self,parent,raw,observe=True):
        super().__init__(parent,raw,observe)
        self.allowed=np.array([self.old[i].get('intent')=='call' for i,*_ in self.items],bool)
        self.inputs=[(i,x) for i,x in self.inputs if self.allowed[i]]
    @torch.inference_mode()
    def rate(self,net):
        dev=next(net.parameters()).device
        out=np.full((2,len(self.items),MAX_OPTIONS,2),-1.e4,np.float32);out[:,:,0]=0
        for offset in range(0,len(self.inputs),64):
            rows,data=zip(*self.inputs[offset:offset+64],strict=True)
            b=tensors(data)
            x=paired_views(*[torch.from_numpy(a).to(dev).long() for a in b[:3]],torch.from_numpy(b[3]).to(dev))
            pred=net(*x)
            out[:,list(rows)]=pred.reshape(2,len(rows),MAX_OPTIONS,2).cpu().numpy()
        assert np.isfinite(out).all()
        self.net_scores=out
    def select(self,c):
        z=self.net_scores;k=c['mix']
        a=z[:,:,:,0]*(1.-k)+k*z[:,:,:,1]+c['prior_scale']*self.prior[None,:,:]
        a[:,:,0]+=c['keep']
        a[:,self.prior< -9000.]=-1.e4
        winner=a.argmax(-1)
        if c.get('single_view',False):return np.where(self.allowed,winner[0],0)
        return np.where(self.allowed&(winner[0]==winner[1]),winner[0],0)
    def predict(self,c):
        out=self.apply(self.select(c))
        assert all((u['call'] is None)==(v['call'] is None) and (u.get('intent')=='call' or u==v)
                   for u,v in zip(self.old,out,strict=True))
        return out
class System1514(System1513):
    def table(self,raw,observe=True):
        t=TwoViews(self.prior,raw,observe)
        t.rate(self.net);return t
