"""An alternative field read with all original request, catalog, field and enum tokens unchanged."""
from detail192 import expand192
from schema14 import inputs
import torch,numpy as np
@torch.inference_mode()
def restore192(m,ptr,packed,idx,old,chunk=None):
    """Repeat the reference computation in its actual original groups, including the original padding."""
    chunk=chunk or max(1,len(idx))
    out=old.copy()
    for start in range(0,len(idx),chunk):
        order=sorted([i for i in range(start,min(start+chunk,len(idx))) if i in packed],key=lambda i:len(packed[i][0]))
        for z in range(0,len(order),96):
            ids=order[z:z+96]
            data=[torch.as_tensor(a,device=m.reader.device) for a in inputs([packed[i] for i in ids])]
            _,_,state,q=ptr(m.model,*data)
            state=state.float().cpu().numpy();q=q.float().cpu().numpy()
            for j,i in enumerate(ids):
                take=idx[i,:len(packed[i][1])]
                assert (take>=0).all()
                out[take,:96]=q[j]
                out[take,96:]=state[j,:len(take)]
    return out

@torch.inference_mode()
def refresh192(m,ptr,packed,idx,old,modes='CD',group=48,chunk=None):
    codec=m.reader.codec
    views={k:old.copy() for k in modes}
    changed={}
    for i,p in packed.items():
        rows=idx[i];assert (rows>=0).sum()==len(p[1])
        q,_=expand192(codec,p)
        if q is p:continue
        changed[i]=q
    order=sorted(changed,key=lambda i:len(changed[i][0]))
    for k in modes:
        assert k in 'BCD'
        if k=='B':
            views[k]=restore192(m,ptr,packed,idx,old,chunk)
            continue
        for start in range(0,len(order),group):
            batch=order[start:start+group]
            if k=='C':packs=[expand192(codec,packed[i],True)[0] for i in batch]
            else:packs=[changed[i] for i in batch]
            ids,pos=inputs(packs)[:2]
            h=m.model.hidden(torch.from_numpy(ids).to(m.reader.device))
            u=ptr.encode(h).half().cpu().numpy()
            for j,i in enumerate(batch):
                take=packs[j][1];cells=idx[i,:len(take)]
                views[k][cells,:96]=u[j,0]
                views[k][cells,96:]=u[j,take]
        assert np.isfinite(views[k]).all()
    return views,len(order)
def apply192(t,m,ptr,arm='D'):
    if not t.pp:return t.a
    x=t.a
    v,n=refresh192(m,ptr,{i:z[0] for i,z in t.pp.items()},x['idx'],x['fields'],arm)
    return dict(x,fields=v[arm])
