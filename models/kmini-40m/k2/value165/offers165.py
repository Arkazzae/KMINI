"""Generate up to fifteen single-field edits per active field. Input never contains labels or teacher features."""
import sys
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'refit161'))
from runtime161_fixed import Board161,read_steps,as_json,assemble,STEPS
from features161 import HIDDEN,SIDE,OPTIONS
import numpy as np
from collections import defaultdict
N=OPTIONS-1
FEATURES=SIDE+4+STEPS*9
def allow_change(tool,opts,j):
    # The upstream reader already validates types. Re-test parent/child requirements for each change of presence.
    path,v,b,req=opts[j]
    if len(path)==1:return (not req,True)
    result=[]
    for present in (False,True):
        v2=1 if present else None
        a=opts.copy();a[j]=(path,v2,b,req)
        result.append(assemble(tool,a,0.,False) is not None)
    return tuple(result)
def legal_options(flags,bank):
    mask=np.where(bank['x'][:,:,1]>0,flags[:,0,None],flags[:,1,None]) & bank['valid']
    assert mask[:,0].all()
    return mask
def offers(bank,flags,path):
    n=len(flags);assert path.shape==(STEPS,n,OPTIONS+1)
    legal=legal_options(flags,bank)
    # Stable ties preserve the original proposal order. The incumbent never displaces a replacement.
    candidate=np.where(legal[:,1:],path[-1,:,1:OPTIONS],-np.inf)
    order=np.argsort(-candidate,axis=-1,kind='stable')[:,:N]+1
    order=np.concatenate((np.zeros((n,1),np.int64),order),axis=1)
    row=np.arange(n)[:,None];valid=legal[row,order]
    x=bank['x'][row,order].astype(np.float32)
    # The positions beyond third get a continuous reciprocal rank instead of a larger embedding.
    rank=np.zeros((N+1,4),np.float32);rank[:4]=np.eye(4,dtype=np.float32)
    rank[4:,3]=3./np.arange(4,N+1)
    parts=[x,np.broadcast_to(rank,(n,N+1,4))]
    for z in path:
        top=z.max(1,keepdims=True)
        p=np.exp(z-top);p/=p.sum(1,keepdims=True)
        ent=-(p*np.log(np.maximum(p,1.e-10))).sum(1,keepdims=True)
        a=z[row,order]
        parts.append(np.stack(np.broadcast_arrays(np.tanh(a/6.),np.tanh((a-z[:,:1])/4.),
            np.tanh((a-top)/4.),np.tanh((a-z[:,-1:])/4.),p[row,order],p[:,:1],p[:,-1:],ent/3.,
            p.max(1,keepdims=True)),axis=-1))
    side=np.concatenate(parts,axis=-1)
    side[~valid]=0.
    assert side.shape==(n,N+1,FEATURES) and np.isfinite(side).all()
    return dict(x=side,valid=valid,ids=order.astype(np.int16))
def board_flags(board):
    return np.asarray([allow_change(board.plans[i][0][7],board.plans[i][1],j) for i,j in board.keys],bool).reshape((-1,2))
def words(bank,ids):
    return bank['word'][np.arange(len(ids))[:,None],ids]
