"""One further reading of literal alternatives. Keep routing, rejection, and list decisions fixed."""
from pathlib import Path
import copy,sys
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'spoken'))
from runtime1512 import *
from pool155 import value_at
from schema14 import valid,as_json
MAX_OPTIONS=5
def scores(b,c):
    if not b.ctx.t.size:return np.empty((0,0),np.float32)
    p=b.ctx.prior.clip(-12.,0.);p[b.added]=-2.
    z=b.z[:,:,0]+c['calibrate']*b.z[:,:,1]+c['prior_scale']*p
    z[b.ctx.t.col,b.ctx.ids]+=c['keep']
    z[b.ctx.t.col,b.ctx.t.omit]+=c['omit']
    z[b.added]+=c['novel'];z[~b.mask]=-1.e4
    assert np.array_equal(z.argmax(1),b.picks(c))
    return z-z.max(1,keepdims=True)
def observed(model,raw,observe):
    # Capture the incumbent's field alternatives without mutating its runtime.
    seq=copy.copy(model.prior)
    seq.prior=copy.copy(seq.prior);fn=seq.prior.table
    results=[]
    def record(*args):
        t=fn(*args)
        if not results:results.append(t)
        return t
    seq.prior.table=record
    t=Proposals(seq,raw,observe)
    t.rate(model.net)
    return t.first,t.predict(model.config),results[0] if results else None
class Pool:
    def __init__(self,parent,raw,observe=True):
        self.first,self.old,b=observed(parent,raw,observe)
        self.items=[];self.plans={}
        if b is None:return
        z=scores(b,parent.prior.prior.config)
        rank=np.argsort(-z,axis=1,kind='stable')
        for i,(p,out) in enumerate(zip(b.ctx.t.plans,self.old,strict=True)):
            if not p or not out['call'] or out['error'] or not p[2]:continue
            base,tool,fields=p;pack=raw[i]['_p'];specs=pack[8]
            opts=[(path,value_at(out['call'],path),1.,req) for path,_,req in fields]
            if as_json(assemble(tool,opts,0.,False))!=as_json(out['call']):continue
            candidates=[]
            for j,((path,_,required),(_,ty,_,enum,desc)) in enumerate(zip(fields,specs,strict=True)):
                if ty not in ('integer','string','number','boolean'):continue
                k=base+j;old=opts[j][1];vals=[];used=set()
                for pos in rank[k]:
                    if not b.mask[k,pos]:continue
                    v=b.options[k][pos]
                    if v is None and required:continue
                    if v is not None and (not valid(v,ty) or (enum and v not in enum)):continue
                    code=as_json(v)
                    if code in used:continue
                    used.add(code)
                    vals.append((v,float(z[k,pos]),float(b.z[k,pos,1]),bool(b.added[k,pos]),bool(pos==b.ctx.ids[k])))
                    if len(vals)==4:break
                if len(vals)<2 or as_json(old)!=as_json(vals[0][0]):continue
                if not required and 'null' not in used:
                    pos=b.ctx.t.omit[k]
                    if b.mask[k,pos] and b.options[k][pos] is None:vals.append((None,float(z[k,pos]),float(b.z[k,pos,1]),False,bool(pos==b.ctx.ids[k])))
                assert 2<=len(vals)<=MAX_OPTIONS
                candidates.append((i,j,pack,vals))
            if candidates:
                candidates.sort(key=lambda t:-t[3][1][1])
                self.items.extend(candidates[:6]);self.plans[i]=(tool,opts)
    def identify(self,gold):
        for i,j,pack,opts in self.items:
            if gold[i] is None or gold[i]['name']!=self.old[i]['call']['name']:yield -1;continue
            target=as_json(value_at(gold[i],pack[8][j][0]))
            yield next((k for k,x in enumerate(opts) if as_json(x[0])==target),-1)
    def apply(self,ids):
        out=self.old.copy();updates={}
        for pos,(i,j,pack,opts) in zip(ids,self.items,strict=True):
            if pos<=0:continue
            local=updates.setdefault(i,self.plans[i][1].copy())
            path,v,score,required=local[j]
            local[j]=(path,opts[pos][0],score,required)
        for i,opts in updates.items():
            call=assemble(self.plans[i][0],opts,0.,False)
            if call is not None:out[i]=dict(out[i],call=call)
        return out
