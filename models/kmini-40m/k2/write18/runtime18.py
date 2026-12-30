"""Dry-run inference only. No transport layer. Schema checks and a learned field decision."""
from pathlib import Path
import sys
PATH18=Path(__file__).resolve().parent
sys.path.insert(0,str(PATH18.parent/'draft171'))
from reader171 import get_base,changes_from_cache,assemble,backbone,as_json,count,load_file
from writer18 import Writer18,generate,torch,nn,np
from features18 import extract,combine18,target,parse,PAD,EOS,OFF,START,LIMIT,SRC
from collections import Counter
import math
def describe(a):
    x=a.clip(1e-8,1.)
    return [x[0],x[-1],x.min(),x.mean(),np.log(x).mean(),np.log(x).sum()/max(1.,math.sqrt(len(x)))]
def representation(p,j,opts,v,z,old,new,conf):
    # No raw token IDs or service names are visible to the learned acceptance decision.
    path,t,req,en,desc=p[8][j];current=opts[j][1]
    sub=[];question=p[6]
    for val,q in ((current,old),(v,new)):
        text=val if isinstance(val,str) else as_json(val)
        sub.extend([val is None,len(text)/32.,text in question,text.casefold() in question.casefold(),
                    text in str(desc),sum(as_json(z[1])==as_json(val) for k,z in enumerate(opts) if j!=k)>0,
                    len(q)/LIMIT])
    i=next((k for k in range(min(len(old),len(new))) if old[k]!=new[k]),0)
    margin=conf[:,0]-conf[:,1]
    return np.array([req, bool(en),*(t==a for a in ('string','number','integer','boolean')),t.startswith('array:'),
        len(opts)/10.,sum(o[1] is not None for o in opts)/10.,*sub,*describe(z),*describe(conf[:,0]),
        margin[0],margin.min(),margin.mean(),margin[i],i/LIMIT,conf[i,0],z[i],
        float(np.log(max(1.e-8,conf[i,0]))-np.log(max(1.e-8,z[i])))],np.float32)
WIDTH=43

@torch.inference_mode()
def run_fields(net,arrays,values,device):
    x,c=arrays['s'],arrays['f']
    h=torch.from_numpy(arrays['h']).to(device)
    order=np.argsort(c[:,2],kind='stable')
    result=[None]*len(c)
    for i in range(0,len(order),384):
        idx=order[i:i+384]
        s=torch.from_numpy(x[idx,:int(c[idx,2].max())]).to(device)
        f=torch.from_numpy(c[idx]).to(device)
        old=[target(values[k]) for k in idx]
        longest=max([2]+[len(q) for q in old])
        y=torch.as_tensor([q+[0]*(longest-len(q)) for q in old],device=device)
        # Keep the new decoder in float32 for identical CPU and GPU precision policy.
        seq,conf=generate(net,h,f,s)
        z=net(h,f,s,y).gather(2,y.unsqueeze(-1)).squeeze(-1)
        seq=seq.cpu().numpy();conf=conf.cpu().numpy();z=z.cpu().numpy()
        if not (np.isfinite(conf).all() and np.isfinite(z).all()):raise RuntimeError('Nonfinite reader output')
        for k,r in enumerate(idx):result[r]=(seq[k],conf[k],z[k,:len(old[k])],old[k])
    return result

class Drafts18:
    @torch.inference_mode()
    def __init__(self,m,net,req,cache=None):
        self.base,self.pp=get_base(m,req) if cache is None else changes_from_cache(m,req,cache)
        self.n=len(req);self.keys=[];self.new=[];self.stats=Counter();self.fields=Counter()
        features=[]
        ids=sorted(self.pp,key=lambda i:len(self.pp[i][0][0]))
        for at in range(0,len(ids),480):
            use=ids[at:at+480];parts=[]
            for i in range(0,len(use),96):
                parts.append(extract(m,[self.pp[k][0] for k in use[i:i+96]]))
            arrays=combine18(parts)
            keys=[(i,j) for i in use for j in range(len(self.pp[i][1]))]
            values=[self.pp[i][1][j][1] for i,j in keys]
            out=run_fields(net,arrays,values,m.reader.device)
            for (i,j),(seq,c,z,old),val in zip(keys,out,values,strict=True):
                p,opts=self.pp[i];spec=p[8][j]
                self.stats['fields']+=1
                valid,v=parse(seq,spec)
                if not valid:
                    self.stats['unterminated' if not (seq==EOS).any() else 'invalid']+=1
                    continue
                if as_json(val)==as_json(v):self.stats['agreement']+=1;continue
                if not old:self.stats['long_original']+=1;continue
                n=int((seq==EOS).argmax())+1
                self.stats['add' if val is None else 'remove' if v is None else 'replace']+=1
                self.fields[i]+=1;self.keys.append((i,j));self.new.append(v)
                features.append(representation(p,j,opts,v,z,old,seq[:n],c[:n]))
        self.x=np.stack(features) if features else np.empty((0,WIDTH),np.float32)
        assert self.x.shape==(len(self.new),WIDTH) and np.isfinite(self.x).all()
        self.stats.update(eligible=len(ids),edited=len(self.fields),multiple=sum(x>1 for x in self.fields.values()))
    def predict(self,mask):
        assert len(mask)==len(self.keys)
        pred=self.base.copy();changes={};invalid=0
        for k in np.flatnonzero(mask):
            i,j=self.keys[k]
            if i not in changes:changes[i]=self.pp[i][1].copy()
            opts=changes[i];path,_,gap,req=opts[j]
            opts[j]=(path,self.new[k],gap,req)
        for i,opts in changes.items():
            call=assemble(self.pp[i][0][7],opts,0.,False)
            if call is None:invalid+=1;continue
            assert call['name']==pred[i]['call']['name']
            pred[i]=dict(pred[i],call=call)
        return pred,invalid
def probability(x,cfg):
    x=(x.astype(np.float64)-np.array(cfg['mean']))/np.array(cfg['scale'])
    logit=x.clip(-5,5)@np.array(cfg['weights'])+cfg['intercept']
    return 1./(1.+np.exp(-logit.clip(-40,40)))

class Trial18:
    def __init__(self,m,net,cfg):
        self.m=m;self.net=net;self.cfg=cfg
    def predict(self,req):
        table=Drafts18(self.m,self.net,req)
        out,_=table.predict(probability(table.x,self.cfg)>=self.cfg['threshold'])
        return out
