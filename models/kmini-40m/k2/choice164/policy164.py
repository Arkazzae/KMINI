"""Features for ranking competing schemas and deciding whether to display a proposed call."""
from pathlib import Path
import sys,math,copy,re,random
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'risk163'))
from runtime163 import *
from runtime15 import Drafts,compact
from runtime14 import decode14,inputs
from model1512 import pack_choice
from schema14 import split_name
from torch import nn
from collections import Counter,defaultdict
from safetensors.torch import load_file
def parts(v):
    words=re.findall(r'[^\W_]+',split_name(str(v)).casefold())
    return words
def grams(tokens):
    return {('_'+k+'_')[i:i+3] for k in tokens for i in range(len(k))}
def matrix(text,cards,scores):
    query=parts(text);qt=set(query);qg=grams(query)
    docs=[]
    for t in cards:
        params=t.get('parameters') or {}
        keys=list((params.get('properties') or {}).keys())
        docs.append([parts(t['name']),parts(t.get('description') or ''),parts(' '.join(keys)),parts(' '.join(params.get('required') or []))])
    count=len(cards);cols=[]
    for col in zip(*docs):
        letter=[grams(row) for row in col]
        word=[set(row) for row in col]
        for q,sets in ((qt,word),(qg,letter)):
            df=Counter(s for doc in sets for s in doc)
            def stats(d):
                common=q&d;idf=sum(math.log(count/df[u]) for u in sorted(common))
                return (len(common)/max(len(d),1),len(common)/max(len(q),1),
                    math.log1p(len(common))*.35,idf/max(1,len(q)),len(common)/max(1,len(q|d)))
            cols.extend(zip(*(stats(d) for d in sets)))
    v=np.asarray(scores,np.float32)
    cols+=[np.clip(v/8,-4,4),np.clip((v-v.max())/4,-6,0),np.exp(v-v.max())]
    x=np.array(cols,dtype=np.float32).T
    # Relative evidence within this catalog without a positional feature.
    return np.concatenate([x,x-x.mean(0,keepdims=True)],-1)
ROUTE_DIM=86
class Router(nn.Module):
    def __init__(self):
        super().__init__()
        self.net=nn.Sequential(nn.Linear(ROUTE_DIM,32),nn.SiLU(),nn.Dropout(.10),nn.Linear(32,16),nn.SiLU(),nn.Linear(16,1))
    def forward(self,x):return self.net(x).squeeze(-1)
class Permission(nn.Module):
    def __init__(self):
        super().__init__()
        self.net=nn.Sequential(nn.Linear(8,12),nn.SiLU(),nn.Linear(12,1))
    def forward(self,x):return self.net(x).squeeze(-1)
def load_policy(cls,file,device):
    m=cls();m.load_state_dict(load_file(str(file)))
    return m.to(device).eval().requires_grad_(False)
@torch.inference_mode()
def evidence(net,requests,raw):
    packs=[pack_choice(net[0],x,p) if p['branch']=='general' and not p['error'] else None for x,p in zip(requests,raw,strict=True)]
    intent=net[1];dev=next(intent.parameters()).device
    ix=sorted((i for i,p in enumerate(packs) if p is not None),key=lambda i:len(packs[i][0]))
    features=np.zeros((len(raw),8),np.float32)
    for start in range(0,len(ix),160):
        ind=ix[start:start+160];n=(len(packs[ind[-1]][0])+15)//16*16
        b=np.zeros((len(ind),n),np.int64);l=np.zeros(len(ind),np.int64)
        for j,i in enumerate(ind):
            ids,l[j]=packs[i];b[j,:len(ids)]=ids
        logits=intent(torch.as_tensor(b,device=dev),torch.as_tensor(l,device=dev)).float()
        rel=logits.log_softmax(-1)
        features[ind]=torch.cat([rel.exp(),rel.clamp(-30,0)/10.],-1).cpu().numpy()
    assert np.isfinite(features).all()
    return features,np.array([p is not None for p in packs],bool)
@torch.inference_mode()
def scores(net,x):
    device=next(net.parameters()).device
    return net(torch.as_tensor(x,device=device)).cpu().numpy()
class Routed(Drafts):
    """Re-rank prior to argument decoding, while retaining the original card score for the old reader."""
    def _pairs(self,pairs,out,bs):
        pairs.sort(key=lambda t:len(t[2][0]))
        result=defaultdict(list)
        for start in range(0,len(pairs),bs):
            items=pairs[start:start+bs];inp=inputs([x[2] for x in items])
            data=[torch.from_numpy(x).to(self.device) for x in inp]
            r,z,c,a=self.model(*data)
            info=compact((r,z,c,a),data[3],data[2])[1].half().float().cpu().numpy()
            r=r.tolist();sp=z.argmax(-1).cpu().numpy();cl=c.argmax(-1).cpu().numpy();act=(a>0).cpu().numpy()
            for k,(i,j,p,err) in enumerate(items):
                call=None if err else decode14(p,sp[k],cl[k],act[k])
                result[i].append((r[k],j,call,err,p,info[k,:len(p[1])].copy()))
        xs=[];order={}
        for i,items in result.items():
            items.sort(key=lambda q:q[1])
            if len(items)>1:
                x=matrix(items[0][4][6],[t[4][7] for t in items],[t[0] for t in items])
                xs.append(x);order[i]=x
        if xs and self.router is not None:
            vals=scores(self.router,np.concatenate(xs,0));at=0
        for i,items in result.items():
            old=np.asarray([u[0] for u in items])
            original=int(old.argmax());new=original;rank=old
            if i in order and self.router is not None:
                z=vals[at:at+len(items)];at+=len(items)
                rank=z;top=int(z.argmax())
                if z[top]-z[original]>self.cut:new=top
            score,j,call,err,p,signal=items[new]
            ranked=[j]+[items[t][1] for t in np.argsort(-rank,kind='stable') if t!=new]
            out[i]=dict(selected=j,rank=ranked[:16],call=call,error=err,score=score,branch='general',_p=p,_sig=signal)
            if self.router is None and i in order:
                out[i]['_x']=order[i];out[i]['_score']=old.tolist()
        pairs.clear()
def reroute(parent,router,cut=0.):
    # Separate wrappers keep the immutable baseline available for paired comparisons.
    clone=copy.copy(parent)
    reader=clone.reader=copy.copy(parent.reader)
    cards=reader.parent=copy.copy(parent.reader.parent)
    draft=cards.parent=copy.copy(parent.reader.parent.parent)
    assert type(draft) is Drafts
    draft.__class__=Routed;draft.router=router;draft.cut=cut
    return clone
def gate(parent,req,out,net):
    x,live=evidence((parent.reader.codec,parent.prior.net),req,out)
    return np.where(live,scores(net,x),np.inf)
def suppress(out,values,cut):
    return [dict(o,call=None,revision='withhold164') if o['call'] and g<cut else o for o,g in zip(out,values,strict=True)]
