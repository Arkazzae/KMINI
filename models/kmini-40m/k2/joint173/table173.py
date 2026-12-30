"""Compute candidate sets from a baseline draft alone. Includes arrays as context only."""
from writer173 import *
import re
M=14
FIELD=192
WORD=96
LOCAL=34
REL=6
EXTRA=17
WIDTH=LOCAL+REL+EXTRA+WORD
def evidence(p,j,opts,v,q,rank):
    path,t,req,en,desc=p[8][j];old=opts[j][1];s=literal(v) if v is not None else ''
    txt=p[6];loc=txt.find(s) if s else -1
    a=txt[loc-1:loc] if loc>0 else ''
    b=txt[loc+len(s):loc+len(s)+1] if loc>=0 else ''
    features=scalar(p,v,q)+[float(t==k) for k in KINDS]+[
        float(req),float(bool(en)),float(len(path)>1),j/20,len(opts)/20,p[2]/180,float(rank==0),
        float(rank==1),min(rank,4)/4,float(loc>=0 and not a.isalnum() and not b.isalnum()),
        float(loc>=0 and a in ('"',"'") and a==b),float(bool(s) and s in desc),float(bool(s) and s.casefold() in desc.casefold()),
        float(bool(s) and s[0].isupper()),float(bool(s) and s.isupper()),float(bool(s) and s.strip()!=s),
        float(v is not None and old is not None and literal(old).casefold()==s.casefold())]
    assert len(features)==LOCAL
    siblings=[(val,p[8][l][1]) for l,(_,val,*_) in enumerate(opts) if l!=j and val is not None]
    terms=[literal(val).casefold() for val,_ in siblings if literal(val)]
    token=s.casefold()
    relation=[len(siblings)/20,sum(ty==t for val,ty in siblings)/20,
              float(bool(token) and token in terms),float(v is not None and any(as_json(val)==as_json(v) for val,ty in siblings)),
              float(bool(token) and any(token in term for term in terms)),float(bool(token) and any(term in token for term in terms))]
    return features+relation
def allowed(p,j,opts,v):
    path,t,req,en,_=p[8][j]
    if v is not None and (not valid(v,t) or (en and v not in en)):return False
    if v is None and req and len(path)==1:return False
    if len(path)==1:return True
    new=opts.copy();new[j]=(path,v,1.,req)
    return assemble(p[7],new,0.,False) is not None
def proposals(p,opts,j,pr,cl):
    # The first column means keep. Slots 1..narrow-1 reproduce the v17.2 list exactly.
    path,t,req,en,_=p[8][j]
    row=[opts[j][1]]
    if t.startswith('array:'):return row,1,[0.]
    row.extend(v for v,_,_,_ in legal_changes(p,opts,j,pr,cl))
    assert len(row)<=4
    return row,len(row),[support(p,j,t,en,v,pr,cl) for v in row]
def additional(p,opts,j,pr,cl,values,weights,generated):
    path,t,req,en,_=p[8][j]
    if t.startswith('array:'):return []
    source={};ids={as_json(v):i for i,v in enumerate(values)}
    def add(v,origin):
        key=as_json(v)
        if key not in ids:
            if len(values)>=M or not allowed(p,j,opts,v):return
            ids[key]=len(values);values.append(v);weights.append(support(p,j,t,en,v,pr,cl))
        source.setdefault(ids[key],set()).add(origin)
    for v,origin in generated:add(v,origin)
    default=chars.raw_default(p[7]['parameters'],path)
    if default is not None:add(default,4)
    if not req:add(None,5)
    for v,a,b in choices(p,j,t,en,pr,cl):
        if len(values)>=M:break
        add(v,6)
    return [source.get(i,set()) for i in range(len(values))]
def char_features(v,src,modes,ptr,origins):
    def clip(q):return max(-1.,min(1.,q/12.))
    out=[float(i in origins) for i in (1,2,3,4,5,6)]
    if src is None:return out+[0.]*11
    out.extend([clip(v) for v in modes])
    for offset,txt in src:
        q=at_positions(literal(v),txt,ptr[:,offset:offset+len(txt)]) if v is not None else -1.e4
        out.append(clip(q))
    return out+[0.]*5
def add_likelihood(base,x,state,block,values,out):
    queue=[]
    for i,(*_,k) in enumerate(block):
        for l,v in enumerate(values[k]):
            ids=char_target(v)
            if ids:queue.append((len(ids),i,k,l,ids))
    queue.sort(key=lambda t:t[0])
    for start in range(0,len(queue),384):
        batch=queue[start:start+384];n=batch[-1][0];target=np.zeros((len(batch),n),np.int64)
        at=[];slots=[];cols=[]
        for i,(l,k,s,j,ids) in enumerate(batch):
            at.append(k);slots.append(s);cols.append(j);target[i,:l]=ids
        ix=torch.tensor(at,device=x.device)
        lp=likelihood(base,x.index_select(0,ix),torch.as_tensor(target,device=x.device),tuple(t.index_select(0,ix) for t in state))
        out[slots,cols,LOCAL+REL+12:LOCAL+REL+17]=lp.float().clamp(-5,0).cpu().numpy()
class Table:
    @torch.inference_mode()
    def __init__(self,m,first,writer,req,cache=None,verify=False):
        self.base,pp=get_base(m,req) if cache is None else changes_from_cache(m,req,cache)
        self.n=len(req);self.pp=pp;self.eligible=len(pp);self.tested=0
        self.keys=[(i,j) for i,(p,opts) in sorted(pp.items()) for j in range(len(opts))]
        self.values=[[] for _ in self.keys]
        count=len(self.keys);dev=m.reader.device
        fld=np.zeros((count,FIELD),np.float16);side=np.zeros((count,M,WIDTH),np.float16)
        mask=np.zeros(count,np.int64);narrow=mask.copy();owner=np.zeros(count,np.int64)
        ptrs={};chars_for=[];mapping={q:k for k,q in enumerate(self.keys)}
        self.idx=np.full((self.n,20),-1,np.int32)
        order=sorted(pp,key=lambda i:len(pp[i][0][0]))
        base=existing(m)
        for start in range(0,len(order),96):
            ids=order[start:start+96]
            data=[torch.as_tensor(a,device=dev) for a in inputs([pp[i][0] for i in ids])]
            z,b,state,query=first(m.model,*data)
            if verify and start==0:
                full=Readout(m.model).to(dev)
                full.load_state_dict({k[5:]:v for k,v in load_file(str(W17/'F17001.safetensors')).items()})
                z1,b1=full(m.model,*data)[0]
                assert torch.equal(z,z1) and torch.equal(b,b1)
                self.tested+=len(ids)
            pr,cl,state,query=[a.float().cpu().numpy() for a in (z.softmax(-1),b.softmax(-1),state,query)]
            for l,i in enumerate(ids):
                p,opts=pp[i]
                for j,spec in enumerate(p[8]):
                    k=mapping[i,j];self.idx[i,j]=k;owner[k]=i
                    fld[k,:96]=query[l];fld[k,96:]=state[l,j]
                    vs,narrow[k],w=proposals(p,opts,j,pr[l,j],cl[l,j])
                    self.values[k]=vs
                    ptrs[k]=(pr[l,j].copy(),cl[l,j].copy(),w)
                    datum=encode_char(p,spec)
                    if datum:chars_for.append((*datum,spec[1],k))
        token_map={};addresses=np.zeros((count,M),np.int64)
        def fill(k,pred=None):
            i,j=self.keys[k];p,opts=pp[i]
            generated,src,modes,ptr=([],None,None,None) if pred is None else pred
            pr,cl,w=ptrs.pop(k);vs=self.values[k]
            origins=additional(p,opts,j,pr,cl,vs,w,generated)
            mask[k]=len(vs)
            for l,v in enumerate(vs):
                aux=char_features(v,src,modes,ptr,origins[l] if origins else set())
                side[k,l,:-WORD]=evidence(p,j,opts,v,w[l],l)+aux
                addresses[k,l]=token_map.setdefault(as_json(v),len(token_map))
        chars_for.sort(key=lambda t:len(t[0]))
        for at in range(0,len(chars_for),160):
            block=chars_for[at:at+160]
            with torch.autocast(device_type=dev.type,dtype=torch.bfloat16,enabled=dev.type=='cuda',cache_enabled=False):
                pred,x,state=decode_char(base,writer,block,dev)
                for item,vals in zip(block,pred,strict=True):fill(item[-1],vals)
                add_likelihood(base,x,state,block,self.values,side)
        for k in list(ptrs):fill(k)
        if count:
            vec=encode_values(m,first,token_map)
            side[:,:,-WORD:]=vec[addresses]
        assert (narrow<=mask).all() and (mask<=M).all() and np.isfinite(side).all() and np.isfinite(fld).all()
        self.a=dict(x=side,fields=fld,wide=mask,narrow=narrow,idx=self.idx)
    def change(self,edits):
        changed={};out=self.base.copy()
        for k,l in edits:
            i,j=self.keys[k];p,opts=self.pp[i]
            current=changed.setdefault(i,opts.copy())
            assert 0<l<len(self.values[k]) and current[j] is opts[j]
            path,old,bias,req=opts[j];current[j]=(path,self.values[k][l],bias,req)
        for i,opts in changed.items():
            proposal=assemble(self.pp[i][0][7],opts,0.,False)
            if proposal is not None:
                assert proposal['name']==self.base[i]['call']['name']
                out[i]=dict(self.base[i],call=proposal,revision='joint173')
        return out
