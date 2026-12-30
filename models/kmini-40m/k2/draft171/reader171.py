"""A single frozen first read. A learned model scores the consequences of changing one field."""
from pathlib import Path
import math,sys,os,copy
P171=Path(__file__).resolve().parent
sys.path.insert(0,str(P171.parent/'unfreeze17'))
from runtime17 import (torch,nn,np,as_json,inputs,parse_span,value_at,assemble,get_base,count,backbone,
    Readout,sha,read,load_file,E17,W17,D17)
from schema14 import KINDS
from runtime14 import normalized
import torch.nn.functional as F
W171=D17/'runs/draft-v17-1'
MODES=('B','S','V')
SEEDS=(17101,17102,17103)
class First(nn.Module):
    def __init__(self):
        super().__init__()
        self.encode=nn.Sequential(nn.LayerNorm(384),nn.Linear(384,96),nn.Tanh())
        self.delta=nn.Linear(96,192);self.key=nn.Linear(384,192)
        self.keep=nn.Linear(96,2);self.cls=nn.Linear(96,3);self.scale=nn.Parameter(torch.tensor(-.5))
    def forward(self,transfer,ids,pos,lens,tags,en):
        h=transfer.hidden(ids)
        b,n,_=h.shape;f=pos.shape[1]
        fields=h.gather(1,pos[:,:,None].expand(-1,-1,384))
        def att(q,k):
            q=q.reshape(b,f,2,96).transpose(1,2)
            k=k.reshape(b,n,2,96).permute(0,2,3,1)
            return (q@k).transpose(1,2)/math.sqrt(96)
        base=att(transfer.field(fields),transfer.word(h))
        boolean=transfer.boolean(fields)
        mask=torch.zeros((b,f,n),dtype=torch.bool,device=h.device)
        mask.scatter_(-1,en,True);mask[:,:,0]=True
        allow=torch.where(en[:,:,:1]>0,mask,torch.arange(n,device=h.device)[None,None,:]<lens[:,None,None])
        u=self.encode(h);keys=self.key(h)
        state=u.gather(1,pos[:,:,None].expand(-1,-1,96))
        logits=self.scale.exp()*base+att(self.delta(state),keys)
        z=torch.cat((logits.masked_fill(~allow[:,:,None,:],-1.e5),self.keep(state).unsqueeze(-1)),-1)
        return z,boolean+self.cls(state),state,u[:,0]
def first_reader(device):
    cfg=read(W17/'F17001.json');wt=W17/'F17001.safetensors'
    assert sha(wt)==cfg['weights'] and sha(W17/'F17001.json')==read(W17/'fit.json')['arms']['F17001']
    net=First()
    sd=load_file(str(wt))
    keys={'head.ptr.'+k:k for k in net.state_dict()}
    assert all(k in keys or k.startswith(('head.ptr.mix.','head.ptr.update.')) for k in sd)
    net.load_state_dict({k:sd[x] for x,k in keys.items()},strict=True)
    return net.to(device).eval().requires_grad_(False)
def literal(v):
    return v if isinstance(v,str) else as_json(v)
def support(p,j,typ,en,v,prob,cl):
    if typ=='boolean':return float(cl[0 if v is None else 1+int(v)])
    if v is None:a=b=0
    elif en:
        if v not in en:return 0.
        a=b=p[4][j][en.index(v)]
    else:
        text=literal(v);off=p[5];s=p[6]
        if not text:return 0.
        at=s.find(text);best=0.
        while at>=0:
            end=at+len(text)
            l=next((k for k in range(1,len(off)) if off[k][0]==at),0)
            r=next((k for k in range(l,len(off)) if off[k][1]==end),0)
            if 0<l<=r:best=max(best,math.sqrt(float(prob[0,l])*float(prob[1,r])))
            at=s.find(text,at+1)
        return best
    return math.sqrt(float(prob[0,a])*float(prob[1,b]))
def choices(p,j,typ,en,pr,cl):
    if typ=='boolean':
        for k in np.argsort(-cl,kind='stable'):yield (None,False,True)[k],float(cl[k]),float(cl[k])
        return
    if en:
        pairs=[(i,i) for i in [0,*p[4][j]]]
    else:
        edge=[np.argsort(-row[1:p[2]],kind='stable')[:4]+1 for row in pr]
        pairs=[(0,0)]+[(int(l),int(r)) for l in edge[0] for r in edge[1] if l<=r]
    for l,r in sorted(pairs,key=lambda k:-float(pr[0,k[0]])*float(pr[1,k[1]])):
        try:
            if l==r==0:v=None
            elif en:v=en[p[4][j].index(l)]
            else:v=parse_span(p,typ,l,r)
            yield v,float(pr[0,l]),float(pr[1,r])
        except (ValueError,TypeError,IndexError,OverflowError):continue
def scalar(p,v,prob):
    s=literal(v) if v is not None else ''
    txt=p[6];count=txt.count(s) if s else 0
    return [float(v is None),min(1.,len(s)/64),min(1.,len(s.split())/8),float(count>0),
        min(count,4)/4,float(bool(s) and s.casefold() in txt.casefold()),float(prob),
        math.log(max(float(prob),1.e-10))/23.,float(bool(s) and s.isdigit()),float(s!=s.strip())]
def legal_changes(p,opts,j,pr,cl):
    path,typ,req,en,_=p[8][j];old=opts[j][1]
    if typ.startswith('array:'):return
    prior=support(p,j,typ,en,old,pr,cl)
    pre=scalar(p,old,prior)
    seen={as_json(old)}
    for rank,(v,a,b) in enumerate(choices(p,j,typ,en,pr,cl)):
        if as_json(v) in seen:continue
        new=opts.copy();new[j]=(path,v,1.,req)
        prop=assemble(p[7],new,0.,False)
        if prop is None:continue
        seen.add(as_json(v))
        q=math.sqrt(a*b)
        h=[float(typ==k) for k in KINDS]+[float(req),float(bool(en)),float(len(path)>1),j/20,len(opts)/20,p[2]/180,
          a,b,min(a,b),float(rank==0),float(rank==1),min(rank,10)/10,float(pr[0,-1]),float(pr[1,-1])]
        h+=scalar(p,v,q)
        o=pre+[q-prior,math.log(max(q,1.e-10)/max(prior,1.e-10))/23.,
            float(literal(old).casefold()==literal(v).casefold()),float(old is not None and v is not None and literal(old) in literal(v)),
            float(old is not None and v is not None and literal(v) in literal(old))]
        assert len(h)==31 and len(o)==15
        yield v,prop,h,o
        if len(seen)>=4:return
PUBLIC=31+3*96;STATS=PUBLIC+15;DIM=STATS+2*96
class Gate(nn.Module):
    def __init__(self):
        super().__init__()
        self.net=nn.Sequential(nn.Linear(DIM,96),nn.SiLU(),nn.Dropout(.18),nn.Linear(96,32),nn.SiLU(),nn.Linear(32,6))
    def forward(self,x,mode):
        if mode not in MODES:raise ValueError(mode)
        bound={'B':PUBLIC,'S':STATS,'V':DIM}[mode]
        # All arms are initialized identically. Only columns visible to the scorer differ.
        if bound!=DIM:x=F.pad(x[...,:bound],(0,DIM-bound))
        return self.net(x)
def changes_from_cache(m,req,cache):
    out=[];pp={}
    for i,(r,z) in enumerate(zip(req,cache,strict=True)):
        o={k:z[k] for k in ('selected','call','error')};out.append(o)
        if not z['eligible']:continue
        p=m.reader.codec.pack(r['text'],normalized(r['tools'][0]))
        opts=[(path,value_at(o['call'],path),1.,required) for path,_,required,_,_ in p[8]]
        assert as_json(assemble(p[7],opts,0.,False))==as_json(o['call'])
        pp[i]=p,opts
    return out,pp

@torch.inference_mode()
def encode_values(m,first,values):
    # WordPiece content of the exact old and new values, projected through the same frozen weights.
    keys=list(values);codec=m.reader.codec;device=m.reader.device;vec=[]
    for at in range(0,len(keys),512):
        seq=[codec.ids(v)[:64] or (1,) for v in keys[at:at+512]]
        ids=torch.nn.utils.rnn.pad_sequence([torch.tensor(q) for q in seq],batch_first=True).to(device)
        mask=ids.ne(0).unsqueeze(-1)
        h=m.model.base.enc.emb(ids)
        mean=(h*mask).sum(1)/mask.sum(1).clamp_min(1)
        vec.append(first.encode(mean).cpu().numpy())
    return np.concatenate(vec) if vec else np.zeros((0,96),np.float32)
class Bank:
    @torch.inference_mode()
    def __init__(self,m,first,req,cache=None,verify=False):
        self.base,pp=get_base(m,req) if cache is None else changes_from_cache(m,req,cache)
        self.n=len(req);self.eligible=len(pp);self.rows=[];self.calls=[];self.paths=[]
        self.old=[];self.new=[];values={};vectors=[];scalars=[];prior=[];ix=[];self.tested=0
        order=sorted(pp,key=lambda i:len(pp[i][0][0]))
        for at in range(0,len(order),96):
            ids=order[at:at+96]
            data=[torch.as_tensor(a,device=m.reader.device) for a in inputs([pp[i][0] for i in ids])]
            z,b,state,query=first(m.model,*data)
            if verify and at==0:
                full=Readout(m.model).to(m.reader.device);full.load_state_dict({k[5:]:v for k,v in load_file(str(W17/'F17001.safetensors')).items()})
                a1,b1=full(m.model,*data)[0]
                assert torch.equal(z,a1) and torch.equal(b,b1)
                self.tested+=len(ids)
            pr,cl,state,query=[a.float().cpu().numpy() for a in [z.softmax(-1),b.softmax(-1),state,query]]
            for l,i in enumerate(ids):
                p,opts=pp[i]
                for j,(path,old,_,_) in enumerate(opts):
                    for v,prop,h,o in legal_changes(p,opts,j,pr[l,j],cl[l,j]):
                        self.rows.append(i);self.calls.append(prop);self.paths.append(path)
                        self.old.append(old);self.new.append(v)
                        ix.append([values.setdefault(as_json(t),len(values)) for t in (old,v)])
                        vectors.append(np.concatenate([query[l],state[l,j]]));scalars.append(h);prior.append(o)
        self.rows=np.asarray(self.rows,dtype=np.int32)
        self.x=np.zeros((len(ix),DIM),np.float32)
        if ix:
            embed=encode_values(m,first,values)
            old,new=embed[np.array(ix)].transpose(1,0,2)
            self.x[:]=np.concatenate([scalars,np.asarray(vectors),new,prior,old,np.abs(new-old)],1)
            assert np.isfinite(self.x).all()
        self.avail=len(set(self.rows.tolist()))
    def rank(self,gain):
        assert len(gain)==len(self.rows) and np.isfinite(gain).all()
        seen=set();order=[]
        for j in np.argsort(-gain,kind='stable'):
            i=self.rows[j]
            if i not in seen:seen.add(i);order.append(int(j))
        return order
    def predict(self,order):
        out=self.base.copy()
        for j in order:
            i=self.rows[j];o=self.base[i]
            assert o['call'] and o['call']['name']==self.calls[j]['name'] and out[i] is o
            out[i]=dict(o,call=self.calls[j],revision='draft171')
        return out
@torch.inference_mode()
def gains(net,x,mode):
    if not len(x):return np.empty(0,np.float32)
    inp=torch.as_tensor(x,device=next(net.parameters()).device)
    p=torch.cat([net(v,mode) for v in inp.split(4096)])[:,:3].softmax(-1)
    return (p[:,1]-p[:,2]).cpu().numpy()
