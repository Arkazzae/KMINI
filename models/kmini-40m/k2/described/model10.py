"""KMINI v10. Neural retrieval and reading. No dataset, vocabulary of rooms or matching rules."""
from base10 import *
import torch
from torch import nn
from torch.nn import functional as F
from tokenizers import Tokenizer
from safetensors.torch import load_file,save_file
sys.path.insert(0,str(K/'enc'))
from model import Encoder,Config
from functools import lru_cache
MAX_F=12
MAX_E=12
MAX_V=16
class Tokenize:
    def __init__(self,path):
        self.t=Tokenizer.from_file(str(path));self.t.no_truncation();self.t.no_padding()
    @lru_cache(maxsize=16384)
    def val(self,x):
        return tuple(self.t.encode(str(x).replace('_',' '),add_special_tokens=False).ids)
    def query(self,text):
        e=self.t.encode(text,add_special_tokens=False)
        if not e.ids or len(e.ids)>180:raise ValueError('request must contain 1–180 wordpieces')
        return [2]+e.ids+[3],[(0,0)]+e.offsets
    def names(self,tools,device):
        ids=[set(self.val(t['name'])) for t in tools]
        vocab=sorted(set.union(*ids))
        assert all(ids) and 1<=len(ids)<=512 and len(set(t['name'] for t in tools))==len(ids)
        h=torch.tensor([[int(i in item) for i in vocab] for item in ids],device=device,dtype=torch.float32)
        return torch.tensor(vocab,device=device),h
    def pack(self,text,query,card,menus=None,fields=None):
        words,off=query;p=card['parameters'];props=p['properties'];must=p.get('required',[])
        keys=list(props) if fields is None else list(fields)
        assert set(keys)==set(props) and 1<=len(keys)<=MAX_F and set(must)<=set(keys)
        ids=words[:];pos=[];choices=[];enc=[]
        for k in keys:
            spec=props[k];typ=spec['type']
            assert typ in ('integer','string')
            opts=(menus or {}).get(k,spec.get('enum',[]))
            if opts:
                assert len(opts)<=MAX_E and len(set(opts))==len(opts)
                if not all(type(v)==(int if typ=='integer' else str) for v in opts):raise ValueError('enum type')
            elif 'enum' in spec:raise ValueError('empty enum')
            choices.append(opts)
            ev=[self.val(v) for v in opts]
            if any(not a or len(a)>MAX_V for a in ev):raise ValueError('enum label length')
            enc.append(ev)
            pos.append(len(ids))
            ids.append(5+(typ=='integer')+2*(k in must)+4*bool(opts))
            ids.extend(self.val(k))
        ids.append(3)
        if len(ids)>256:raise ValueError('request and schema exceed 256 tokens')
        return (ids,pos,off,keys,choices,enc,card,text)
def decode(p,span,cls):
    _,_,off,keys,choices,_,card,text=p
    args={}
    for k,opt,(i,j),idx in zip(keys,choices,span,cls):
        if opt:
            if idx==0:continue
            if idx==1 or idx-2>=len(opt):return None
            args[k]=opt[idx-2]
        else:
            if i==j==0:continue
            if not (0<i<=j<len(off)):return None
            v=text[off[i][0]:off[j][1]]
            if not v:return None
            if card['parameters']['properties'][k]['type']=='integer':
                try:
                    value=json.loads(v)
                    if type(value)!=int:return None
                    v=value
                except ValueError:return None
            args[k]=v
    if not set(card['parameters'].get('required',[]))<=set(args):return None
    return dict(name=card['name'],arguments=args)
def label(p,row):
    _,_,off,keys,choices=p[:5];a=row['answer']['arguments'];sp=[];cl=[]
    starts={l:i for i,(l,h) in enumerate(off) if h>l};ends={h:i for i,(l,h) in enumerate(off) if h>l}
    for k,opts in zip(keys,choices):
        if k not in a:
            sp.append([0,0]);cl.append(0 if opts else -100)
        else:
            l,r=row['spans'][k];sp.append([starts[l],ends[r]])
            cl.append(opts.index(a[k])+2 if opts else -100)
    assert canonical(decode(p,sp,cl))==canonical(row['answer'])
    return sp,cl
def tt(a,device):return torch.from_numpy(a).to(device)
def queries(q,device):
    n=(max(len(a[0]) for a in q)+15)//16*16
    ids=np.zeros((len(q),n),dtype=np.int64)
    for i,(w,_) in enumerate(q):ids[i,:len(w)]=w
    return tt(ids,device)
def arrays(p):
    mf=max(len(z[1]) for z in p);me=max(1,max(len(e) for z in p for e in z[5]))
    mv=max([1]+[len(a) for z in p for e in z[5] for a in e])
    b=len(p)
    n=(max(len(z[0]) for z in p)+15)//16*16
    ids=np.zeros((b,n),dtype=np.int64);pos=np.zeros((b,mf),np.int64)
    lens=np.zeros((b,),np.int64);opts=np.zeros((b,mf,me,mv),np.int32)
    for i,(w,fields,o,_,_,en,*_) in enumerate(p):
        ids[i,:len(w)]=w;pos[i,:len(fields)]=fields;lens[i]=len(o)
        for j,labels in enumerate(en):
            for k,vl in enumerate(labels):opts[i,j,k,:len(vl)]=vl
    return ids,pos,lens,opts
class Network(nn.Module):
    def __init__(self):
        super().__init__()
        self.enc=Encoder(Config())
        self.word=nn.Linear(384,192)
        self.field=nn.Linear(384,192)
        self.gate=nn.Linear(384,1)
        self.semantic=nn.Sequential(nn.Linear(384,384),nn.SiLU(),nn.Linear(384,384))
        self.select=nn.Sequential(nn.Linear(10,48),nn.SiLU(),nn.Linear(48,24),nn.SiLU(),nn.Linear(24,1))
        self.reject=nn.Sequential(nn.Linear(10,48),nn.SiLU(),nn.Linear(48,2))
    def hidden(self,ids):
        with torch.autocast(device_type=ids.device.type,dtype=torch.bfloat16,enabled=ids.is_cuda):
            return self.enc(ids,ids.ne(0)).float()
    def route(self,ids,names):
        # Shared lexical embeddings and learned recognition of name tokens, including absent paraphrased verbs.
        tokens,titles=names
        h=self.hidden(ids)
        occur=ids.unsqueeze(2).eq(tokens[None,None,:])
        gate=self.gate(h)
        copy=(occur*gate.sigmoid()).amax(1)
        vec=F.normalize(self.enc.emb(tokens).float().detach(),dim=-1)
        latent=self.semantic(h[:,0])@vec.T
        coverage=copy+(1-copy)*latent.sigmoid()
        z=12*((coverage*2-1)@titles.T)/titles.sum(-1).sqrt()
        return z,latent,gate.squeeze(-1),occur
    def read(self,ids,pos,lens,options):
        b,n=ids.shape
        h=self.hidden(ids)
        fields=torch.gather(h,1,pos.unsqueeze(-1).expand(-1,-1,384))
        q=self.field(fields).view(b,-1,2,96).transpose(1,2)
        k=self.word(h).view(b,n,2,96).permute(0,2,3,1)
        z=(q@k).transpose(1,2)/math.sqrt(96)
        z=z.masked_fill(torch.arange(n,device=z.device)[None,None,None,:]>=lens[:,None,None,None],-1.e5)
        return z,self.enum(z,ids,options)
    def enum(self,z,ids,options):
        # Learn to choose a supplied index or reject. A soft pointer distribution, not a decoded
        # substring, is compared to each variable-length option using the shared subword table.
        p=z.softmax(-1);left,right=p.unbind(2)
        inside=(left.cumsum(-1)-right.cumsum(-1)+right).clamp(0,1)
        inside=inside*(torch.arange(ids.size(1),device=z.device)>0)
        def vec(tokens):
            return F.normalize(F.embedding(tokens,self.enc.emb.weight.detach()[:,:48]).float(),dim=-1)
        x=vec(ids)
        u=left@x;v=right@x;pooled=F.normalize(inside@x,dim=-1)
        m=options.ne(0);ln=m.sum(-1,keepdim=True)
        a=vec(options)
        full=F.normalize((a*m.unsqueeze(-1)).sum(-2),dim=-1)
        fst=a[:,:,:,0]
        last=vec(options.gather(-1,(ln-1).clamp_min(0)).squeeze(-1))
        def cos(x,y):return (x.unsqueeze(2)*y).sum(-1)
        sim=[cos(u,fst),cos(v,last),cos(pooled,full)]
        size=ln.squeeze(-1).float()
        diff=(size-inside.sum(-1,keepdim=True)).abs()
        stats=[left[:,:,0],right[:,:,0],left.amax(-1),right.amax(-1)]
        features=torch.stack(sim+[1/(1+diff),size/6.,sim[0]*sim[1]]+[t.unsqueeze(-1).expand_as(size) for t in stats],dim=-1)
        invalid=size.eq(0)
        masked=features.masked_fill(invalid.unsqueeze(-1),-2.)
        best=masked.amax(2)
        value=self.select(features).squeeze(-1).masked_fill(invalid,-1.e5)
        return torch.cat([self.reject(best),value],dim=-1)
def from_v9(seed):
    source(seed)
    torch.manual_seed(10000+seed)
    net=Network()
    state={k:v for k,v in load_file(str(parent(seed))).items() if k.startswith(('enc.','word.','field.'))}
    missing,extra=net.load_state_dict(state,strict=False)
    assert not extra and all(k.startswith(('gate.','semantic.','select.','reject.')) for k in missing)
    return net.cuda()
def loadmodel(path,device):
    net=Network();net.load_state_dict(load_file(str(path)))
    return net.eval().to(device)
@torch.inference_mode()
def predict(net,tok,tools,texts,menus=None,forced=None,bs=96):
    dev=next(net.parameters()).device
    net.eval()
    names=tok.names(tools,dev)
    result=[]
    for start in range(0,len(texts),bs):
        t=texts[start:start+bs]
        q=[tok.query(text) for text in t]
        rank=net.route(queries(q,dev),names)[0].topk(min(len(tools),16),dim=1).indices.tolist()
        ids=[r[0] if forced is None else forced[start+i] for i,r in enumerate(rank)]
        pack=[tok.pack(v,q[j],tools[ids[j]],None if menus is None else menus[start+j]) for j,v in enumerate(t)]
        span,cls=net.read(*[tt(a,dev) for a in arrays(pack)])
        sp=span.argmax(-1).tolist();cl=cls.argmax(-1).tolist()
        result.extend(dict(rank=r,selected=i,call=decode(p,s,c)) for r,i,p,s,c in zip(rank,ids,pack,sp,cl))
    return result
