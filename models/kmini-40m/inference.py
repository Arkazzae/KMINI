"""Frozen inference modules, extracted from the corresponding training sources."""
import hashlib, json, math, copy
import numpy as np
import torch
from torch import nn
import torch.nn.functional as F
import schema14 as sc
from model14 import LowRank
from runtime14 import normalized
from runtime166 import rep, as_json
from schema261 import checked, extended, flatten261
from wide_measure import expand
from chooser181 import Bank181, ordering, edits181
VIEWS=('original','reverse','hash')
DIMS33=169
WIDTH34=1280
DESC34=64
def late(m,ptr,table):
    z=table.a;fields=z['fields'].copy()
    changed=[]
    for i,(p,opts) in table.pp.items():
        new=expand(m.reader.codec,p)
        if new is not p:changed.append((i,new))
    changed.sort(key=lambda t:len(t[1][0]))
    for j in range(0,len(changed),48):
        part=changed[j:j+48]
        d=sc.inputs([p for i,p in part])[0]
        u=ptr.encode(m.model.hidden(torch.from_numpy(d).to(m.reader.device))).half().cpu().numpy()
        for k,(i,p) in enumerate(part):
            cells=z['idx'][i,:len(p[1])]
            assert (cells>=0).all()
            fields[cells,:96]=u[k,0]
            fields[cells,96:]=u[k,p[1]]
    return fields

def view32(a, v, cfg):
    """Use only the two actual candidates and the fixed selector's outputs."""
    y0 = a['x'][:, 0].astype(np.float32)
    col = v['cols']
    idx = a['idx']
    n = len(col)
    mask = idx >= 0
    assert np.array_equal(idx[mask], np.arange(n))
    assert np.all(mask[:, 1:] <= mask[:, :-1])
    valid = v['gain'] > -2.
    assert np.array_equal(valid, a['wide'] > 1)
    assert np.all((col[valid] > 0) & (col[valid] < a['wide'][valid]))
    alt = a['x'][np.arange(n), np.where(valid, col, 0)].astype(np.float32)
    coef = np.asarray(cfg['coeff'])[v['op']]
    gain = np.where(valid, v['gain'], 0.)
    z = np.where(valid, gain*coef[:, 0] + coef[:, 1], -10.)
    prob = 1. / (1. + np.exp(-z))
    base = valid & (prob >= cfg['threshold'])
    length = mask.sum(1)
    width = np.repeat(length, length)
    rate = np.repeat((mask & base[idx]).sum(1)/length.clip(1), length)
    meta = np.column_stack((gain, prob, z/10., np.eye(3)[v['op']], valid, base,
                            a['origin']/17., a['greedy']/17., a['wide']/17.,
                            col/17., col >= a['origin'], col >= a['greedy'], width/20., rate))
    x = np.concatenate((a['fields'], y0, alt, meta), axis=1).astype(np.float32)
    assert x.shape == (n, 548) and np.isfinite(x).all()
    return dict(x=x, z=z, valid=valid, col=col, base=base, idx=idx)

def action32(a, z, threshold):
    chosen = a['valid'] & (z >= math.log(threshold/(1.-threshold)))
    return np.where(chosen, a['col'], 0).astype(np.int32)

def edit32(choice):
    return [(int(i), int(choice[i])) for i in np.flatnonzero(choice)]

def permute33(req,mode):
    if mode=='original':return req
    assert mode in VIEWS
    def visit(s):
        if not isinstance(s,dict):return s
        copy0=s.copy()
        props=s.get('properties')
        if isinstance(props,dict):
            keys0=list(props)
            if mode=='reverse':keys0.reverse()
            else:keys0.sort(key=lambda t:hashlib.sha256(str(t).encode('utf-8')).digest())
            copy0['properties']={k:visit(props[k]) for k in keys0}
        if 'items' in s:copy0['items']=visit(s['items'])
        return copy0
    def card(t):
        if 'function' in t:return dict(t,function=card(t['function']))
        return dict(t,parameters=visit(t['parameters']))
    result=[dict(r,tools=[card(t) for t in r['tools']]) for r in req]
    assert req==result
    return result

def clean33(v):
    return {k:v.get(k) for k in ('selected','call','error','intent')}

def collect33(a,raw,final,rep0,model_probability):
    # Aggregates over fields only. Inputs contain no reference function index.
    x,live=rep0
    ids=a['idx'] if a is not None else np.zeros((len(raw),0),np.int32)
    result=[]
    for i,(before,after) in enumerate(zip(raw,final,strict=True)):
        cols=ids[i][ids[i]>=0]
        if len(cols):
            valid=a['valid'][cols]
            take=a['base'][cols]
            p=model_probability[cols]
            spread=[len(cols)/20.,valid.mean(),take.mean(),p.mean(),p.max(),p.min(),p.std(),
                    (4*p*(1-p)).mean(),p[take].min() if take.any() else 0.,p[~take].max() if (~take).any() else 0.]
        else:spread=[0.]*10
        confidence=before.get('score')
        signal=0. if confidence is None else float(np.clip(confidence,-32.,32.))/8.
        values=[float(live[i]),signal,float(confidence is not None),float(bool(before['call'])),
                float(bool(after['call'])),float(before['call']!=after['call']),float(bool(after['error']))]
        result.append([*x[i],*values,*spread])
    features=np.asarray(result,np.float32)
    assert features.shape==(len(raw),153) and np.isfinite(features).all()
    return features

@torch.inference_mode()
def one33(models,req):
    nets,head,writer=models
    m,ptr,*_=nets
    sel,_,cfg=head
    with extended(m):
        b=Bank181(*nets,writer['A'],req)
        if b.pp:
            data=dict(b.a,fields=late(m,ptr,b))
            v=ordering(sel,'D',data)
            view=view32(data,v,cfg)
            choice=action32(view,view['z'],cfg['threshold'])
            assert edit32(choice)==edits181(v,cfg)
            prob=1./(1.+np.exp(-view['z']))
            res=b.change(edit32(choice))
        else:
            view=None;prob=None;res=b.base
        final=checked(req,res)
        ix=rep(m.prior,req,b.base)
        features=collect33(view,b.base,final,ix,prob)
        outputs=list(map(clean33,final))
        assert len(outputs)==len(req)
        return outputs,features

def extras33(req,outputs):
    features=np.empty((len(req),3,16),np.float32)
    assert len(outputs)==3
    for i,items in enumerate(zip(*outputs,strict=True)):
        calls=[x['call'] for x in items]
        values=[x['arguments'] if x else {} for x in calls]
        keysets=[set(v) for v in values]
        tuples=[{(k,as_json(v[k])) for k in v} for v in values]
        for j,o in enumerate(items):
            v=values[j];vs=list(v.values())
            texts=[s for s in vs if type(s)==str]
            sigs=[as_json(t) for t in vs]
            n=max(1,len(v))
            def agree(a,b):return len(a&b)/max(1,len(a|b))
            flags0=[float(calls[j]==q) for q in calls]
            cards=[float(o['selected']==q['selected']) for q in items]
            shares=[agree(tuples[j],s) for s in tuples]
            keys0=[agree(keysets[j],s) for s in keysets]
            features[i,j]=[
                float(j==0),sum(flags0)/3.,sum(cards)/3.,sum(shares)/3.,sum(keys0)/3.,
                shares[0],keys0[0],len(v)/20.,len(texts)/n,
                sum(type(x) in (float,int) for x in vs)/n,sum(type(x)==bool for x in vs)/n,
                sum(type(x) in (list,dict) for x in vs)/n,
                len(set(sigs))/n,min(5.,sum(len(s) for s in texts)/64.),
                min(len(req[i]['text'])/480.,3.),math.log1p(len(req[i]['tools']))/6.]
    return features

def features33(req,outputs,x):
    extras=extras33(req,outputs)
    inp=np.concatenate((x,extras),axis=-1).astype(np.float32)
    assert inp.shape==(len(req),3,DIMS33) and np.isfinite(inp).all()
    active=np.array([[bool(o['call']) and not o['error'] for o in items] for items in zip(*outputs,strict=True)],bool)
    assert np.array_equal(active,x[:,:,140]>0)
    return dict(x=inp,live=active)

class Choice33(nn.Module):
    def __init__(self):
        super().__init__()
        self.approve=nn.Sequential(nn.Linear(153,64),nn.SiLU(),nn.Dropout(.18),nn.Linear(64,24),nn.SiLU(),nn.Linear(24,1))
        self.quality=nn.Sequential(nn.Linear(DIMS33,96),nn.SiLU(),nn.Dropout(.15),nn.Linear(96,48),nn.SiLU())
        self.mix=nn.Sequential(nn.Linear(144,64),nn.SiLU(),nn.Dropout(.10),nn.Linear(64,1))
    def forward(self,x):
        p=self.approve(x[...,:153]).squeeze(-1)
        h=self.quality(x)
        ctx=torch.cat((h,h.mean(1,keepdim=True).expand_as(h),h.amax(1,keepdim=True).expand_as(h)),-1)
        return p,self.mix(ctx).squeeze(-1)

@torch.inference_mode()
def prob33(net,data):
    assert not net.training
    x=torch.as_tensor(data['x'],device=next(net.parameters()).device)
    a,b=net(x)
    probs=a.sigmoid().cpu().numpy()
    z=b.cpu().numpy()
    assert np.isfinite(probs).all() and np.isfinite(z).all()
    return dict(p=probs,z=z,live=data['live'])

def pick33(p,margin,restore,cut):
    live,z=p['live'],p['z']
    n=len(z);ids=np.arange(n)
    scores=np.where(live,z,-np.inf)
    best=scores.argmax(-1)
    quality=scores[ids,best]
    use=live.any(1)&np.where(live[:,0],quality>=z[:,0]+margin,quality>=restore)
    which=np.where(use,best,0)
    veto=live[ids,which]&(p['p'][ids,which]<cut)
    return which,veto

def apply33(outputs,p,policy):
    which,veto=pick33(p,**policy)
    result=[]
    for i,j in enumerate(which):
        v=outputs[j][i]
        result.append(dict(v,call=None,revision='withhold33') if veto[i] else v)
    return result

def choose331(permit,proposal):
    return [v if a['call'] is not None else a for a,v in zip(permit,proposal,strict=True)]

def encode34(c,text,card):
    tool=normalized(card)
    raw=c.t.encode(text,add_special_tokens=False)
    if not 1<=len(raw.ids)<=1024:raise sc.Invalid('query size')
    ids=[2]+[v if v>=16 else 1 for v in raw.ids]+[3]
    off=[(0,0)]+raw.offsets
    meta=flatten261(tool)
    fields=[];minimum=1
    for path,t,required,en,desc in meta:
        key=c.ids(sc.split_name(' '.join(path)))[:12] or (1,)
        opts=[c.ids(str(v))[:12] or (1,) for v in en]
        if not isinstance(desc,str):desc=''
        fields.append((key,opts,desc))
        minimum+=2+len(key)+sum(1+len(s) for s in opts)
    space=WIDTH34-len(ids)-minimum
    if space<2:raise sc.Invalid('schema size')
    name=c.brief(tool)[:space]
    ids.extend(name);space-=len(name)
    owner=[0]*len(ids);pos=[];enum=[];descs=[]
    for j,((path,t,req,en,_),(key,opts,desc)) in enumerate(zip(meta,fields,strict=True)):
        ids.append(12 if req else 13);pos.append(len(ids));ids.append(5+sc.KINDS.index(t));ids.extend(key)
        owner.extend([0]*(len(key)+2))
        d=c.t.encode(desc,add_special_tokens=False)
        take=min(DESC34,len(d.ids),max(0,space//(len(meta)-j)-1))
        if take:
            ids.append(15);owner.append(0)
            space-=take+1
        descs.append((len(ids),d.offsets[:take],desc))
        ids.extend(v if v>=16 else 1 for v in d.ids[:take]);owner.extend([j+1]*take)
        choices=[]
        for v in opts:
            choices.append(len(ids));ids.append(14);ids.extend(v)
            owner.extend([-j-1]+[0]*len(v))
        enum.append(choices)
    ids.append(3);owner.append(0)
    assert len(ids)==len(owner)<=WIDTH34
    return dict(ids=ids,owner=owner,pos=pos,enum=enum,length=len(off),meta=meta,off=off,text=text,desc=descs)

def tensorize34(packs,labels=None):
    n=len(packs);t=(max(len(p['ids']) for p in packs)+15)//16*16
    f=max(1,max(len(p['pos']) for p in packs))
    ids=np.zeros((n,t),np.int32);own=np.zeros_like(ids,dtype=np.int8)
    pos=np.zeros((n,f),np.int16);enum=np.zeros((n,f),bool);length=np.zeros(n,np.int16)
    if labels is not None:
        permit=np.zeros(n,np.float32);sp=np.full((n,f,2),-100,np.int16);bc=np.full((n,f),-100,np.int16)
    for i,p in enumerate(packs):
        u=len(p['ids']);v=len(p['pos'])
        ids[i,:u]=p['ids'];own[i,:u]=p['owner'];pos[i,:v]=p['pos'];length[i]=p['length']
        enum[i,:v]=[bool(e) for e in p['enum']]
        if labels is not None:
            y=labels[i];permit[i]=y['permit']
            if v:sp[i,:v]=y['point'];bc[i,:v]=y['boolean']
    d=dict(ids=ids,own=own,pos=pos,enum=enum,length=length)
    if labels is not None:d.update(permit=permit,span=sp,boolean=bc)
    return d

@torch.no_grad()
def layers34(base):
    enc=base.base.enc
    state={'emb.weight':torch.cat([base.special,enc.emb.weight[16:]])}
    for (i,k),a in zip(base.path,base.deltas,strict=True):
        state[f'blocks.{i}.{k}.weight']=a(getattr(enc.blocks[i],k).weight)
    return enc,state

class Reader34(nn.Module):
    def __init__(self,teacher):
        super().__init__()
        self.keys=[];self.delta=nn.ModuleList()
        for i,k in teacher.path:
            if i>=7:
                self.delta.append(LowRank(getattr(teacher.base.enc.blocks[i],k).weight,6))
                self.keys.append(f'blocks.{i}.{k}.weight')
        self.word=copy.deepcopy(teacher.word).cpu().requires_grad_(True)
        self.field=copy.deepcopy(teacher.field).cpu().requires_grad_(True)
        self.other=nn.Linear(384,2)
        self.boolean=nn.Linear(384,3)
        self.pool=nn.Linear(384,3)
        self.gate=nn.Sequential(nn.LayerNorm(1536),nn.Linear(1536,96),nn.SiLU(),nn.Dropout(.1),
                                nn.Linear(96,32),nn.SiLU(),nn.Linear(32,1))
    def hidden(self,layers,ids):
        enc,state=layers
        overlay=state.copy()
        for k,a in zip(self.keys,self.delta,strict=True):overlay[k]=a(state[k])
        with torch.autocast(device_type=ids.device.type,dtype=torch.bfloat16,enabled=ids.is_cuda,cache_enabled=False):
            return torch.func.functional_call(enc,overlay,(ids,ids.ne(0))).float()
    def forward(self,layers,x):
        ids=x['ids'].long()
        b,n=ids.shape
        h=self.hidden(layers,ids)
        fields=h.gather(1,x['pos'].long()[:,:,None].expand(-1,-1,384))
        q=self.field(fields).view(b,-1,2,96).transpose(1,2)
        k=self.word(h).view(b,n,2,96).permute(0,2,3,1)
        z=(q@k).transpose(1,2)/math.sqrt(96)
        idx=torch.arange(n,device=z.device)
        prompt=idx[None,:]<x['length'][:,None]
        j=1+torch.arange(fields.size(1),device=z.device)[None,:,None]
        own=x['own'][:,None,:]
        allow=torch.where(x['enum'][:,:,None],own.eq(-j),prompt[:,None,:]|own.eq(j))|idx.eq(0)
        z=z.masked_fill(~allow[:,:,None,:],-1.e5)
        z=torch.cat((z,self.other(fields).unsqueeze(-1)),dim=-1)
        weights=self.pool(h).transpose(1,2).masked_fill(~prompt[:,None,:],-1.e5).softmax(-1)
        approval=self.gate(torch.cat([h[:,0],(weights@h).flatten(1)],dim=1)).squeeze(-1)
        return approval,z,self.boolean(fields)

class Permit35(nn.Module):
    def __init__(self):
        super().__init__()
        self.project=nn.Linear(384,16,bias=False)
        self.net=nn.Sequential(nn.Linear(161,48),nn.SiLU(),nn.Dropout(.12),nn.Linear(48,24),nn.SiLU(),nn.Linear(24,1))
    def forward(self,x):
        states=self.project(F.layer_norm(x[:,:768].reshape(-1,2,384),(384,))).flatten(1)
        pooled=F.layer_norm(x[:,768:864],(96,))
        small=F.layer_norm(x[:,864:896],(32,))
        return self.net(torch.cat([states,pooled,small,x[:,-1:]/5.],-1)).squeeze(-1)

