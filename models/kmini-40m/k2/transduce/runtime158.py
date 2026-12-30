"""Learned per-field verification with text and schema pointer alternatives."""
from pathlib import Path
import sys
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'binding'))
from runtime157 import *
import codec158 as codec
from model158 import load158
import math
WIDTH158=17
def beam(net,x,state,tags,beams=3):
    # All beams for a field have the same encoded source.
    which=(tags[:,2]>-6.).nonzero().flatten()
    if not len(which):return {}
    b=len(which);dev=x.device
    rows=which.repeat_interleave(beams)
    state=tuple(p.index_select(0,rows) for p in state)
    src=x.index_select(0,rows)
    score=torch.full((b,beams),-1.e5,device=dev);score[:,0]=0.
    done=torch.zeros(b,beams,dtype=torch.bool,device=dev)
    prev=torch.full((b,beams,1),codec.START,dtype=torch.long,device=dev)
    for step in range(codec.LENGTH):
        p=net.decode(prev.flatten(0,1),state)[:,-1].softmax(-1)
        prob=p[:,:97].clone()
        prob.scatter_add_(1,src.clamp(max=96),p[:,97:])
        lp=prob.clamp_min(1.e-30).log().view(b,beams,97)
        lp[:,:,0]=-1.e5
        if not step:lp[:,:,codec.EOS]=-1.e5
        lp=lp.masked_fill(done[:,:,None],-1.e5)
        lp[:,:,codec.EOS]=torch.where(done,0.,lp[:,:,codec.EOS])
        score,j=(score[:,:,None]+lp).flatten(1).topk(beams,dim=-1)
        select=j//97;tok=j%97
        prev=torch.cat([prev.gather(1,select[:,:,None].expand_as(prev)),tok[:,:,None]],-1)
        done=done.gather(1,select)|tok.eq(codec.EOS)
        if step%5==4 and done.all():break
    return dict(zip(which.tolist(),prev[:,:,1:].tolist(),strict=True))
def extract(txt,t,ptr):
    # Select a nonempty interval, preserving JSON scalar types.
    n=len(txt)
    if n==0:return
    top=min(n,8)
    l,r=np.argpartition(-ptr,top-1,axis=1)[:,:top]
    edges=sorted(((float(ptr[0,i]+ptr[1,j]),int(i),int(j)) for i in l for j in r if i<=j),reverse=True)
    for v,i,j in edges:
        text=txt[i:j+1]
        if not text.strip() or '\u2026' in text or v<-9000:continue
        if t=='string':return text
        try:
            a=json.loads(text)
            if valid(a,t):return a
        except (ValueError,TypeError,OverflowError):pass
def at_positions(needle,txt,ptr):
    if not needle or '\u2026' in needle:return -1.e4
    cur=txt.find(needle);s=-1.e4
    while cur>=0:
        s=np.logaddexp(s,ptr[0,cur]+ptr[1,cur+len(needle)-1])
        cur=txt.find(needle,cur+1)
    return float(s)
def expand(source,typ,vs,ptr,tags,beams):
    items=vs.copy()
    keys=set(map(as_json,items))
    def add(v):
        if v is None or as_json(v) in keys:return
        keys.add(as_json(v));items.append(v)
    for seq in beams:add(codec.decode(seq,typ))
    channels=[]
    for (offset,txt),category in zip(source,(1,3),strict=True):
        points=ptr[:,offset:offset+len(txt)]
        channels.append((txt,points,tags[category]))
        add(extract(txt,typ,points))
    assert len(items)<=WIDTH158
    m=np.full((WIDTH158,4),-1.e4,np.float32)
    for j,val in enumerate(items):
        if val is None:m[j,0]=tags[0];continue
        needle=codec.printable(val)
        for k,(txt,p,conf) in enumerate(channels):
            m[j,k+1]=conf+at_positions(needle,txt,p)
    return items,m
def teacher_forced(net,x,state,order,options,y_tags,out):
    queue=[]
    for i,slot in enumerate(order):
        for j,value in enumerate(options[slot]):
            ids=target_chars(value)
            if ids:queue.append((len(ids),i,slot,j,ids))
    queue.sort(key=lambda t:t[0])
    for start in range(0,len(queue),240):
        block=queue[start:start+240];n=block[-1][0];target=np.zeros((len(block),n),np.int64)
        rows=[];slots=[];cols=[]
        for i,(l,k,s,j,ids) in enumerate(block):
            rows.append(k);slots.append(s);cols.append(j);target[i,:l]=ids
        ix=torch.tensor(rows,device=x.device)
        z=likelihood(net,x.index_select(0,ix),torch.from_numpy(target).to(x.device),tuple(t.index_select(0,ix) for t in state))
        lp=z[:,0].float().cpu().numpy()*10.
        out[slots,cols,3]=y_tags[rows,2]+lp
class Context:
    def __init__(self,t,raw,verifier_net,config):
        self.t=t
        logits=t.logits(verifier_net)
        self.original=t.output(logits,config)
        z=t.pick_logits(logits,config).copy()
        z[t.col,t.original]+=config['keep']
        z[t.col,t.omit]+=config['omit']
        self.ids=z.argmax(-1)
        self.prior=np.full((t.size,WIDTH158),-1.e4,np.float32)
        self.prior[:,:z.shape[1]]=np.maximum(-1.e4,z-z.max(1,keepdims=True))
        self.base=[];self.examples=[]
        for i,p in enumerate(t.plans):
            if p is None:continue
            base,tool,fields=p
            for j,(path,vs,required) in enumerate(fields):
                spec=raw[i]['_p'][8][j];slot=base+j
                assert len(self.base)==slot
                self.base.append(vs)
                encoded=codec.field(raw[i]['_p'][6],spec,codec.raw_default(tool['parameters'],path))
                if encoded is not None:self.examples.append((*encoded,spec[1],slot))
        self.examples.sort(key=lambda e:len(e[0]))
        assert len(self.base)==t.size
    @torch.inference_mode()
    def features(self,model):
        device=next(model.parameters()).device
        options=self.base.copy()
        probs=np.zeros((self.t.size,WIDTH158,4),np.float32)
        added=np.zeros((self.t.size,WIDTH158),bool)
        eligible=np.zeros(self.t.size,bool)
        for pos in range(0,len(self.examples),128):
            batch=self.examples[pos:pos+128]
            n=min(codec.WIDTH,24*((len(batch[-1][0])+23)//24))
            x=np.zeros((len(batch),n),np.int64);order=[]
            for j,(ids,_,_,k) in enumerate(batch):
                x[j,:len(ids)]=ids;order.append(k)
            with torch.autocast(device_type=device.type,dtype=torch.bfloat16,enabled=device.type=='cuda',cache_enabled=False):
                x=torch.from_numpy(x).to(device)
                y,z,state=model.readout(x)
                y=y.log_softmax(-1);pred=beam(model,x,state,y)
                ptr=z.log_softmax(2).cpu().numpy();classes=y.cpu().numpy()
                for j,(_,src,t,k) in enumerate(batch):
                    opts,out=expand(src,t,self.base[k],ptr[j],classes[j],pred.get(j,[]))
                    probs[k]=out;options[k]=opts;added[k,len(self.base[k]):len(opts)]=True
                    eligible[k]=True
                teacher_forced(model,x,state,order,options,classes,probs)
        evidence=np.logaddexp.reduce(probs,axis=2)
        assert np.isfinite(evidence).all()
        evidence[~eligible]=0.
        return Choices(self,options,evidence,added,eligible)
class Choices:
    def __init__(self,ctx,options,evidence,added,eligible):
        self.ctx=ctx;self.options=options;self.added=added;self.eligible=eligible
        self.evidence=evidence-evidence.max(axis=1,keepdims=True)
    def picks(self,config,no_new=False):
        z=self.ctx.prior.copy()
        z[self.added]=-1.e4 if no_new else -config['novel']
        if config['weight']:
            z+=config['weight']*np.maximum(-config['clip'],self.evidence)
        ids=self.ctx.t.col
        z[ids,self.ctx.ids]+=config['keep']*self.eligible
        z[ids,self.ctx.t.omit]+=config['omit']*self.eligible
        return z.argmax(-1)
    def call(self,p,key):
        k,tool,fields=p
        return assemble(tool,[(path,self.options[k+j][v],1.,r) for j,((path,_,r),v) in enumerate(zip(fields,key,strict=True))],0.,False)
    def predict(self,config,no_new=False):
        ids=self.picks(config,no_new).tolist()
        out=[]
        for p,o in zip(self.ctx.t.plans,self.ctx.t.old,strict=True):
            if p is None:out.append(o);continue
            k,tool,fields=p
            value=self.call(p,ids[k:k+len(fields)]) if o['score']>=config['threshold'] else None
            out.append(dict(o,call=value))
        return out
class System158(System15):
    def __init__(self,old,net,c):
        self.model=old.model;self.editor=old.editor;self.reader=old.reader;self.tools=old.tools
        self.prior=old;self.net=net;self.config=c
    def table(self,raw,observe=True):
        t=self.prior.table(raw,observe)
        return Context(t,raw,self.prior.net,self.prior.config).features(self.net)
    def paired(self,raw,observe=True):
        choices=self.table(raw,observe)
        return choices.ctx.t.first,choices.ctx.original,choices.predict(self.config)
    def raw(self,rows,observe=True):
        return self.paired(self.reader.raw(rows),observe)[-1]
