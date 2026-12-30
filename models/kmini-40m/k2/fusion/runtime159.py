"""Joint comparison of the frozen readers. Domain-independent, no action execution."""
from pathlib import Path
import sys
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'transduce'))
from runtime158 import *
from model159 import Judge
def judge(path,dev):
    m=Judge()
    m.load_state_dict(load_file(str(path)))
    return m.to(dev).eval()
class Joint(Context):
    @torch.inference_mode()
    def features(self,model):
        device=next(model.parameters()).device
        options=self.base.copy()
        probs=np.zeros((self.t.size,WIDTH158,4),np.float32)
        added=np.zeros((self.t.size,WIDTH158),bool)
        eligible=np.zeros(self.t.size,bool);confidence=np.zeros((self.t.size,4),np.float32)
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
                    eligible[k]=True;confidence[k]=classes[j]
                teacher_forced(model,x,state,order,options,classes,probs)
        evidence=np.logaddexp.reduce(probs,axis=2)
        assert np.isfinite(evidence).all()
        evidence[~eligible]=0.
        return Board(self,options,evidence,added,eligible,probs,confidence)
WIDTH=WIDTH158
class Board(Choices):
    def __init__(self,ctx,options,evidence,added,eligible,probs,classes):
        super().__init__(ctx,options,evidence,added,eligible)
        self.z=None
        n=ctx.t.size;t=ctx.t
        self.mask=np.arange(WIDTH)[None,:]<np.asarray([len(x) for x in options],int)[:,None]
        assert self.mask.shape==(n,WIDTH)
        self.old=np.asarray([u['call'] is not None for u in ctx.original],bool)
        self.owners=np.zeros(n,np.int64)
        self.data=None
        if not n:return
        f,h,reps,origmask,_=t.data
        feat=np.zeros((n,WIDTH,128),np.float32)
        feat[:,:12,:88]=f
        feat[:,:,0:31]=f[:,0:1,0:31]
        rep=np.zeros((n,WIDTH,reps.shape[-1]),np.float16);rep[:,:12]=reps
        full=feat[:,:,88:]
        full[:,:,0]=eligible[:,None]
        full[:,:,1]=added
        full[t.col,ctx.ids,2]=1.
        full[t.col,t.omit,3]=1.
        prior=ctx.prior.clip(-24.,0.)
        full[:,:,4]=prior/5.
        full[:,:,5]=np.exp(prior)
        full[:,:,6]=np.partition(prior,-2,axis=1)[:,-2,None]/5.
        full[:,:,7]=self.evidence.clip(-24.,0.)/5.
        full[:,:,8]=np.exp(self.evidence)
        full[:,:,9]=evidence.clip(-24.,0.)/5.
        full[:,:,10]=evidence.max(-1,keepdims=True).clip(-24.,0.)/5.
        full[:,:,11]=np.partition(self.evidence,-2,axis=1)[:,-2,None].clip(-24.,0.)/5.
        full[:,:,12:16]=classes[:,None,:].clip(-24.,0.)/5.
        full[:,:,16:20]=np.exp(classes[:,None,:])*eligible[:,None,None]
        full[:,:,20:24]=probs.clip(-24.,0.)/5.
        full[:,:,24:28]=(probs>-9000.)*eligible[:,None,None]
        full[:,:,28]=np.take_along_axis(self.evidence,ctx.ids[:,None],axis=1).clip(-24.,0.)/5.
        full[:,:,29]=self.mask.sum(1,keepdims=True)/float(WIDTH)
        for i,p in enumerate(t.plans):
            if p is None:continue
            base,tool,fields=p;end=base+len(fields)
            self.owners[base:end]=i
            freq=Counter(as_json(options[k][ctx.ids[k]]) for k in range(base,end) if options[k][ctx.ids[k]] is not None)
            for k in range(base,end):
                for j,v in enumerate(options[k]):
                    if v is not None:full[k,j,30]=freq[as_json(v)]-(j==ctx.ids[k])
        for _,sources,typ,k in ctx.examples:
            (_,txt),(_,desc)=sources
            for j,v in enumerate(options[k]):
                if v is None:continue
                q=codec.printable(v)
                a=txt.find(q);b=desc.find(q);y=a+len(q)
                left=a>=0 and (a==0 or not txt[a-1].isalnum())
                right=a>=0 and (y==len(txt) or not txt[y].isalnum())
                full[k,j,31:40]=[len(q)/32.,len(q.split())/5.,a>=0,b>=0,q.casefold() in txt.casefold(),
                    left,right,a/max(1,len(txt)),sum(c.isdigit() for c in q)/max(1,len(q))]
        assert np.isfinite(feat).all() and (self.mask.sum(1)>=1).all()
        assert (self.mask[:,:12]&~added[:,:12]==origmask).all() and (added<=self.mask).all()
        self.data=(feat.clip(-6.,6.).astype(np.float16),h,rep,self.mask)
    @torch.inference_mode()
    def score(self,net):
        if not self.ctx.t.size:return np.empty((0,WIDTH,2),np.float32)
        dev=next(net.parameters()).device
        self.z=np.concatenate([net(*[torch.from_numpy(a[i:i+384]).to(dev) for a in self.data]).cpu().numpy()
                         for i in range(0,self.ctx.t.size,384)])
        assert np.isfinite(self.z).all()
        return self.z
    def picks(self,c,no_new=False):
        if not self.ctx.t.size:return self.ctx.ids.copy()
        p=self.ctx.prior.clip(-12.,0.)
        p[self.added]=-2.
        z=self.z[:,:,0]+c['calibrate']*self.z[:,:,1]+c['prior_scale']*p
        z[self.ctx.t.col,self.ctx.ids]+=c['keep']
        z[self.ctx.t.col,self.ctx.t.omit]+=c['omit']
        z[self.added]+=c['novel']
        if no_new:z[self.added]=-1.e4
        z[~self.mask]=-1.e4
        return z.argmax(-1)
    def recovery(self,ids):
        # Confidence of the least certain changed value. Existing complete proposals keep their original decision threshold.
        result=np.full(len(self.old),100.,np.float32)
        if self.ctx.t.size:
            changed=ids!=self.ctx.ids
            np.minimum.at(result,self.owners[changed],self.z[self.ctx.t.col[changed],ids[changed],1])
        return np.where(self.old,100.,result.clip(-50.,50.))
    def predict(self,c,no_new=False):
        ids=self.picks(c,no_new)
        allow=self.recovery(ids)>=c['recover']
        out=[]
        for i,(p,o) in enumerate(zip(self.ctx.t.plans,self.ctx.t.old,strict=True)):
            if p is None:out.append(o);continue
            k,tool,fields=p
            value=self.call(p,ids[k:k+len(fields)].tolist()) if allow[i] and o['score']>=c['threshold'] else None
            out.append(dict(o,call=value))
        return out
class System159(System158):
    def __init__(self,old,reader,net,c):
        super().__init__(old,reader,c)
        self.ranknet=net
    def table(self,raw,observe=True):
        t=self.prior.table(raw,observe)
        b=Joint(t,raw,self.prior.net,self.prior.config).features(self.net)
        if self.ranknet is not None:b.score(self.ranknet)
        return b
