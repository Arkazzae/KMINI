"""Listwise verification conditioned on both answer proposals and character likelihoods."""
from pathlib import Path
import sys
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'spell'))
from runtime156 import *
from model157 import Verifier
from codec156 import chars,START,OTHER,EOS,LENGTH
def verifier(path,dev):
    m=Verifier()
    m.load_state_dict(load_file(str(path)))
    return m.to(dev).eval()
def default_option(schema,spec):
    path,t,req,en,desc=spec
    if t not in ('string','integer','number','boolean'):return
    try:
        for k in path:schema=schema['properties'][k]
        x=schema.get('default')
        if x is None or not valid(x,t) or (en and x not in en):return
        if type(x)==str and not x.strip():return
        return x
    except (TypeError,KeyError,AttributeError,OverflowError,ValueError):return
def target_chars(x):
    if x is None or not isinstance(x,(str,float,int)):return
    v=chars(x if isinstance(x,str) else as_json(x))
    if v and len(v)<LENGTH and OTHER not in v:return v+[EOS]
def likelihood(net,x,y,state):
    prev=torch.nn.functional.pad(y[:,:-1],(1,0),value=START)
    z=net.decode(prev,state)
    one=z[:,:,:97].gather(-1,y[:,:,None])
    copy=z[:,:,97:].masked_fill(x[:,None,:]!=y[:,:,None],-1.e4)
    lp=torch.cat([one,copy],-1).logsumexp(-1)-z.logsumexp(-1)
    lp=lp.masked_fill(y==0,0.)
    total=lp.sum(-1);length=y.ne(0).sum(-1)
    return torch.stack([total/10.,total/length,lp.amin(-1)/5.,lp[:,0]/5.,lp.gather(1,(length-1)[:,None])[:,0]/5.],1)
@torch.inference_mode()
def score_strings(net,examples,options,out):
    dev=next(net.parameters()).device
    for start in range(0,len(examples),192):
        group=examples[start:start+192]
        width=min(300,24*((len(group[-1][0])+23)//24))
        inputs=np.zeros((len(group),width),np.int64)
        fields=[];choice=[]
        for i,(ids,row,t) in enumerate(group):
            inputs[i,:len(ids)]=ids;fields.append(row)
            for k,v in enumerate(options[row]):
                tokens=target_chars(v)
                if tokens:choice.append((len(tokens),i,row,k,tokens))
        x=torch.from_numpy(inputs).to(dev)
        with torch.autocast(device_type=dev.type,dtype=torch.bfloat16,enabled=x.is_cuda,cache_enabled=False):
            tag,state=net.encode(x)
            out[fields,:,0]=1.
            out[fields,:,1:4]=tag.softmax(-1).cpu().numpy()[:,None,:]
            out[fields,:,4:7]=tag.log_softmax(-1).cpu().numpy()[:,None,:]/5.
            choice.sort(key=lambda t:t[0])
            for i in range(0,len(choice),384):
                sub=choice[i:i+384]
                length=min(LENGTH,((sub[-1][0]+3)//4)*4)
                y=np.zeros((len(sub),length),np.int64)
                idx=[];r=[];c=[]
                for j,(n,m,row,k,ids) in enumerate(sub):
                    y[j,:n]=ids;idx.append(m);r.append(row);c.append(k)
                ix=torch.tensor(idx,device=dev)
                state2=tuple(v.index_select(0,ix) for v in state)
                z=likelihood(net,x.index_select(0,ix),torch.from_numpy(y).to(dev),state2)
                out[r,c,7]=1.
                out[r,c,8:13]=z.float().cpu().numpy()
class Binding(FieldTable):
    @torch.inference_mode()
    def __init__(self,reader,net,cfg,raw,models,spell,observe=True):
        super().__init__(reader,net,cfg,raw,models,observe)
        self.extra=np.zeros((self.size,CAP+2),bool)
        if not self.size:
            self.prior=np.empty((0,CAP+2),np.float32)
            return
        score,lp,values=self.rewrite(spell)
        f,h,reps,mask,old=self.data
        def extend(x):
            return np.concatenate([x,np.zeros((self.size,2,*x.shape[2:]),dtype=x.dtype)],axis=1)
        f,reps,mask=map(extend,(f,reps,mask))
        z=self.z-self.z.max(-1,keepdims=True)
        self.prior=np.where(mask,extend(z),-2.).clip(-15.,0.)
        new=np.zeros((self.size,CAP+2,24),np.float32)
        new[:,:,13]=self.prior/5.
        new[:,:,14]=extend(z==0.)
        new[:,:,15]=extend(self.data[3])
        options=[]
        for item,plan in zip(raw,self.plans,strict=True):
            if plan is None:continue
            base,tool,fields=plan
            for j,(spec,(path,vs,req)) in enumerate(zip(item['_p'][8],fields,strict=True)):
                row=base+j;assert len(options)==row
                options.append(vs)
                given=default_option(tool['parameters'],spec)
                keys={as_json(v):k for k,v in enumerate(vs)}
                if values[row] is not None:
                    new[row,:,16]=score[row]/5.;new[row,:,17]=lp[row]/5.
                for flag,v in enumerate((values[row],given)):
                    if v is None:continue
                    key=as_json(v)
                    if key not in keys:
                        k=len(vs);vs.append(v);keys[key]=k
                        mask[row,k]=True;self.extra[row,k]=True
                        f[row,k,:31]=f[row,0,:31]
                        f[row,k,42]=1.
                        f[row,k,58:64]=[min(6.,len(str(v))/40.),str(v) in item['_p'][6],str(v) in spec[-1],
                                    str(v).isdigit(),str(v).isupper(),str(v)[:1].isupper()]
                    new[row,keys[key],18+flag]=1.
                new[row,:,20]=given is not None
                new[row,:,21]=values[row] is not None
        score_strings(spell,self.examples,options,new)
        ll=np.where(new[:,:,7]>0,new[:,:,8],-1.e4)
        new[:,:,22]=np.where(new[:,:,7]>0,ll-ll.max(-1,keepdims=True),0.)
        new[:,:,23]=self.extra
        assert np.isfinite(new).all() and len(options)==self.size
        self.data=[np.concatenate((f,new.clip(-6.,6.).astype(np.float16)),axis=-1),h,reps,mask,old]
    def logits(self,model):
        if not self.size:return np.empty((0,CAP+2),np.float32)
        return super().logits(model)
    def pick_logits(self,z,cfg):
        return z+cfg['prior_scale']*self.prior
    def output(self,z,cfg):
        return self.predict(self.pick_logits(z,cfg),cfg)
class System157(System15):
    def __init__(self,teacher,editor,models,spell,net,tokenizer,c,prior,custom=None):
        super().__init__(teacher,editor,tokenizer,c,custom)
        self.models=models;self.previous=prior;self.net=net;self.spell=spell
    def table(self,raw,observe=True):
        return Binding(self.reader,self.editor,self.previous,raw,self.models,self.spell,observe)
    def paired(self,raw,observe=True):
        t=self.table(raw,observe)
        return t.first,t.old,t.output(t.logits(self.net),self.config)
    def raw(self,rows,observe=True):
        return self.paired(self.reader.raw(rows),observe)[-1]
