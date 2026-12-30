"""Write short scalar values directly when the network selects generation."""
from base151 import *
from model151 import *
from runtime15 import *
from base151 import *
def generated(p,m,chars):
    result=[]
    for j,(path,t,req,en,desc) in enumerate(p[8]):
        if en or t not in ('integer','string','number'):continue
        row=chars[j].tolist()
        if 0 not in row or not row[0]:continue
        text=''.join(chr(31+k) for k in row[:row.index(0)])
        if not text.strip():continue
        if t=='string':value=text
        else:
            try:value=json.loads(text)
            except (ValueError,TypeError,OverflowError):continue
            if not valid(value,t):continue
        a=m[j];base=a[1] if t=='string' else a[1:23].max()
        result.append((j,value,float(a[23]-a[0]),float(a[23]-base)))
    return result
def choose151(option,margin):
    r,tool,opts,char=option
    if margin!=None and char:
        opts=list(opts)
        for j,v,gap,adv in char:
            if adv>=margin:
                path,_,_,need=opts[j]
                opts[j]=(path,v,gap,need)
    return r,tool,opts

@torch.inference_mode()
def read151(net,raw,observe=True,bs=128,mirror=False):
    dev=next(net.parameters()).device
    ix=[i for i,p in enumerate(raw) if p['branch']=='general' and not p['error']]
    ix.sort(key=lambda i:len(raw[i]['_p'][0]))
    out=[None]*len(raw)
    for k in range(0,len(ix),bs):
        idx=ix[k:k+bs];rows=[raw[i] for i in idx];packs=[x['_p'] for x in rows]
        batch=inputs(packs);b,n=batch[0].shape
        flags=np.zeros((b,n),np.int64);arr=np.zeros((b,batch[1].shape[1],7),np.float32)
        for j,(p,x) in enumerate(zip(packs,rows,strict=True)):
            flags[j,:p[2]]=shape(p)
            arr[j,:len(p[1])]=x['_sig']
        rawscore=torch.tensor([p['score'] for p in rows],device=dev)
        show=torch.full((b,),float(observe),device=dev)
        data=[torch.from_numpy(x).to(dev) for x in (*batch,flags,arr)]
        logits=net(*data,rawscore,show)
        sc,z,cl,ar,m,ch=[v.float().cpu().numpy() for v in logits]
        if mirror:
            pv=[reverse_order(p,x['_sig']) for p,x in zip(packs,rows,strict=True)]
            shifted=inputs([x[0] for x in pv])
            for j,(p,signal) in enumerate(pv):arr[j,:len(signal)]=signal
            ds=[torch.from_numpy(x).to(dev) for x in (*shifted,flags,arr)]
            r2,w,c2,a2,m2,ch2=[v.float().cpu().numpy() for v in net(*ds,rawscore,show)]
            for j,(p,_) in enumerate(pv):
                for i,opts in enumerate(p[4]):
                    if opts:
                        w[j,i,:,packs[j][4][i]]=w[j,i,:,opts].copy()
            stop_at=np.arange(n)[None,None,None,:]<batch[2][:,None,None,None]
            z=np.where((z>-90000)&((batch[4][:,:,0]>0)[:,:,None,None]|stop_at),.5*(z+w),z)
            sc,cl,ar,m,ch=(sc+r2)*.5,(cl+c2)*.5,(ar+a2)*.5,(m+m2)*.5,(ch+ch2)*.5
        for j,i in enumerate(idx):
            p=packs[j]
            opts=alternatives(p,z[j],cl[j],ar[j],m[j,:,:23])
            symbols=ch[j].argmax(-1)
            writes=generated(p,m[j],symbols)
            out[i]=(float(sc[j]),p[7],opts,writes)
    return out

def finalize(before,edits,config,allow=True):
    margin=config['margin'] if allow else None
    prepared=[choose151(x,margin) if x is not None else None for x in edits]
    return finish(before,prepared,config)
class System151(System15):
    def raw(self,rows,observe=True):
        items=self.reader.raw(rows)
        first=initial(items,self.reader.threshold)
        return finalize(first,read151(self.editor,items,observe,mirror=self.config['mirror']),self.config)
class Offline151(System151):
    def __init__(self,folder,custom=None,device='cpu'):
        if not __debug__:raise RuntimeError('Assertions required')
        root=Path(folder);d=root/'offline'
        c=read(root/'editor/choice.json');weights=root/'editor/writer.safetensors'
        if sha(weights)!=c['weights'] or sha(root/'general/choice.json')!=c['source']['choice']:raise ValueError('wrong version')
        prev=Offline14(root,custom=custom,device=device)
        super().__init__(prev.model,writernet(prev.model,weights,device),d/'tokenizer.json',c,prev.tools)
