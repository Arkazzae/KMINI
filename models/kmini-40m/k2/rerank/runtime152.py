"""Write short scalar values directly when the network selects generation."""
from base152 import *
from model152 import *
from runtime15 import *
from codec152 import extend,annotate,signal152
from base152 import *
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
def document_values(p,z,m,opts):
    # Compare complete start/end pairs, each entirely within a single source.
    out=list(opts)
    cache={}
    for j,(path,t,req,en,desc) in enumerate(p[8]):
        l,q=p[9][j]
        if en or t not in ('integer','string','number') or q[2]<=1:continue
        if t!='string' and m[j,1:23].argmax()>0:continue
        a,i,k=singles(q,t,z[j,:,l-1:l+q[2]-1],[],{})
        if not i:continue
        b,_,_=singles(p,t,z[j],[],cache)
        if a>b:
            gap=float(.5*(a-z[j,0,0]-z[j,1,0])+.5*(m[j,1]-m[j,0]))
            out[j]=(path,parse_span(q,t,i,k),gap,opts[j][3])
    return out

def choose152(option,margin,docs=True):
    r,tool,opts,char,plain=option
    if not docs:opts=plain
    if margin!=None and char:
        opts=list(opts)
        for j,v,gap,adv in char:
            if adv>=margin:
                path,_,_,need=opts[j]
                opts[j]=(path,v,gap,need)
    return r,tool,opts

@torch.inference_mode()
def read152(net,raw,codec,observe=True,bs=64,mirror=False):
    dev=next(net.parameters()).device
    ix=[i for i,p in enumerate(raw) if p['branch']=='general' and not p['error']]
    extended={i:extend(codec,raw[i]['_p']) for i in ix}
    ix.sort(key=lambda i:len(extended[i][0]))
    out=[None]*len(raw)
    for k in range(0,len(ix),bs):
        idx=ix[k:k+bs];rows=[raw[i] for i in idx];packs=[extended[i] for i in idx]
        batch=inputs(packs);b,n=batch[0].shape
        flags=np.zeros((b,n),np.int64);owners=np.zeros_like(flags);arr=np.zeros((b,batch[1].shape[1],7),np.float32)
        for j,(p,x) in enumerate(zip(packs,rows,strict=True)):
            annotate(p,flags[j],owners[j])
            arr[j,:len(p[1])]=signal152(x['_p'],p,x['_sig'])
        rawscore=torch.tensor([p['score'] for p in rows],device=dev)
        show=torch.full((b,),float(observe),device=dev)
        data=[torch.from_numpy(x).to(dev) for x in (*batch,flags,owners,arr)]
        logits=net(*data,rawscore,show)
        sc,z,cl,ar,m,ch=[v.float().cpu().numpy() for v in logits]
        if not np.all((z==-1.e5)|(np.abs(z)<500.)):raise RuntimeError('invalid review scores')
        if mirror:
            pv=[reverse_order(p,arr[j,:len(p[1])]) for j,p in enumerate(packs)]
            shifted=inputs([x[0] for x in pv])
            flags=np.zeros_like(flags);owners=np.zeros_like(owners);arr=np.zeros_like(arr)
            for j,(p,signal) in enumerate(pv):
                arr[j,:len(signal)]=signal
                annotate(p,flags[j],owners[j],packs[j])
            ds=[torch.from_numpy(x).to(dev) for x in (*shifted,flags,owners,arr)]
            r2,w,c2,a2,m2,ch2=[v.float().cpu().numpy() for v in net(*ds,rawscore,show)]
            if not np.all((w==-1.e5)|(np.abs(w)<500.)):raise RuntimeError('invalid reversed scores')
            for j,(p,_) in enumerate(pv):
                for i,opts in enumerate(p[4]):
                    if opts:
                        w[j,i,:,packs[j][4][i]]=w[j,i,:,opts].copy()
                    else:
                        l,q=p[9][i];start=l+p[1][i]-packs[j][1][i]
                        width=q[2]-1
                        if width:w[j,i,:,l:l+width]=w[j,i,:,start:start+width].copy()
            z=np.where(z>-90000,.5*(z+w),z)
            sc,cl,ar,m,ch=(sc+r2)*.5,(cl+c2)*.5,(ar+a2)*.5,(m+m2)*.5,(ch+ch2)*.5
        for j,i in enumerate(idx):
            p=packs[j]
            opts=alternatives(p,z[j],cl[j],ar[j],m[j,:,:23])
            symbols=ch[j].argmax(-1)
            writes=generated(p,m[j],symbols)
            with_doc=document_values(p,z[j],m[j],opts)
            out[i]=(float(sc[j]),p[7],with_doc,writes,opts)
    return out

def finalize(before,edits,config,allow=True,docs=True):
    margin=config['margin'] if allow else None
    prepared=[choose152(x,margin,docs) if x is not None else None for x in edits]
    return finish(before,prepared,config)
class System152(System15):
    def raw(self,rows,observe=True):
        items=self.reader.raw(rows)
        first=initial(items,self.reader.threshold)
        return finalize(first,read152(self.editor,items,self.reader.codec,observe,mirror=self.config['mirror']),self.config)
class Offline152(System152):
    def __init__(self,folder,custom=None,device='cpu'):
        if not __debug__:raise RuntimeError('Assertions required')
        root=Path(folder);d=root/'offline'
        c=read(root/'editor/choice.json');weights=root/'editor/writer.safetensors'
        if sha(weights)!=c['weights'] or sha(root/'general/choice.json')!=c['source']['choice']:raise ValueError('wrong version')
        prev=Offline14(root,custom=custom,device=device)
        super().__init__(prev.model,writernet(prev.model,weights,device),d/'tokenizer.json',c,prev.tools)
