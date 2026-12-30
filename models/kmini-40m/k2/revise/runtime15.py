"""Frozen v14 routing plus a trained second read of its proposed argument boundaries."""
from model15 import *
from decode15 import *
from runtime14 import decision,Offline14,normalized
class Drafts(Engine):
    def _pairs(self,pairs,out,bs):
        pairs.sort(key=lambda t:len(t[2][0]))
        result=defaultdict(list)
        for start in range(0,len(pairs),bs):
            items=pairs[start:start+bs]
            inp=inputs([x[2] for x in items])
            r,z,c,a=self.model(*(torch.from_numpy(x).to(self.device) for x in inp))
            info=compact((r,z,c,a),torch.from_numpy(inp[3]).to(self.device),torch.from_numpy(inp[2]).to(self.device))[1].half().float().cpu().numpy()
            r=r.tolist();sp=z.argmax(-1).cpu().numpy();cl=c.argmax(-1).cpu().numpy()
            act=(a>0).cpu().numpy()
            for k,(i,j,p,err) in enumerate(items):
                call=None if err else decode14(p,sp[k],cl[k],act[k])
                result[i].append((r[k],j,call,err,p,info[k,:len(p[1])].copy()))
        for i,items in result.items():
            items.sort(key=lambda x:(-x[0],x[1]))
            score,j,call,err,p,signal=items[0]
            out[i]=dict(selected=j,rank=[x[1] for x in items[:16]],call=call,error=err,score=score,branch='general',_p=p,_sig=signal)
        pairs.clear()

def initial(raw,cut):
    return [dict(selected=p['selected'],rank=p['rank'],branch=p['branch'],error=p['error'],score=p['score'],
                 call=decision(p,cut)) for p in raw]

def reverse_order(p,signal):
    # Reorder serialized field blocks, keeping the logical output slots intact.
    if len(p[1])<2:return p,signal
    ptr=signal.copy()
    starts=[j-1 for j in p[1]]+[len(p[0])-1]
    ids=list(p[0][:starts[0]]);pos=list(p[1]);menu=list(p[4])
    for j in reversed(range(len(pos))):
        shift=len(ids)-starts[j];pos[j]+=shift
        ids.extend(p[0][starts[j]:starts[j+1]])
        menu[j]=[x+shift for x in p[4][j]]
        if menu[j]:
            for z in (0,1):
                if ptr[j,z]>0:ptr[j,z]+=shift
    ids.append(p[0][-1])
    return (ids,pos,p[2],p[3],menu,*p[5:]),ptr

@torch.inference_mode()
def review(net,raw,observe=True,bs=128,mirror=False):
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
        sc,z,cl,ar,m=[v.float().cpu().numpy() for v in logits]
        if mirror:
            pv=[reverse_order(p,x['_sig']) for p,x in zip(packs,rows,strict=True)]
            shifted=inputs([x[0] for x in pv])
            for j,(p,signal) in enumerate(pv):arr[j,:len(signal)]=signal
            ds=[torch.from_numpy(x).to(dev) for x in (*shifted,flags,arr)]
            r2,w,c2,a2,m2=[v.float().cpu().numpy() for v in net(*ds,rawscore,show)]
            for j,(p,_) in enumerate(pv):
                for i,opts in enumerate(p[4]):
                    if opts:
                        w[j,i,:,packs[j][4][i]]=w[j,i,:,opts].copy()
            stop_at=np.arange(n)[None,None,None,:]<batch[2][:,None,None,None]
            z=np.where((z>-90000)&((batch[4][:,:,0]>0)[:,:,None,None]|stop_at),.5*(z+w),z)
            sc,cl,ar,m=(sc+r2)*.5,(cl+c2)*.5,(ar+a2)*.5,(m+m2)*.5
        for j,i in enumerate(idx):
            p=packs[j]
            opts=alternatives(p,z[j],cl[j],ar[j],m[j])
            out[i]=(float(sc[j]),p[7],opts)
    return out
def finish(before,edits,config):
    threshold=config['threshold'];mix=config['mix']
    out=[]
    for p,item in zip(before,edits,strict=True):
        if item is None:
            out.append(dict(p,first=p['call']));continue
        r,tool,options=item
        score=mix*p['score']+(1-mix)*r
        value=assemble(tool,options,config['bias'],config['force']) if score>=threshold else None
        out.append(dict(p,call=value,score=score,first=p['call'],first_score=p['score']))
    return out
class System15:
    def __init__(self,teacher,editor,tokenizer,c,custom=None):
        self.model=teacher
        self.reader=Drafts(teacher,tokenizer,c['source']['cut'])
        self.editor=editor
        self.tools=custom;self.config=c
    def raw(self,rows,observe=True):
        items=self.reader.raw(rows)
        first=initial(items,self.reader.threshold)
        return finish(first,review(self.editor,items,observe,mirror=self.config['mirror']),self.config)
    def result(self,text,tools=None,menus=None):
        return self.raw([dict(text=text,tools=tools if tools is not None else self.tools,menus=menus)])[0]
    def __call__(self,text,tools=None):return self.result(text,tools)['call']
class Offline15(System15):
    def __init__(self,folder,custom=None,device='cpu'):
        if not __debug__:raise RuntimeError('Assertions required')
        root=Path(folder);d=root/'offline'
        c=read(root/'editor/choice.json');weights=root/'editor/editor.safetensors'
        if sha(weights)!=c['weights'] or sha(root/'general/choice.json')!=c['source']['choice']:raise ValueError('wrong version')
        prev=Offline14(root,custom=custom,device=device)
        super().__init__(prev.model,editnet(prev.model,weights,device),d/'tokenizer.json',c,prev.tools)
