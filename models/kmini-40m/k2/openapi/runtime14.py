"""Pure, stateless proposals. No API transports, generator or test imports."""
from model14 import *

def normalized(d):
    t=d.get('function',d);p=t['parameters']
    if clean_type(p.get('type','object'))!='object' or not isinstance(p.get('properties',{}),dict):
        raise Invalid('object schema expected')
    props={k:dict(v,type=clean_type(v.get('type'))) for k,v in p.get('properties',{}).items()}
    if not isinstance(t['name'],str) or not t['name'].strip():raise Invalid('name')
    return dict(name=t['name'],description=t.get('description') or '',
                parameters=dict(type='object',properties=props,required=p.get('required') or []))

def with_options(t,m):
    if not m:return t
    pa=t['parameters']
    props={k:(dict(v,enum=m[k]) if m.get(k) else v) for k,v in pa['properties'].items()}
    return dict(t,parameters=dict(pa,properties=props))

def decision(p,cut):
    if p['error'] or (p['score'] is not None and p['score']<cut):return None
    return p['call']

def failed(reason='input',branch='none'):
    return dict(selected=None,rank=[],call=None,error=reason,score=None,branch=branch)
class Engine:
    def __init__(self,net,tokenizer,threshold=0.):
        self.model=net.eval()
        self.device=next(net.parameters()).device
        self.tok=TypedTokens(tokenizer);self.codec=Codec(tokenizer)
        self.threshold=threshold
    @torch.inference_mode()
    def classify(self,groups):
        vec=[style(self.codec,t) for ts in groups for t in ts]
        if not vec:return []
        scores=[]
        for i in range(0,len(vec),256):
            v=vec[i:i+256]
            buf=np.zeros((len(v),80),np.int64)
            for k,seq in enumerate(v):buf[k,:len(seq)]=seq
            h=self.model.catalog(torch.from_numpy(buf).to(self.device))
            scores.extend(self.model.switch(h).flatten().tolist())
        out=[];i=0
        for ts in groups:
            out.append(math.fsum(scores[i:i+len(ts)])/len(ts));i+=len(ts)
        return out
    def _old(self,rows,ts,ix,out):
        try:
            p=propose(self.model.base,self.tok,ts,[rows[i]['text'] for i in ix],
                      [rows[i].get('menus') for i in ix])
            for i,a in zip(ix,p,strict=True):out[i]=dict(a,error='',branch='legacy',score=None)
        except (ValueError,TypeError,KeyError,AssertionError,IndexError):
            if len(ix)==1:out[ix[0]]=failed('unsupported_input','legacy')
            else:
                k=len(ix)//2
                self._old(rows,ts,ix[:k],out);self._old(rows,ts,ix[k:],out)
    def _pairs(self,pairs,out,bs):
        pairs.sort(key=lambda t:len(t[2][0]))
        result=defaultdict(list)
        for start in range(0,len(pairs),bs):
            items=pairs[start:start+bs]
            inp=inputs([x[2] for x in items])
            r,z,c,a=self.model(*(torch.from_numpy(x).to(self.device) for x in inp))
            r=r.tolist();sp=z.argmax(-1).cpu().numpy();cl=c.argmax(-1).cpu().numpy()
            act=(a>0).cpu().numpy()
            for k,(i,j,p,err) in enumerate(items):
                call=None if err else decode14(p,sp[k],cl[k],act[k])
                result[i].append((r[k],j,call,err))
        for i,items in result.items():
            items.sort(key=lambda x:(-x[0],x[1]))
            score,j,call,err=items[0]
            out[i]=dict(selected=j,rank=[x[1] for x in items[:16]],call=call,error=err,score=score,branch='general')
        pairs.clear()
    @torch.inference_mode()
    def raw(self,rows,bs=112):
        # Rows contain just text, tools and optional externally supplied enum menus.
        out=[failed() for x in rows]
        same={};groups={};ix=defaultdict(list)
        for i,x in enumerate(rows):
            try:
                ts=x['tools']
                key=id(ts)
                if key not in same:
                    if not 1<=len(ts)<=512:continue
                    a=[normalized(t) for t in ts]
                    if len({t['name'] for t in a})!=len(ts):continue
                    sign=json.dumps(a,ensure_ascii=False)
                    same[key]=sign
                    groups.setdefault(sign,a)
                ix[same[key]].append(i)
            except (TypeError,KeyError,ValueError,AttributeError):continue
        routing=self.classify(list(groups.values()))
        todo=[]
        for (k,ts),logit in zip(groups.items(),routing,strict=True):
            if logit>0:
                self._old(rows,ts,ix[k],out)
                continue
            for i in ix[k]:
                s=rows[i]['text']
                try:q=self.codec.text(s)
                except (ValueError,TypeError):continue
                for j,t in enumerate(ts):
                    t=with_options(t,rows[i].get('menus'))
                    try:p=self.codec.pack(s,t,q);err=''
                    except (ValueError,TypeError,AttributeError,OverflowError):
                        # Keep unsupported candidates in the ranking. A win is scored as an input error.
                        p=self.codec.pack(s,dict(t,parameters={}),q);err='unsupported_input'
                    todo.append((i,j,p,err))
                if len(todo)>=4096:self._pairs(todo,out,bs)
        self._pairs(todo,out,bs)
        return out
    def result(self,text,tools=None,menus=None):
        p=self.raw([dict(text=text,tools=tools if tools is not None else self.tools,menus=menus)])[0]
        return dict(p,call=decision(p,self.threshold))
    def __call__(self,text,tools=None):return self.result(text,tools)['call']

class Offline14(Engine):
    def __init__(self,folder,custom=None,device='cpu'):
        if not __debug__:raise RuntimeError('Assertions required')
        root=Path(folder);d=root/'offline'
        m=read(d/'export.json');choice=read(root/'general/choice.json')
        if not all(sha(d/k)==h for k,h in m['files'].items()):raise ValueError('base')
        weights=root/'general/adapter.safetensors';old=root/'adapter/typed.safetensors'
        for f,digest in [(weights,choice['weights']),(old,choice['source']['adapter']),
                         (d/'net.safetensors',choice['source']['base']),(d/'tokenizer.json',choice['source']['tokenizer'])]:
            if sha(f)!=digest:raise ValueError(f.name)
        super().__init__(restore(d,old,weights,device),d/'tokenizer.json',choice['threshold'])
        self.tools=read(d/'catalog.json') if custom is None else custom
