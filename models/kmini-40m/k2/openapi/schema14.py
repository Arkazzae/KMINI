"""Portable schema codec. No example, domain, name or alias lookup."""
import re,math,json
from functools import lru_cache
import numpy as np
from tokenizers import Tokenizer
MAX=256
FIELDS=20
KINDS=['string','integer','number','boolean','array:string','array:integer','array:number']
def split_name(s):
    return re.sub(r'([a-z0-9])([A-Z])',r'\1 \2',s).replace('_',' ').replace('.',' ').replace('-',' ')
def clean_type(s):return {'float':'number','dict':'object','tuple':'array'}.get(str(s).lower(),str(s).lower())
def as_json(v):return json.dumps(v,ensure_ascii=False,allow_nan=False,sort_keys=True,separators=(',',':'))
class Invalid(ValueError):pass

def flatten(tool):
    out=[]
    def visit(p,path):
        props=p.get('properties') or {};req=p.get('required') or []
        if not isinstance(props,dict) or not set(req)<=props.keys():raise Invalid('schema')
        for k,v in props.items():
            t=clean_type(v.get('type'))
            if t=='object' and not path and v.get('properties'):
                visit(v,(k,));continue
            if t=='array':
                it=v.get('items') or {}
                if not isinstance(it,dict) or it.get('enum'):raise Invalid('array item')
                t+=':'+clean_type(it.get('type'))
            if t not in KINDS:raise Invalid('type')
            opt=v.get('enum') or []
            if opt and (t not in ('string','integer','number') or not isinstance(opt,list) or len(opt)>16):raise Invalid('enum')
            if any(not valid(x,t) for x in opt):raise Invalid('enum value')
            out.append((path+(k,),t,k in req,opt,v.get('description') or ''))
    visit(tool.get('parameters') or {},())
    if len(out)>FIELDS:raise Invalid('fields')
    return out
def valid(x,t):
    if t=='number':return type(x) in (float,int) and math.isfinite(x)
    return type(x)=={'string':str,'integer':int,'boolean':bool}.get(t)

class Codec:
    def __init__(self,path):
        self.t=Tokenizer.from_file(str(path));self.t.no_truncation();self.t.no_padding()
    @lru_cache(120000)
    def ids(self,s):
        return tuple(v if v>=16 else 1 for v in self.t.encode(str(s),add_special_tokens=False).ids)
    def text(self,s):
        q=self.t.encode(s,add_special_tokens=False)
        if not 1<=len(q.ids)<=180:raise Invalid('length')
        return [2]+[v if v>=16 else 1 for v in q.ids]+[3],[(0,0)]+q.offsets
    def brief(self,t):
        return self.ids(split_name(t['name']))[:16]+(4,)+self.ids(t.get('description') or '')[:34]
    def pack(self,s,t,q=None):
        ids,offsets=q if q is not None else self.text(s)
        ids=list(ids);props=flatten(t)
        title=self.brief(t)
        items=[];need=1
        for path,typ,req,en,desc in props:
            key=self.ids(split_name(' '.join(path)))[:12] or (1,)
            values=[self.ids(str(x))[:12] or (1,) for x in en]
            items.append((key,values,self.ids(desc)[:9]))
            need+=len(key)+2+sum(1+len(x) for x in values)
        space=MAX-len(ids)-need
        if space<2:raise Invalid('too long')
        take=min(space,len(title));ids.extend(title[:take]);space-=take
        pos=[];options=[];mask=[]
        for i,((path,typ,req,en,desc),(key,vals,extra)) in enumerate(zip(props,items)):
            ids.append(12 if req else 13);pos.append(len(ids));ids.append(5+KINDS.index(typ));ids.extend(key)
            n=min(space//(len(props)-i),len(extra)+1)
            if n>1:ids.extend((15,*extra[:n-1]));space-=n
            slots=[]
            for v in vals:
                slots.append(len(ids));ids.append(14);ids.extend(v)
            options.append(slots);mask.append(KINDS.index(typ)+1)
        ids.append(3);assert len(ids)<=MAX
        return (ids,pos,len(offsets),mask,options,offsets,s,t,props)
def inputs(packs):
    b=len(packs);n=(max(len(p[0]) for p in packs)+15)//16*16
    f=max(1,max(len(p[1]) for p in packs))
    ids=np.zeros((b,n),np.int64);pos=np.zeros((b,f),np.int64)
    lens=np.zeros(b,np.int64);tags=np.zeros_like(pos)
    en=np.zeros((b,f,16),np.int64)
    for i,p in enumerate(packs):
        ids[i,:len(p[0])]=p[0];pos[i,:len(p[1])]=p[1];lens[i]=p[2];tags[i,:len(p[3])]=p[3]
        for j,s in enumerate(p[4]):en[i,j,:len(s)]=s
    return (ids,pos,lens,tags,en)
def parse_span(p,t,i,j):
    off=p[5]
    if not 0<i<=j<len(off):raise Invalid('span')
    v=p[6][off[i][0]:off[j][1]]
    if t in ('number','integer'):
        v=json.loads(v)
        if not valid(v,t):raise Invalid('number')
    if v=='':raise Invalid('empty')
    return v
def decode14(p,span,cls,active):
    # active holds positive boundary logits for repeated values, in request order.
    tool=p[7];args={}
    try:
        for j,(path,typ,req,enum,_) in enumerate(p[8]):
            left,right=span[j]
            if typ=='boolean':
                if cls[j]==0:continue
                v=bool(cls[j]==2)
            elif typ.startswith('array:'):
                a,b=[np.flatnonzero(x[1:p[2]])+1 for x in active[j]]
                if not len(a) and not len(b):continue
                if len(a)!=len(b) or any(t>s for t,s in zip(a,b)):return None
                if any(t>=s for t,s in zip(b,a[1:])):return None
                v=[parse_span(p,typ[6:],l,r) for l,r in zip(a,b)]
            elif left==right==0:continue
            elif enum:
                if left not in p[4][j]:return None
                v=enum[p[4][j].index(left)]
            else:v=parse_span(p,typ,left,right)
            dest=args
            for key in path[:-1]:dest=dest.setdefault(key,{})
            dest[path[-1]]=v
        prm=tool.get('parameters') or {}
        if not set(prm.get('required') or [])<=args.keys():return None
        for k,v in args.items():
            if isinstance(v,dict) and not set(prm['properties'][k].get('required') or [])<=v.keys():return None
        return dict(name=tool['name'],arguments=args)
    except (ValueError,TypeError,IndexError,OverflowError):return None
