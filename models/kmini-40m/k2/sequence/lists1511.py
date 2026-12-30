"""Domain-independent projection and exact non-overlapping sequence decoder."""
from schema14 import flatten,clean_type,parse_span,valid,Invalid
from decode15 import legal
import numpy as np
import math
LISTS=('array','tuple','list')
DTYPES=('string','integer','number')
def project(card):
    """Preserve path, type and original constraints for reconstruction."""
    specs={}
    def one(spec,path):
        kind=clean_type(spec.get('type',''))
        if kind=='object':
            props=spec.get('properties')
            if not isinstance(props,dict):raise Invalid('object without properties')
            return dict(spec,type='object',properties={k:one(v,(*path,k)) for k,v in props.items()})
        if kind not in LISTS:return spec
        cur=spec;depth=0
        while clean_type(cur.get('type','')) in LISTS:
            if depth>=2 or cur.get('enum') or cur.get('prefixItems'):raise Invalid('unsupported list')
            cur=cur.get('items');depth+=1
            if not isinstance(cur,dict):raise Invalid('type expected')
        ty=clean_type(cur.get('type',''))
        if ty not in DTYPES:raise Invalid('item type')
        enum=cur.get('enum') or []
        if not isinstance(enum,list) or any(not valid(v,ty) for v in enum):raise Invalid('enum')
        specs[path]=(ty,depth,enum,spec)
        return dict(spec,type='array',items=dict(type=ty))
    result=dict(card,parameters=one(card['parameters'],()))
    if not specs:raise Invalid('no arrays')
    flatten(result)
    return result,specs
def constraints(value,spec):
    if not isinstance(value,list):return False
    if len(value)<spec.get('minItems',0) or len(value)>spec.get('maxItems',math.inf):return False
    if spec.get('uniqueItems') and any(v in value[:j] for j,v in enumerate(value)):return False
    it=spec['items']
    if clean_type(it.get('type')) in LISTS:return all(constraints(v,it) for v in value)
    ty=clean_type(it['type'])
    return all(valid(v,ty) and (not it.get('enum') or v in it['enum']) for v in value)
def position_labels(p,meta,value):
    """Literal mentions in source order. No guessed alignment for implicit annotations."""
    typ,depth,enum,spec=meta
    if value is None:return 0,[]
    if not constraints(value,spec):raise Invalid('constraints')
    if not value:return 1,[]
    groups=[value] if depth==1 else value
    cells=[];end=0
    off=p[5];s=p[6]
    for group in groups:
        if not group:raise Invalid('empty row')
        for idx,v in enumerate(group):
            text=str(v)
            while True:
                k=s.find(text,end)
                if k<0 or not text:raise Invalid('not literal')
                a=k+len(text);end=k+1
                if k>0 and s[k-1].isalnum() and text[0].isalnum():continue
                if a<len(s) and s[a].isalnum() and text[-1].isalnum():continue
                if typ!='string' and (s[k-1:k]=='-' or k>1 and s[k-1]=='.' and s[k-2].isdigit() or s[a:a+1]=='.' and s[a+1:a+2].isdigit()):continue
                i=next((x for x in range(1,len(off)) if off[x][0]==k),0)
                j=next((x for x in range(i,len(off)) if off[x][1]==a),0)
                if not i or not j:continue
                if parse_span(p,typ,i,j)!=v:continue
                cells.append((i,j,int(idx==0)))
                end=a;break
    return 2,cells
def decode_list(p,meta,z,classes,margin,present_bias,cache):
    ty,depth,enum,spec=meta
    if classes[2]+present_bias<max(classes[0],classes[1]):return [] if classes[1]>classes[0] and constraints([],spec) else None
    n=p[2]
    if ty!='string' and ty not in cache:cache[ty]=legal(p,ty)
    if ty=='string' and enum and id(enum) not in cache:
        starts={a:i for i,(a,b) in enumerate(p[5]) if i}
        ends={b:i for i,(a,b) in enumerate(p[5]) if i}
        matches=[[] for _ in range(n)]
        for q in enum:
            if not q:continue
            k=p[6].find(q)
            while k>=0:
                if k in starts and k+len(q) in ends:matches[ends[k+len(q)]].append((starts[k],q))
                k=p[6].find(q,k+1)
        cache[id(enum)]=matches
    val=[0.]*n;back=[None]*n;best=(-math.inf,0)
    a,b=z[0],z[1]
    for j in range(1,n):
        val[j]=val[j-1]
        if ty=='string' and not enum:
            best=max(best,(val[j-1]+float(a[j]),j))
            score,i=best
        else:
            legal_at=cache[id(enum) if ty=='string' else ty][j]
            score,i=max(((val[left-1]+float(a[left]),left) for left,v in legal_at if not enum or v in enum),default=(-math.inf,0))
        v=score+float(b[j])-margin
        if v>val[j]:val[j]=v;back[j]=i
    cells=[];j=n-1
    while j:
        i=back[j]
        if i is None:j-=1;continue
        cells.append((i,parse_span(p,ty,i,j)));j=i-1
    if not cells:return None
    out=[]
    for i,x in reversed(cells):
        if depth==2:
            if not out or z[2,i]>0:out.append([])
            out[-1].append(x)
        else:out.append(x)
    return out if constraints(out,spec) else None
