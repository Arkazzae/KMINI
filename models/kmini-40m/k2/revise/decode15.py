"""Maximum-score decoding with generic JSON type, ordering and non-overlap constraints."""
from shape15 import *
def legal(p,t):
    # All token-aligned JSON numeric literals in the input. No unit or value conversions.
    ends=[[] for _ in range(p[2])]
    for i,(l,r) in enumerate(p[5][1:],1):
        if p[6][l:l+1] not in '0123456789-':continue
        for j in range(i,p[2]):
            last=p[5][j][1]
            v=p[6][l:last]
            if any(w not in '-+.eE0123456789' for w in v):break
            try:x=parse_span(p,t,i,j)
            except (ValueError,TypeError,OverflowError):continue
            ends[j].append((i,x))
    return ends
def singles(p,t,z,options,cached):
    if options:
        l=options[int(np.argmax(z[0,options]+z[1,options]))]
        return z[0,l]+z[1,l],l,l
    if t=='string':
        # The strongest start at or before each end gives the global optimum.
        starts=z[0,1:p[2]];ends=z[1,1:p[2]]
        values=np.maximum.accumulate(starts)+ends
        j=int(np.argmax(values))
        return values[j],1+int(np.argmax(starts[:j+1])),1+j
    if t not in cached:cached[t]=legal(p,t)
    return max(((z[0,i]+z[1,j],i,j) for j,opts in enumerate(cached[t]) for i,_ in opts),default=(-1e6,0,0))
def repeat(p,t,a,cached):
    # Weighted interval scheduling for disjoint ordered list elements.
    if t!='string' and t not in cached:cached[t]=legal(p,t)
    n=p[2];val=[0.]*n;back=[None]*n
    best=(-math.inf,0)
    for j in range(1,n):
        val[j]=val[j-1]
        if t=='string':
            best=max(best,(val[j-1]+float(a[0,j]),j))
            score,i=best
        else:
            score,i=max(((val[i-1]+float(a[0,i]),i) for i,x in cached[t][j]),default=(-math.inf,0))
        v=score+float(a[1,j])
        if v>val[j]:val[j]=v;back[j]=i
    out=[];j=n-1
    while j>0:
        i=back[j]
        if i is None:j-=1
        else:out.append(parse_span(p,t,i,j));j=i-1
    return out[::-1]
def alternatives(p,z,cl,ar,mode):
    result=[];cached={}
    for j,(path,t,req,en,desc) in enumerate(p[8]):
        required=req and path[0] in p[7]['parameters'].get('required',[])
        if t=='boolean':
            c=cl[j];best=int(np.argmax(c[1:]))+1
            v=best==2;gap=float(c[best]-c[0])
        elif t.startswith('array:'):
            v=repeat(p,t[6:],ar[j],cached) or None;gap=-1e6 if v is None else 1e6
        else:
            s,i,k=singles(p,t,z[j],p[4][j],cached)
            m=mode[j]
            word=(t=='number' or t=='integer') and not en and int(np.argmax(m[1:]))>0
            if word:
                v=int(np.argmax(m[2:]));gap=float(m[v+2]-m[0])
            elif i==0:
                v=None;gap=-1e6
            else:
                v=en[p[4][j].index(i)] if en else parse_span(p,t,i,k)
                gap=float(.5*(s-z[j,0,0]-z[j,1,0])+.5*(m[1]-m[0]))
        result.append((path,v,gap,required))
    return result
def assemble(tool,options,bias,force):
    args={}
    for path,v,gap,req in options:
        if v is None or gap<bias and not (force and req):continue
        dest=args
        for name in path[:-1]:dest=dest.setdefault(name,{})
        dest[path[-1]]=v
    schema=tool['parameters']
    if not set(schema.get('required') or [])<=args.keys():return None
    for k,obj in args.items():
        if isinstance(obj,dict) and not set(schema['properties'][k].get('required') or [])<=obj.keys():return None
    return dict(name=tool['name'],arguments=args)
