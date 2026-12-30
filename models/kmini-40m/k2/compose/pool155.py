"""Typed alternatives from the first and second read. No field-name or domain mappings."""
from read155 import *
import math,re
CAP=10
@__import__('functools').lru_cache(maxsize=256)
def triangle(n):
    return np.tril_indices(n,-1)
def spans(t,p,z,l,cache):
    # l is the index of the first token of this source in the serialized pack.
    n=p[2]-1
    if n<=0:return []
    a=z[0,l:l+n];b=z[1,l:l+n]
    if t=='string':
        v=a[:,None]+b[None,:]
        v[triangle(n)]=-np.inf
        idx=np.argpartition(-v.ravel(),min(n*n-1,CAP-1))[:CAP]
        idx=idx[np.argsort(-v.ravel()[idx],kind='stable')]
        pairs=[]
        for k in idx:
            i,j=divmod(int(k),n)
            if i>j:continue
            val=p[6][p[5][i+1][0]:p[5][j+1][1]]
            if val:pairs.append((float(v[i,j]),i+l,j+l,val))
        return pairs
    if t not in cache:cache[t]=legal(p,t)
    return sorted(((float(a[i-1]+b[j-1]),l+i-1,l+j-1,val) for j,vs in enumerate(cache[t]) for i,val in vs),reverse=True)[:CAP]
def field_options(p,j,z,c,m,draft,raw,final,doc,chars,cached):
    path,t,req,en,desc=p[8][j];current,gap,need=final[1:]
    table={}
    modes=m[j];a=z[j]
    def add(v,kind,left=0,right=0,log=0.,sa=0.,sb=0.):
        if v is not None and type(v)==float and not np.isfinite(v):return
        key=as_json(v)
        score=float(log)
        if key in table:
            old=table[key]
            if score>old[3]:old[:6]=[v,left,right,score,float(sa),float(sb)]
            old[6].add(kind)
        else:table[key]=[v,left,right,score,float(sa),float(sb),{kind}]
    add(None,0)
    if t=='boolean':
        for k in (1,2):add(k==2,6,log=c[j,k]-c[j,0])
    elif t.startswith('array:'):
        if current is not None:add(current,7,log=1.)
    else:
        delta=float(modes[1]-modes[0])
        if en:
            points=[]
            for l,v in zip(p[4][j],en):
                points.append((float(a[0,l]+a[1,l]),l,l,v,3))
        else:
            l,q=p[9][j]
            points=[(*row,1) for row in spans(t,p,a,1,cached)]
            if q[2]>1:points.extend((*row,2) for row in spans(t,q,a,l,{}))
        for log,i,k,v,source in points:
            e=float(a[0,i]-a[0,0]);f=float(a[1,k]-a[1,0])
            add(v,source,i,k,.5*(e+f+delta),e,f)
        if not en and t in ('integer','number'):
            for k in (-modes[2:23]).argsort()[:3]:add(int(k),4,log=modes[2+k]-modes[0])
        if chars is not None:add(chars,5,log=modes[23]-modes[0])
    # Include the draft only when its typed field was individually valid.
    v=draft
    if v is not None and not t.startswith('array:') and valid(v,t) and (not en or v in en):
        if as_json(v) not in table:add(v,8,log=-40.)
        else:table[as_json(v)][6].add(8)
    if current is not None and as_json(current) not in table:add(current,9,log=gap)
    selected=current if current is not None and gap>=2. else None
    key=as_json(selected)
    assert key in table
    keep={key,'null'}
    if chars is not None:keep.add(as_json(chars))
    if current is not None:keep.add(as_json(current))
    for k,item in table.items():
        if 8 in item[6]:keep.add(k)
    ranking=sorted(table,key=lambda k:(k not in keep,-table[k][3]))
    order=sorted(ranking[:CAP],key=lambda k:(-table[k][3],k))
    return order.index(key),[table[k] for k in order]
def value_at(g,path):
    u=g['arguments'] if g is not None else None
    for k in path:u=u.get(k) if isinstance(u,dict) else None
    return u
def vectorize(row,item,observe=True):
    p,z,c,m,h,score,ch=item
    opt=choose152(score,0.)[2];n=len(opt);cache={}
    gen={v[0]:v[1] for v in score[3]}
    if not n:return None
    # Raw per-field boundaries are available even if the earlier full call abstained.
    ptr=signal152(row['_p'],p,row['_sig']) if observe else np.zeros((n,7),dtype=np.float32)
    raw=row['call'] if observe else None
    data=[field_options(p,j,z,c,m,value_at(raw,path),score[4][j],opt[j],score[2][j],gen.get(j),cache)
          for j,(path,t,*_) in enumerate(p[8])]
    vals=[[v[0] for v in vs] for k,vs in data]
    mpos=np.array([k for k,vs in data],np.int64)
    freq=Counter(as_json(vs[k][0]) for k,vs in data if vs[k][0] is not None)
    topmass=Counter((int(lo),int(hi)) for k,vs in data for v,lo,hi,*other in [vs[k]] if lo>0)
    fields=h[p[1]].astype(np.float16)
    reps=np.zeros((n,CAP,384),np.float16)
    mask=np.zeros((n,CAP),bool);features=np.zeros((n,CAP,64),np.float16)
    maxes=ch.max(-1);gx=ch.argmax(-1)
    conf=-np.log(np.exp(ch-maxes[:,:,None]).sum(-1))
    conf=np.where(np.cumsum(gx==0,axis=1)==0,conf,0.)
    # Gap and confidence statistics are learned features. No semantic lookup.
    for j,(old,vs) in enumerate(data):
        path,t,req,en,desc=p[8][j]
        draft=ptr[j];plain=score[4][j][1];follow=score[2][j][1]
        l,r=draft[:2];freq_k=as_json(vs[old][0])
        center=vs[old][3]
        best,best2=vs[0][3],vs[1][3] if len(vs)>1 else vs[0][3]
        kinds=[int(t==v) for v in KINDS]
        d=m[j];bm=float(c[j,1:].max()-c[j,0])
        col=[*kinds,int(req),int(opt[j][3]),int(bool(en)),n/10.,len(en)/10.,
             float(row['score'])/10.,float(score[0])/10.,p[2]/60.,float(l>0),float(r>0),float(draft[2])/2.,
             float(draft[3])/10.,float(draft[4])/10.,float(d[1]-d[0])/10.,
             float(d[2:23].max()-d[0])/10.,float(d[23]-d[0])/10.,bm/10.,float(conf[j].sum())/10.,float(conf[j].min()),
             best/10.,(best-best2)/10.,center/10.,(freq_k=='null'),int(observe)]
        for k,(v,i,end,log,sa,sb,source) in enumerate(vs):
            mask[j,k]=1
            if i:
                reps[j,k]=(h[i].astype(np.float32)+h[end].astype(np.float32))*.5
            text=str(v) if v is not None else ''
            rawkey=as_json(v)
            f=col+[int(e in source) for e in range(10)]+[int(k==old),int(v is not None),int(plain==v),int(follow==v),
                   log/10.,(log-best)/10.,(log-center)/10.,sa/10.,sb/10.,abs(sa-sb)/10.,
                   float(l==i),float(r==end),float(i>0),i/max(p[2],1),(end-i)/12.,
                   freq[rawkey]-(k==old and v is not None),topmass[i,end]-(k==old and i>0),len(text)/40.,
                   bool(text and text in p[6]),bool(text and text in desc),bool(text and text.isdigit()),bool(text and text.isupper()),
                   bool(text and text[:1].isupper())]
            assert len(f)==64,len(f)
            features[j,k]=[min(6.,max(-6.,float(q))) for q in f]
    return features,fields,reps,mask,mpos,vals
