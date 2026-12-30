"""One source per field, in addition to the request. Preserve the v14 layout for the draft."""
from shape15 import *
def extend(c,p):
    ids=p[0][:p[2]+1];offsets=p[5];s,t,props=p[6:9]
    title=c.brief(t)
    items=[];need=1;details=[]
    for path,typ,req,en,desc in props:
        key=c.ids(split_name(' '.join(path)))[:12] or (1,)
        values=[c.ids(str(x))[:12] or (1,) for x in en]
        spec=t.get('parameters') or {}
        for k in path:spec=spec['properties'][k]
        if spec.get('default') is not None:desc=desc+' Default: '+str(spec['default'])
        tok=c.t.encode(desc,add_special_tokens=False)
        items.append((key,values,[v if v>=16 else 1 for v in tok.ids[:42]],desc,tok.offsets[:42]))
        need+=len(key)+2+sum(1+len(x) for x in values)
    space=MAX-len(ids)-need
    if space<2:raise Invalid('too long')
    take=min(space,len(title));ids.extend(title[:take]);space-=take
    pos=[];options=[];mask=[]
    for i,((path,typ,req,en,desc),(key,vals,extra,text,off)) in enumerate(zip(props,items)):
        ids.append(12 if req else 13);pos.append(len(ids));ids.append(5+KINDS.index(typ));ids.extend(key)
        n=min(space//(len(props)-i),len(extra)+1)
        # No text normalization when slicing values from original descriptions.
        count=max(0,n-1)
        details.append((len(ids)+1,(None,None,count+1,None,None,[(0,0)]+off[:count],text)))
        if n>1:ids.extend((15,*extra[:n-1]));space-=n
        slots=[]
        for v in vals:
            slots.append(len(ids));ids.append(14);ids.extend(v)
        options.append(slots);mask.append(KINDS.index(typ)+1)
    ids.append(3);assert len(ids)<=MAX
    return (ids,pos,len(offsets),mask,options,offsets,s,t,props,details)

def signal152(p,q,ptr):
    out=ptr.copy()
    for j,en in enumerate(p[4]):
        if en:
            for z in (0,1):
                if out[j,z]>0:out[j,z]+=q[4][j][0]-en[0]
    return out
def annotate(p,flags,owners,original=None):
    flags[:p[2]]=shape(p)
    for i,(l,q) in enumerate(p[9]):
        if q[2]<=1:continue
        if original:l+=p[1][i]-original[1][i]
        end=l+q[2]-1
        flags[l:end]=shape(q)[1:]
        owners[l:end]=i+1
