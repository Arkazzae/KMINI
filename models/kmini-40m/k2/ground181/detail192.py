"""Second view of one already packed tool. All previously visible tokens keep their order and value."""
from schema14 import MAX,split_name
def layout192(codec,p):
    ids=p[0];info=[]
    for j,(path,t,req,en,desc) in enumerate(p[8]):
        start=p[1][j]+1+max(1,min(12,len(codec.ids(split_name(' '.join(path))))))
        end=p[1][j+1]-1 if j+1<len(p[1]) else len(ids)-1
        if p[4][j]:end=p[4][j][0]
        assert start<=end
        extra=tuple(codec.ids(desc))
        old=max(0,end-start-1)
        assert old<=9 and list(ids[start:end])==([15,*extra[:old]] if old else [])
        info.append((end,extra,old))
    return info
def expand192(codec,p,mask=False):
    """Allocate spare tokens to the shortest incomplete prefixes. In the control, hide the added words."""
    info=layout192(codec,p)
    lengths=[k for end,s,k in info]
    left=MAX-len(p[0]);assert left>=0
    while left:
        eligible=[i for i,(end,s,k) in enumerate(info) if lengths[i]<len(s) and left>=1+int(lengths[i]==0)]
        if not eligible:break
        j=min(eligible,key=lambda j:lengths[j])
        left-=1+int(lengths[j]==0)
        lengths[j]+=1
    additions={}
    for new,(end,s,k) in zip(lengths,info,strict=True):
        if new==k:continue
        additions[end]=(([15] if k==0 else [])+([1]*(new-k) if mask else list(s[k:new])))
    if not additions:return p,lengths
    new=[];mapping=[]
    for i,token in enumerate(p[0]):
        if i in additions:new.extend(additions[i])
        mapping.append(len(new));new.append(token)
    assert len(new)==MAX-left and len(new)<=MAX and new[:p[2]+1]==p[0][:p[2]+1]
    result=(new,[mapping[i] for i in p[1]],p[2],p[3],[[mapping[i] for i in en] for en in p[4]],*p[5:])
    return result,lengths
