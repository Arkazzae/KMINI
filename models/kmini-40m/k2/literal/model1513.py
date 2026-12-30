"""One encoding per field with visible competing literal values and sibling arguments."""
from options1513 import *
from model14 import Transfer
from schema14 import split_name
from hashlib import blake2b
WIDTH13=256
SIDE=12
def render(v):
    if v is None:return 'omitted'
    if isinstance(v,str):return v
    return as_json(v)
def build_input(codec,item,call):
    i,j,p,options=item;tool=p[7];path,ty,required,enum,desc=p[8][j]
    s=p[6]
    prefix=list(p[0][:p[2]+1]);assert prefix[-1]==3
    key=split_name(' '.join(path))
    target=[12 if required else 13,p[0][p[1][j]],*codec.ids(key)[:10]]
    field=len(prefix)+1
    other=[]
    for k,(pth,*_) in enumerate(p[8]):
        if k==j:continue
        v=value_at(call,pth)
        if v is None:continue
        other.extend([4,*codec.ids(split_name(' '.join(pth)))[:6],15,*codec.ids(render(v))[:10]])
    title=list(codec.brief(tool))
    values=[]
    for v,z,q,generated,prior in options:
        token=codec.ids(render(v))[:23] or (1,)
        values.append([15 if v is None else 14,*token])
    total=WIDTH13-len(prefix)-len(target)-1
    room=min(24,total//len(values))
    if room<3:return
    while sum(min(len(x),room+1) for x in values)<=total and room<24:room+=1
    left=total-sum(min(len(x),room) for x in values)
    explanation=([4]+list(codec.ids(desc)[:16])) if desc else []
    body=explanation[:left//3]
    left-=len(body)
    nt=min(len(title),max(left//2,left-len(other)));body+=title[:nt]
    body+=other[:left-nt]
    ids=prefix+target+body
    pos=[0]*MAX_OPTIONS
    # Position is decoupled from the previous ranking. Keep indices aligned with the actual candidates.
    order=sorted(range(len(values)),key=lambda k:blake2b((s+' '+key+' '+as_json(options[k][0])).encode(),digest_size=8).digest())
    attrs=np.zeros((MAX_OPTIONS,SIDE),np.float32)
    for k in order:
        pos[k]=len(ids);ids.extend(values[k][:room])
        v,z,q,generated,prior=options[k]
        chars=render(v);lower=chars.casefold();source=s.casefold()
        attrs[k]=[float(k==0),-min(1.,abs(z)/8.),math.exp(min(z,0.)),float(prior),float(generated),max(-1.,min(q/7.,1.)),
                  float(v is None),float(required),len(values[k])/24.,min(1.,len(chars)/54.),float(lower in source),float(chars in s)]
    ids.append(3);assert len(ids)<=WIDTH13
    return ids,field,pos,attrs
def tensors(inputs):
    n=(max(len(x[0]) for x in inputs)+15)//16*16
    ids=np.zeros((len(inputs),n),np.int32)
    for j,item in enumerate(inputs):ids[j,:len(item[0])]=item[0]
    return (ids,np.array([x[1] for x in inputs],np.int32),np.array([x[2] for x in inputs],np.int32),np.stack([x[3] for x in inputs]))
class Literal(nn.Module):
    hidden=Transfer.hidden
    def __init__(self,teacher):
        super().__init__()
        object.__setattr__(self,'base',teacher.base)
        self.path=teacher.path;self.special=nn.Parameter(teacher.special.detach().clone())
        self.deltas=copy.deepcopy(teacher.deltas).requires_grad_(True)
        def block(d):return nn.Sequential(nn.LayerNorm(d),nn.Linear(d,96),nn.SiLU())
        self.slot=block(384);self.value=block(384)
        self.lexical=nn.Sequential(nn.Linear(96*4+SIDE-6,112),nn.SiLU(),nn.Dropout(.10),nn.Linear(112,1))
        self.mix=nn.Sequential(nn.Linear(96*4+SIDE,96),nn.SiLU(),nn.Dropout(.12),nn.Linear(96,1))
    def forward(self,ids,field,pos,attrs):
        h=self.hidden(ids)
        q=self.slot(h[torch.arange(ids.size(0),device=ids.device),field])
        u=self.value(h.gather(1,pos[:,:,None].expand(-1,-1,384)))
        valid=pos.ne(0);count=valid.sum(1).clamp_min(1)
        avg=(u*valid[...,None]).sum(1)/count[:,None]
        q=q[:,None,:].expand_as(u)
        features=torch.cat([q,u,q*u,u-avg[:,None,:],attrs[:,:,6:]],-1)
        a=self.lexical(features)
        b=self.mix(torch.cat([features,attrs[:,:,:6]],-1))
        return torch.cat([a,a+b],-1).masked_fill(~valid[:,:,None],-1.e4)
def load1513(teacher,path,device):
    m=Literal(teacher);m.load_state_dict(load_file(str(path)))
    return m.to(device).eval()
