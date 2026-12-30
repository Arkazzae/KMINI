"""A residual update of the existing frozen character model. Shared character and decoder weights."""
import sys
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parent.parent/'draft171'))
from reader171 import *
from model158 import Reader,objective
from runtime158 import beam,extract,at_positions,likelihood
import codec158 as chars
from schema14 import valid
def existing(m):
    base=m.prior.prior.prior.prior.net
    assert isinstance(base,Reader)
    return base.eval().requires_grad_(False)
class Writer(nn.Module):
    def __init__(self):
        super().__init__()
        self.context=nn.Sequential(nn.LayerNorm(128),nn.Linear(128,96),nn.SiLU())
        self.mix=nn.Sequential(nn.Linear(224,128),nn.SiLU(),nn.Dropout(.10),nn.Linear(128,128))
        self.offset=nn.Linear(128,6)
        nn.init.zeros_(self.mix[-1].weight);nn.init.zeros_(self.mix[-1].bias)
        nn.init.zeros_(self.offset.weight);nn.init.zeros_(self.offset.bias)
    def forward(self,base,x):
        with torch.no_grad():h,mask,_,block=base.encode(x)[1]
        b,n,_=h.shape
        ctx=self.context(h[:,0:1]).expand(-1,n,-1)
        h=h+self.mix(torch.cat([h,ctx],-1))
        key=base.which(h).view(b,n*3,2,64)
        query=base.read(h[:,0]).view(b,1,2,64)
        scores=(key*query).sum(-1)/8.+(base.local(h)+self.offset(h)).view(b,n*3,2)
        q=(x==100).long().cumsum(1);d=(x==99).long().cumsum(1)
        allowed=((q==0)|(d>0))&(x>0)&((x<96)|(x==98))
        scores=scores.float().masked_fill(~allowed[:,:,None],-1.e4)
        return base.tag(h[:,0]).float(),scores.transpose(1,2),(h,mask,base.key(h).view(b,x.shape[1],64),block)
def encode_char(p,spec):
    return chars.field(p[6],spec,chars.raw_default(p[7]['parameters'],spec[0]))
def block_input(block,device):
    n=min(chars.WIDTH,24*((max(len(item[0]) for item in block)+23)//24))
    a=np.zeros((len(block),n),np.int64)
    for i,item in enumerate(block):a[i,:len(item[0])]=item[0]
    return torch.as_tensor(a,device=device)
def char_target(v):
    if v is None:return []
    seq=chars.chars(chars.printable(v))
    return seq+[chars.EOS] if seq and len(seq)<chars.LENGTH and chars.OTHER not in seq else []
def decode_char(base,writer,batch,device):
    x=block_input(batch,device)
    y,z,state=writer(base,x)
    y=y.log_softmax(-1)
    beams=beam(base,x,state,y,beams=4)
    ptr=z.log_softmax(-1).cpu().numpy();modes=y.cpu().numpy()
    result=[]
    for r,(_,src,typ,*_) in enumerate(batch):
        values=[]
        for seq in beams.get(r,[]):
            v=chars.decode(seq,typ)
            if v is not None:values.append((v,1))
        for mode,(a,t) in enumerate(src,2):
            v=extract(t,typ,ptr[r,:,a:a+len(t)])
            if v is not None:values.append((v,mode))
        result.append((values,src,modes[r],ptr[r]))
    return result,x,state
