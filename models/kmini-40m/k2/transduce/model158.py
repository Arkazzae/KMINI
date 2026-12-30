"""One learned mode per field, character pointers and an autoregressive decoder."""
from codec158 import WIDTH,START
from model156 import Speller,Layer,H,torch,nn
import torch.nn.functional as fn
from safetensors.torch import load_file
class Reader(Speller):
    def __init__(self):
        super().__init__()
        w=torch.arange(WIDTH//3)[:,None]*(1000.**(-torch.arange(16)[None,:]/16.))
        self.cos=w.cos();self.sin=w.sin()
        self.tag=nn.Linear(H,4)
        self.local=nn.Sequential(nn.Linear(H,H),nn.SiLU(),nn.Linear(H,6))
        self.read=nn.Linear(H,128)
        self.which=nn.Linear(H,384)
    def readout(self,x):
        tags,state=self.encode(x)
        h=state[0];b,n,_=h.shape
        key=self.which(h).view(b,n*3,2,64)
        query=self.read(h[:,0]).view(b,1,2,64)
        scores=(key*query).sum(-1)/8.+self.local(h).view(b,n*3,2)
        q=(x==100).long().cumsum(1);d=(x==99).long().cumsum(1)
        allowed=((q==0)|(d>0))&(x>0)&((x<96)|(x==98))
        scores=scores.float().masked_fill(~allowed[:,:,None],-1.e4)
        return tags,scores.transpose(1,2),state
    def forward(self,x,y):
        tags,ptr,state=self.readout(x)
        prev=fn.pad(y[:,:-1],(1,0),value=START)
        return tags,ptr,self.decode(prev,state)
def init158(path):
    w=load_file(str(path));net=Reader()
    for k in ('tag.weight','tag.bias'):w[k]=w[k][[0,1,2,1]]
    missing,extra=net.load_state_dict(w,strict=False)
    assert not extra and len(missing)==8 and all(s.startswith(('local.','read.','which.')) for s in missing)
    return net
def load158(path,device):
    net=Reader();net.load_state_dict(load_file(str(path)))
    return net.to(device).eval()
def objective(x,y,mode,spans,out):
    tags,ptr,z=out
    category=fn.cross_entropy(tags,mode)
    # Marginalize duplicate occurrences as pairs. Start and end must share the same occurrence.
    mask=spans[:,:,0].gt(0);used=mask.any(-1)
    lp=ptr.log_softmax(2).gather(2,spans.transpose(1,2)).sum(1)
    where=-lp.masked_fill(~mask,-1.e4).logsumexp(1)
    pointing=(where*used).sum()/(2*used.sum().clamp_min(1))
    v=z[:,:,:97].gather(-1,y[:,:,None])
    vcopy=z[:,:,97:].masked_fill(x[:,None,:]!=y[:,:,None],-1.e4)
    nll=z.logsumexp(-1)-torch.cat([v,vcopy],-1).logsumexp(-1)
    seen=y.ne(0);weight=torch.where(mode==2,1.35,.72)
    per=(nll*seen).sum(-1)/seen.sum(-1).clamp_min(1)
    sequence=(per*weight).sum()/(seen.any(1)*weight).sum().clamp_min(1)
    return torch.stack([category,pointing,sequence])
