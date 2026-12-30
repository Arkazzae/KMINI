"""Learn speech-act scores with the frozen shared transformer and small low-rank updates."""
from pathlib import Path
import copy,sys
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'sequence'))
from runtime1511 import *
from model14 import Transfer
from runtime14 import Engine
from schema14 import split_name
LABELS=('call','ask','none','cancel')
class Intent(nn.Module):
    hidden=Transfer.hidden
    def __init__(self,reader):
        super().__init__()
        object.__setattr__(self,'base',reader.base)
        self.path=reader.path
        self.special=nn.Parameter(reader.special.detach().clone())
        self.deltas=copy.deepcopy(reader.deltas).requires_grad_(True)
        self.pool=nn.Linear(384,2)
        self.out=nn.Sequential(nn.LayerNorm(1152),nn.Linear(1152,128),nn.SiLU(),nn.Dropout(.10),nn.Linear(128,4))
    def forward(self,ids,lengths):
        h=self.hidden(ids)
        keep=torch.arange(ids.size(1),device=ids.device)[None,:]<lengths[:,None]
        z=self.pool(h).masked_fill(~keep[:,:,None],-1.e5).softmax(1)
        return self.out(torch.cat([h[:,0],(z.transpose(1,2)@h).flatten(1)],-1))
def load1512(reader,path,device):
    m=Intent(reader);m.load_state_dict(load_file(str(path)))
    return m.to(device).eval()
def encode(codec,s,t):
    # The query and the winning schema are independent of gold argument values.
    q=codec.text(s)
    try:
        p=codec.pack(s,t,q)
        return p[0],p[2]
    except (ValueError,TypeError,AttributeError,OverflowError,KeyError):
        ids=list(q[0]);tail=list(codec.brief(t))
        for k in t['parameters'].get('properties',{}):
            tail.extend([4,*codec.ids(split_name(k))[:9]])
        return (ids+tail)[:255]+[3],len(ids)-1
def pack_choice(c,row,item):
    i=item['selected']
    if i is None or item['error'] not in ('','unsupported_input'):return None
    try:
        v=with_options(normalized(row['tools'][i]),row.get('menus'))
        return encode(c,row['text'],v)
    except (ValueError,TypeError,IndexError,AttributeError,KeyError,OverflowError):return None
def margins(z):
    p=z.float().log_softmax(-1)
    return torch.stack([p[:,i]-p[:,[j for j in range(4) if j!=i]].logsumexp(-1) for i in (0,3)]+[p.argmax(-1).float()],-1)
@torch.inference_mode()
def score_inputs(net,inputs):
    result=np.zeros((len(inputs),3),np.float32)
    result[:,1:]=-100.
    dev=next(net.parameters()).device
    ids=sorted((i for i,v in enumerate(inputs) if v is not None),key=lambda i:len(inputs[i][0]))
    for off in range(0,len(ids),160):
        ix=ids[off:off+160];n=(len(inputs[ix[-1]][0])+15)//16*16
        b=np.zeros((len(ix),n),np.int64);l=np.zeros(len(ix),np.int64)
        for j,i in enumerate(ix):
            v,l[j]=inputs[i];b[j,:len(v)]=v
        z=net(torch.from_numpy(b).to(dev),torch.from_numpy(l).to(dev))
        result[ix]=margins(z).cpu().numpy()
    assert np.isfinite(result).all()
    return result
