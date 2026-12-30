"""Shared, frozen intent representation. Weights learned from the training split only."""
import sys
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'choice164'))
from policy164 import Router,reroute,load_policy,scores,pack_choice,suppress,torch,np,nn
class Consent(nn.Module):
    def __init__(self):
        super().__init__()
        self.net=nn.Sequential(nn.Linear(136,24),nn.SiLU(),nn.Dropout(.10),nn.Linear(24,1))
    def forward(self,x):return self.net(x).squeeze(-1)
@torch.inference_mode()
def representation(net,requests,raw):
    packs=[pack_choice(net[0],x,p) if p['branch']=='general' and not p['error'] else None for x,p in zip(requests,raw,strict=True)]
    intent=net[1];dev=next(intent.parameters()).device
    ix=sorted((i for i,p in enumerate(packs) if p is not None),key=lambda i:len(packs[i][0]))
    features=np.zeros((len(raw),136),np.float32)
    for start in range(0,len(ix),160):
        ind=ix[start:start+160];n=(len(packs[ind[-1]][0])+15)//16*16
        b=np.zeros((len(ind),n),np.int64);l=np.zeros(len(ind),np.int64)
        for j,i in enumerate(ind):
            ids,l[j]=packs[i];b[j,:len(ids)]=ids
        ids=torch.as_tensor(b,device=dev);lens=torch.as_tensor(l,device=dev)
        h=intent.hidden(ids)
        keep=torch.arange(n,device=dev)[None,:]<lens[:,None]
        z=intent.pool(h).masked_fill(~keep[:,:,None],-1.e5).softmax(1)
        inp=torch.cat([h[:,0],(z.transpose(1,2)@h).flatten(1)],-1)
        mid=intent.out[:-1](inp)
        logits=intent.out[-1](mid).float()
        rel=logits.log_softmax(-1)
        features[ind]=torch.cat([rel.exp(),rel.clamp(-30,0)/10.,torch.tanh(mid.float()/3.)],-1).cpu().numpy()
    assert np.isfinite(features).all()
    return features,np.array([p is not None for p in packs],bool)
def rep(parent,req,out):return representation((parent.reader.codec,parent.prior.net),req,out)
def gate(parent,req,out,net):
    x,live=rep(parent,req,out)
    return np.where(live,scores(net,x),np.inf)
