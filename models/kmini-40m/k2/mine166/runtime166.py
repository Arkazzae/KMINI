"""One encoder. Full v16.5 value bank and two learned logits on frozen features."""
from pathlib import Path
import sys
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'value165'))
from runtime165 import Pool,Ranking,Student165,Consent,rep,scores,torch,np,load165,Router,reroute,load_policy,Board161,as_json
from torch import nn
class Split(nn.Module):
    def __init__(self):
        super().__init__()
        self.net=nn.Sequential(nn.Linear(136,23),nn.SiLU(),nn.Dropout(.10),nn.Linear(23,2))
    def forward(self,x):return self.net(x)
def logits(emb,net):
    x,live=emb
    z=scores(net,x).reshape(len(x),-1)
    assert np.isfinite(z).all()
    return np.where(live[:,None],z,np.inf)
def apply_gate(out,g,cut):
    assert g.shape==(len(out),len(cut))
    blocked=(g<np.asarray(cut)[None,:]).any(axis=1)
    return [dict(o,call=None,revision='withhold166') if o['call'] and b else o for b,o in zip(blocked,out,strict=True)]
def decide(parent,req,out,net,cut):
    return apply_gate(out,logits(rep(parent,req,out),net),cut)
class Student166(Student165):
    def compare(self,requests):
        rank=self.rank(requests)
        edit=rank.predict(self.config)
        return rank.board.base,decide(self.prior,requests,edit,self.permission,self.config['gate_cut'])
