"""Factor the action and object of a function using only learned representations and the current names."""
from base11 import *
from model10 import Tokenize, Network, label,decode,queries,arrays,tt,predict,torch,nn,F,load_file,save_file
import copy
class Pieces(Tokenize):
    def names(self,tools,device):
        assert 1<=len(tools)<=512 and len({t['name'] for t in tools})==len(tools)
        labels=[t['name'].replace('_',' ').split() for t in tools]
        assert all(labels)
        action=[tuple(self.val(w[0])) for w in labels]
        heads=sorted(set(action))
        assert all(heads)
        first=torch.tensor([heads.index(a) for a in action],dtype=torch.long,device=device)
        body=[set(self.val(' '.join(w[1:]))) for w in labels]
        vocab=sorted(set.union(*body)|set().union(*heads))
        tail=torch.tensor([[int(i in item) for i in vocab] for item in body],device=device,dtype=torch.float32)
        pool=torch.tensor([[int(i in h) for i in vocab] for h in heads],device=device,dtype=torch.float32)
        return torch.tensor(vocab,device=device),tail,first,F.normalize(pool,dim=-1)
class Network11(Network):
    def __init__(self):
        super().__init__()
        self.intent=copy.deepcopy(self.semantic)
    def route(self,ids,names):
        vocab,tail,first,pool=names
        h=self.hidden(ids)
        table=F.normalize(self.enc.emb(vocab).float().detach(),dim=-1)
        # Match the action against the actual prefixes of the supplied catalog. No fixed ID-to-action map.
        prototypes=F.normalize(pool@table,dim=-1)
        verbs=self.intent(h[:,0])@prototypes.T
        occur=ids.unsqueeze(2).eq(vocab[None,None,:])
        gate=self.gate(h)
        copy=(occur*gate.sigmoid()).amax(1)
        latent=self.semantic(h[:,0])@table.T
        coverage=copy+(1-copy)*latent.sigmoid()
        content=12*((coverage*2-1)@tail.T)/tail.sum(-1).clamp_min(1).sqrt()
        score=content+verbs[:,first]
        return score,latent,gate.squeeze(-1),occur,verbs
def init11(s):
    source(s)
    torch.manual_seed(11000+s)
    net=Network11()
    missing,extra=net.load_state_dict(load_file(str(parent(s))),strict=False)
    assert not extra and all(k.startswith('intent.') for k in missing)
    net.intent.load_state_dict(net.semantic.state_dict())
    return net.cuda()
def load11(p,device):
    m=Network11();m.load_state_dict(load_file(str(p)));return m.eval().to(device)
