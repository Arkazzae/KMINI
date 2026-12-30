"""Runtime for v13. No generator, tool ids, phrase lists or domain-specific dispatch."""
from model11 import *
from base13 import *

class Descriptions(Pieces):
    def names(self,tools,device):
        # The public protocol is an imperative followed by an English description.
        # With a description present the output identifier is never tokenized.
        assert 1<=len(tools)<=512 and len({t['name'] for t in tools})==len(tools)
        labels=[(t.get('description','').strip() or t['name']).replace('_',' ').rstrip('.').split() for t in tools]
        assert all(labels)
        action=[tuple(self.val(w[0])) for w in labels]
        heads=sorted(set(action));assert all(heads)
        first=torch.tensor([heads.index(a) for a in action],dtype=torch.long,device=device)
        body=[set(self.val(' '.join(w[1:]))) for w in labels]
        vocab=sorted(set.union(*body)|set().union(*heads))
        tail=torch.tensor([[int(i in item) for i in vocab] for item in body],device=device,dtype=torch.float32)
        pool=torch.tensor([[int(i in h) for i in vocab] for h in heads],device=device,dtype=torch.float32)
        # A document is one function. Stats depend on the catalog, never the requests.
        df=tail.sum(0)
        idf=torch.log((len(body)+1)/(df+1))/math.log(64)
        return torch.tensor(vocab,device=device),tail,first,F.normalize(pool,dim=-1),idf,df/len(body)

class Network13(Network11):
    def __init__(self):
        super().__init__()
        self.align=nn.Sequential(nn.Linear(8,32),nn.SiLU(),nn.Linear(32,16),nn.SiLU(),nn.Linear(16,1))
        nn.init.zeros_(self.align[-1].weight);nn.init.zeros_(self.align[-1].bias)
    def route(self,ids,names):
        vocab,tail,first,pool,idf,freq=names
        h=self.hidden(ids)
        table=F.normalize(self.enc.emb(vocab).float().detach(),dim=-1)
        prototypes=F.normalize(pool@table,dim=-1)
        verbs=self.intent(h[:,0])@prototypes.T
        occur=ids.unsqueeze(2).eq(vocab[None,None,:])
        gate=self.gate(h)
        attention=gate.sigmoid()
        match=(occur*attention).amax(1)
        latent=self.semantic(h[:,0])@table.T
        # Max similarity and copy probability both depend on learned token salience.
        vec=F.normalize(self.enc.emb(ids).detach().float(),dim=-1)
        sim=((vec@table.T)*attention).amax(1)
        prob=latent.sigmoid()
        rare=idf.expand_as(match)
        features=torch.stack((match,sim,prob,rare,freq.expand_as(match),rare*match,rare*sim,rare*prob),dim=-1)
        residual=self.align(features).squeeze(-1)
        lexical=11*match*rare
        semantic=6*(1-rare).clamp_min(0).square()*(2*prob-1)
        content=(lexical+semantic+residual)@tail.T
        return content+verbs[:,first],latent,gate.squeeze(-1),occur,verbs
def init13(s):
    torch.manual_seed(13000+s)
    m=Network13()
    miss,extra=m.load_state_dict(load_file(str(parent(s))),strict=False)
    assert not extra and miss and all(k.startswith('align.') for k in miss)
    return m.cuda()
def load13(p,device):
    m=Network13();m.load_state_dict(load_file(str(p)));return m.eval().to(device)
