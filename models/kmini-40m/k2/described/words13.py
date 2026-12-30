"""Late interaction on reconstructed words. Input features have no domain vocabulary."""
from model13 import *
from functools import lru_cache
import zlib

@lru_cache(80000)
def ngrams(w):
    # Signed count sketch for character 2-, 3- and 4-grams.
    a=np.zeros(768,np.float32)
    w='^'+w+'$'
    for k in (2,3,4):
        for j in range(len(w)-k+1):
            z=zlib.crc32(w[j:j+k].encode())
            a[z%768]+=1 if z<2147483648 else -1
    return a/max(1,np.linalg.norm(a))

class WordBank:
    def __init__(self,tok,tools,device):
        self.vocab=tok.vocab
        self.dev=device
        body=[]
        for t in tools:
            text=(t.get('description','').strip() or t['name']).replace('_',' ').rstrip('.').split()
            body.append({w for w,_ in self.words(tok.val(' '.join(text[1:])))})
        self.lex=sorted(set.union(*body) or {''})
        self.tail=torch.tensor([[int(w in b) for w in self.lex] for b in body],device=device,dtype=torch.float32)
        self.idf=(torch.log((len(tools)+1)/(1+self.tail.sum(0)))/math.log(64)).clamp(0,1.3)
        self.ids=tt(np.stack([ngrams(w) for w in self.lex]),device)
        self.iv={w:j for j,w in enumerate(self.lex)}
        self.enc=self.index(self.lex,tok)
        self.tok=tok
    def index(self,terms,tok):
        parts=[tok.val(w)[:12] for w in terms]
        n=max(1,max(map(len,parts)))
        return torch.tensor([list(v)+[0]*(n-len(v)) for v in parts],device=self.dev,dtype=torch.long)
    def words(self,seq):
        out=[]
        for j,z in enumerate(seq):
            if z<16:continue
            w=self.vocab[z]
            if w.startswith('##') and out:out[-1]=(out[-1][0]+w[2:],out[-1][1])
            else:out.append((w.removeprefix('##'),j))
        return out
    def features(self,embed,ids,gate):
        tokens=[self.words(seq) for seq in ids.tolist()]
        uniq=sorted({w for row in tokens for w,j in row} or {''})
        ix={w:j for j,w in enumerate(uniq)}
        n=max(1,max(map(len,tokens)))
        a=np.zeros((len(tokens),n),np.int64);pos=np.zeros_like(a);mask=np.zeros(a.shape,np.float32)
        for i,row in enumerate(tokens):
            for j,(w,p) in enumerate(row):
                a[i,j]=ix[w];pos[i,j]=p;mask[i,j]=1
        g=(gate.sigmoid().gather(1,tt(pos,self.dev))*tt(mask,self.dev))[:,:,None]
        def pool(x):
            return F.normalize((embed(x).float()*x.ne(0).unsqueeze(-1)).sum(1),dim=-1)
        emb=pool(self.index(uniq,self.tok));table=pool(self.enc)
        semantic=(emb@table.T).clamp(0,1)
        gram=tt(np.stack([ngrams(w) for w in uniq]),self.dev)
        char=(gram@self.ids.T).clamp(0,1)
        idx=tt(a,self.dev)
        soft=(char[idx]*g).amax(1)
        related=(semantic[idx]*g).amax(1)
        lookup=torch.tensor([self.iv.get(w,-1) for w in uniq],device=self.dev)
        hit=(lookup[idx,None].eq(torch.arange(len(self.lex),device=self.dev))*g).amax(1)
        rare=self.idf.expand_as(soft)
        return torch.stack([hit,soft,related,rare,soft*rare,related*rare,hit*rare,soft*related],dim=-1)
class WholeWords(Descriptions):
    def __init__(self,path):
        super().__init__(path)
        self.vocab=[self.t.id_to_token(i) for i in range(self.t.get_vocab_size())]
    def names(self,tools,device):
        return super().names(tools,device)+(WordBank(self,tools,device),)

class NetworkWord(Network13):
    def __init__(self):
        super().__init__()
        self.word_score=nn.Sequential(nn.Linear(8,24),nn.SiLU(),nn.Linear(24,16),nn.SiLU(),nn.Linear(16,1))
        nn.init.zeros_(self.word_score[-1].weight);nn.init.zeros_(self.word_score[-1].bias)
    def route(self,ids,names):
        score,latent,gate,occur,verbs=super().route(ids,names[:-1])
        bank=names[-1]
        f=bank.features(self.enc.emb,ids,gate)
        match=f[:,:,1];rare=f[:,:,3]
        weight=(8+self.word_score(f).squeeze(-1))*rare.square()*match.square()
        return score+weight@bank.tail.T,latent,gate,occur,verbs
def loadword(path,device):
    m=NetworkWord();m.load_state_dict(load_file(str(path)));return m.eval().to(device)
def getmodel(path,device,method):
    return (loadword if method=='whole' else load13)(path,device)
def gettokens(path,method):
    return (WholeWords if method=='whole' else Descriptions)(path)
