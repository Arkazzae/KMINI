"""v13.1. The frozen v13 routes as before. The adapter only reads new scalar types."""
from pathlib import Path
import sys
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'described'))
from words13 import *
from model10 import decode as legacy_decode
import argparse

class TypedTokens(WholeWords):
    def pack(self,text,query,card,menus=None,fields=None):
        p=card['parameters'];props=p['properties']
        num={'number','float'};special=num|{'boolean'}
        adapted={}
        for k,o in props.items():
            t=o['type']
            if t in special:
                if 'enum' in o or (menus or {}).get(k):raise ValueError('enum for new type')
                adapted[k]=dict(type='integer' if t in num else 'string')
            else:adapted[k]=o
        pack=list(super().pack(text,query,dict(card,parameters=dict(p,properties=adapted)),menus,fields))
        pack[6]=card
        for pos,k in zip(pack[1],pack[3]):
            t=props[k]['type']
            if t in special:pack[0][pos]=13 if t=='boolean' else 14
        return tuple(pack)

def decode_typed(p,span,cls):
    ids,pos,off,keys,choices,enc,card,text=p
    typed={};saved=[];props=card['parameters']['properties']
    for k,item,c in zip(keys,span,cls):
        typ=props[k]['type']
        if typ not in ('boolean','number','float'):saved.append(item);continue
        saved.append([0,0]);i,j=item
        if typ=='boolean':
            if c==0:continue
            if c not in (1,2):return None
            value=c==2
        else:
            if i==j==0:continue
            if not (0<i<=j<len(off)):return None
            try:
                value=json.loads(text[off[i][0]:off[j][1]])
                if type(value) not in (int,float) or not math.isfinite(value):return None
            except (ValueError,OverflowError):return None
        typed[k]=value
    base=list(p);base[6]=dict(card,parameters=dict(card['parameters'],required=[]))
    out=legacy_decode(base,saved,cls)
    if out is None:return None
    out['arguments'].update(typed)
    return out if set(card['parameters'].get('required',[]))<=set(out['arguments']) else None

class ScalarHead(nn.Module):
    def __init__(self):
        super().__init__()
        self.h=nn.Sequential(nn.LayerNorm(384),nn.Linear(384,192))
        self.w=nn.Sequential(nn.LayerNorm(384),nn.Linear(384,192))
        self.f=nn.Embedding(3,192)
        self.mix=nn.ModuleList(nn.TransformerEncoderLayer(192,4,448,dropout=0.,activation='gelu',batch_first=True,norm_first=True) for _ in range(2))
        self.norm=nn.LayerNorm(192)
        self.key=nn.Linear(192,192);self.slot=nn.Linear(192,192)
        self.b=nn.Sequential(nn.Linear(384,96),nn.SiLU(),nn.Linear(96,3))
    def forward(self,h,words,ids,pos,lens):
        t=ids.eq(13).long()+ids.eq(14).long()*2
        x=self.h(h)+self.w(words)+self.f(t)
        for layer in self.mix:x=layer(x,src_key_padding_mask=ids.eq(0))
        x=self.norm(x)
        batch,n=ids.shape
        y=x.gather(1,pos[:,:,None].expand(-1,-1,192))
        u=self.slot(y).view(batch,-1,2,96).transpose(1,2)
        v=self.key(x).view(batch,n,2,96).permute(0,2,3,1)
        z=(u@v).transpose(1,2)/math.sqrt(96)
        z=z.masked_fill(torch.arange(n,device=z.device)[None,None,None,:]>=lens[:,None,None,None],-1.e5)
        pooled=z[:,:,0].softmax(-1)@x
        return z,self.b(torch.cat([y,pooled],-1))

class TypedNet(NetworkWord):
    def __init__(self):
        super().__init__()
        self.scalar=ScalarHead()
    def typed_read(self,ids,pos,lens):
        with torch.no_grad():
            h=self.hidden(ids);words=self.enc.emb(ids).detach().float()
        return self.scalar(h,words,ids,pos,lens)
    def read(self,ids,pos,lens,options):
        ptr,op=super().read(ids,pos,lens,options)
        tag=ids.gather(1,pos)
        if not (tag>=13).logical_and(tag<=14).any():return ptr,op
        z,b=self.typed_read(ids,pos,lens)
        ptr=torch.where((tag==14)[:,:,None,None],z,ptr)
        op=torch.where((tag==13)[:,:,None],F.pad(b,(0,op.shape[-1]-3),value=-1e5),op)
        return ptr,op

def combine(base,head,dev):
    net=TypedNet()
    missing,extra=net.load_state_dict(load_file(str(base)),strict=False)
    assert not extra and missing and all(k.startswith('scalar.') for k in missing)
    if head is not None:net.scalar.load_state_dict(load_file(str(head)))
    net.requires_grad_(False)
    return net.to(dev).eval()

@torch.inference_mode()
def propose(net,tok,tools,texts,menus=None,forced=None,bs=96):
    dev=next(net.parameters()).device
    net.eval()
    names=tok.names(tools,dev);result=[]
    for start in range(0,len(texts),bs):
        t=texts[start:start+bs]
        q=[tok.query(text) for text in t]
        rank=net.route(queries(q,dev),names)[0].topk(min(len(tools),16),dim=1).indices.tolist()
        ids=[r[0] if forced is None else forced[start+i] for i,r in enumerate(rank)]
        pack=[tok.pack(v,q[j],tools[ids[j]],None if menus is None else menus[start+j]) for j,v in enumerate(t)]
        span,cls=net.read(*[tt(a,dev) for a in arrays(pack)])
        sp=span.argmax(-1).tolist();cl=cls.argmax(-1).tolist()
        result.extend(dict(rank=r,selected=i,call=decode_typed(p,s,c)) for r,i,p,s,c in zip(rank,ids,pack,sp,cl))
    return result

class TypedOffline:
    def __init__(self,folder,head,device='cpu',custom=None):
        p=Path(folder);m=read(p/'export.json');head=Path(head)
        assert all(sha(p/k)==h for k,h in m['files'].items())
        h=read(head.with_suffix('.json'))
        if not __debug__ or sha(head)!=h['weights'] or sha(p/'net.safetensors')!=h['base']:raise ValueError('adapter or v13 base mismatch')
        self.model=combine(p/'net.safetensors',head,device)
        self.tok=TypedTokens(p/'tokenizer.json');self.tools=custom or read(p/'catalog.json')
    def result(self,text,tools=None):
        return propose(self.model,self.tok,self.tools if tools is None else tools,[text])[0]
    def __call__(self,text,tools=None):return self.result(text,tools)['call']
