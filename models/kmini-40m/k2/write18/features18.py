"""One source tape per field with pointers to shared, frozen KMINI states. No label features."""
from pathlib import Path
import numpy as np
import torch, json
from schema14 import inputs,as_json,valid
SRC=320
LIMIT=48
PAD,EOS,START,OMIT,OFF=0,1,2,3,4
VOCAB=260
def target(v):
    if v is None:return [OMIT,EOS]
    s=v if isinstance(v,str) else as_json(v)
    raw=s.encode('utf-8')
    if not raw or len(raw)>=LIMIT:return []
    return [OFF+x for x in raw]+[EOS]
def parse(sequence,spec):
    path,t,req,en,_=spec
    try:
        ids=list(sequence);stop=ids.index(EOS)
        if ids[:stop]==[OMIT] and not req:return True,None
        if not stop or stop>=LIMIT:return False,None
        text=bytes(int(x)-OFF for x in ids[:stop]).decode('utf-8')
        if t=='string':v=text
        else:v=json.loads(text)
        if t.startswith('array:'):
            if not isinstance(v,list) or not all(valid(q,t[6:]) for q in v):return False,None
        elif not valid(v,t) or (en and v not in en):return False,None
        if isinstance(v,str) and not v.strip():return False,None
        as_json(v)
        return True,v
    except (ValueError,TypeError,UnicodeError,OverflowError,RecursionError):return False,None

def tape(p):
    # Tokenizer offsets index Unicode code points. Extend each wordpiece to its bytes.
    words=p[6]
    context=[0]*len(words)
    for i,(l,r) in enumerate(p[5][1:],1):
        context[l:r]=[i]*(r-l)
    buf=[(0,EOS,1)]
    for c,idx in zip(words,context,strict=True):
        for byte in c.encode('utf-8'):buf.append((idx,byte+OFF,2))
    raw=[]
    for j,(path,t,req,en,desc) in enumerate(p[8]):
        pos=p[1][j]
        more=[]
        for start,value in zip(p[4][j],en,strict=True):
            more.append((start,START,3))
            more.extend((start,b+OFF,3) for b in str(value).encode('utf-8')[:48])
        keep=min(len(buf),SRC-min(96,len(more)))
        prop=buf[:keep]+more
        if len(prop)<SRC and desc:
            prop.append((pos,START,4))
            prop.extend((pos,b+OFF,4) for b in str(desc).encode('utf-8')[:64])
        raw.append((pos, p[3][j]+8*int(req)+16*bool(en),prop[:SRC]))
    return raw

@torch.inference_mode()
def extract(m,packs):
    x=inputs(packs)[0];b,n=x.shape
    h=m.model.hidden(torch.from_numpy(x).to(m.reader.device)).half().cpu().numpy()
    if not np.isfinite(h).all():raise ValueError('Nonfinite hidden state')
    length=sum(len(p[8]) for p in packs)
    fields=np.zeros((length,3),np.int32)
    source=np.zeros((length,SRC,3),np.int32)
    states=[];at=0;k=0
    for p,row in zip(packs,h,strict=True):
        # Compress the state table without dropping any referenced token.
        used=list(range(p[2]))+list(p[1])+[s for a in p[4] for s in a]
        table=np.zeros(n,np.int32);table[used]=at+np.arange(len(used),dtype=np.int32)
        states.append(row[used]);at+=len(used)
        for pos,tag,tokens in tape(p):
            length=len(tokens)
            a=source[k,:length];a[:]=tokens;a[:,0]=table[a[:,0]]
            fields[k]=table[pos],tag,length
            k+=1
    assert k==len(fields) and (fields[:,1]>0).all() and (fields[:,1]<32).all()
    return dict(h=np.concatenate(states),f=fields,s=source)
def combine18(data):
    at=0
    for a in data:
        a['s'][:,:,0]+=at;a['f'][:,0]+=at;at+=len(a['h'])
    assert at<2**31
    return {k:np.concatenate([a[k] for a in data]) for k in data[0]}
def labels(rows,packs):
    y=[]
    for r,p in zip(rows,packs,strict=True):
        for path,*_ in p[8]:
            v=r['args'].get(path[0])
            tokens=target(v)
            y.append(tokens+[PAD]*(LIMIT-len(tokens)))
    return np.array(y,np.int16)
