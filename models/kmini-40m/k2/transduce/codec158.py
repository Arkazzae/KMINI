"""Per-field input. Supervision is prepared separately. No domain tables."""
from pathlib import Path
import sys
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'spell'))
from codec156 import chars,START,EOS,OTHER,KEY,QUESTION,REQ,OPT,LENGTH,decode
import json
WIDTH=600
MAXQ=411
def field(text,spec,default=None):
    path,t,required,en,desc=spec
    if en or t not in ('integer','string','number'):return
    if len(text)>MAXQ:text=text[:260]+'\u2026'+text[-150:]
    key=' '.join(path)[:48]
    if default is not None:desc='Default: '+str(default)+'. '+desc
    desc=desc[:min(222,WIDTH-len(text)-len(key)-4)]
    head=[REQ if required else OPT,103+('string','integer','number').index(t)]
    seq=head+chars(text)+[QUESTION]+chars(key)+[KEY]+chars(desc)
    assert len(seq)<=WIDTH
    return seq,[(2,text),(4+len(text)+len(key),desc)]
def raw_default(card,path):
    try:
        for name in path:card=card['properties'][name]
        v=card.get('default')
        if type(v) in (str,int,float):return v
    except (TypeError,KeyError,AttributeError):pass
def printable(x):return x if isinstance(x,str) else json.dumps(x,allow_nan=False)
def encode_output(v,sources):
    if v is None:return 0,[],[]
    s=printable(v)
    y=chars(s)
    if not y:return
    target=y+[EOS] if len(y)<LENGTH and OTHER not in y else []
    for mode,(base,txt) in zip((1,3),sources,strict=True):
        spans=[]
        j=txt.find(s)
        while j>=0 and len(spans)<8:
            if '\u2026' not in s:spans.append((base+j,base+j+len(s)-1))
            j=txt.find(s,j+1)
        if spans:return mode,spans,target
    if target:return 2,[],target
