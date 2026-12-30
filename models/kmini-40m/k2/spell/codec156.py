"""Character input and output codec. No words or semantic mappings."""
import numpy as np,json
PAD,EOS,START,OTHER,KEY,QUESTION,REQ,OPT=0,96,97,98,99,100,101,102
WIDTH=300
LENGTH=25
def chars(txt):
    return [ord(c)-31 if ' '<=c<='~' else OTHER for c in txt]
def source(text,path,typ,required,desc):
    q=chars(text[:195])
    if len(text)>195:q=chars(text[:126])+[OTHER]+chars(text[-68:])
    prefix=[REQ if required else OPT,103+('string','integer','number').index(typ)]
    detail=chars(' '.join(path))[:36]+[KEY]+chars(desc)[:90]
    return prefix+q+[QUESTION]+detail[:WIDTH-3-len(q)]
def field_input(text,p):
    path,t,req,en,desc=p
    if en or t not in ('integer','string','number'):return
    return source(text,path,t,req,desc)
def field_output(v,t,x):
    if v is None:return 0,[]
    s=v if isinstance(v,str) else json.dumps(v,allow_nan=False)
    y=chars(s)
    if not y or len(y)>=LENGTH or OTHER in y:return 0,[]
    return (1 if s in x else 2),y+[EOS]
def decode(ids,typ):
    if EOS not in ids or ids[0]==EOS:return
    q=ids[:ids.index(EOS)]
    if not all(1<=n<=95 for n in q):return
    s=''.join(chr(n+31) for n in q)
    if not s.strip():return
    if typ=='string':return s
    try:
        v=json.loads(s)
        if type(v)==int or (typ=='number' and type(v)==float and np.isfinite(v)):return v
    except (ValueError,TypeError,OverflowError):pass
