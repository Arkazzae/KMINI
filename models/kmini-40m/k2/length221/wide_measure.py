"""One private instance, two frozen views. Restore all runtime bindings on exit."""
from contextlib import contextmanager
import types
import schema14 as sc
import read155,codec152,detail192
def symbols(fn,**kw):
    return types.FunctionType(fn.__code__,dict(fn.__globals__,**kw),fn.__name__,fn.__defaults__,fn.__closure__)
def wide(p):return p[2]>181 or len(p[0])>256
class Longer(sc.Codec):
    big=symbols(sc.Codec.pack,MAX=1280)
    def __init__(self,parent):self.t=parent.t
    def text(self,s):
        q=self.t.encode(s,add_special_tokens=False)
        if not 1<=len(q.ids)<=1024:raise sc.Invalid('length')
        return [2]+[x if x>=16 else 1 for x in q.ids]+[3],[(0,0)]+q.offsets
    def pack(self,s,t,q=None):
        data=q or self.text(s)
        if len(data[1])>181:return self.big(s,t,data)
        try:return super().pack(s,t,data)
        except sc.Invalid as e:
            if str(e)!='too long':raise
            return self.big(s,t,data)
extend1280=symbols(codec152.extend,MAX=1280)
expand1280=symbols(detail192.expand192,MAX=1280)
def expand(c,p):
    return (expand1280 if wide(p) else detail192.expand192)(c,p)[0]
@contextmanager
def wider(m):
    # Isolated research process only. Neither checkpoints nor original files are touched.
    old=m.reader.codec;c=Longer(old)
    ext=read155.extend
    def dispatch(codec,p):
        return (extend1280 if wide(p) else ext)(codec,p)
    chain=[];r=m.reader
    while r is not None:
        assert r not in chain and r.codec is old
        chain.append(r);r=getattr(r,'parent',None)
    try:
        for reader in chain:reader.codec=c
        read155.extend=dispatch
        assert m.prior.reader.codec is c
        yield c
    finally:
        read155.extend=ext
        for reader in chain:reader.codec=old
