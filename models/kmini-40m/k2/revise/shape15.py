"""Surface and boundary features, independent of domain, schema names and language."""
import numpy as np
from schema14 import *
def shape(p):
    # Bits describe this subword and its separation from adjacent tokens.
    off=p[5];txt=p[6]
    out=[0]
    for i,(l,r) in enumerate(off[1:],1):
        a=txt[l:r]
        out.append(1+int(a.isdigit())+2*int(a.isalpha())+4*int(a[:1].isupper())+8*int(a.isupper())
           +16*int(l==0 or txt[l-1:l].isspace())+32*int(r==len(txt) or txt[r:r+1].isspace())
           +64*int(l>0 and txt[l-1:l].isalnum())+128*int(txt[r:r+1].isalnum())+256*int(len(a)>1))
    return out
