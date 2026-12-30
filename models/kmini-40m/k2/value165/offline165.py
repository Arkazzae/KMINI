"""Only the locked first seed, no teacher and no control networks."""
from runtime165 import Student165,load165,torch,Router,Consent,load_policy
from model161 import load161
from offline1514 import Offline1514,normalized
from pathlib import Path
import json,hashlib
SELECTION='351e594b303531966926201f9d9a2f8aab2fb637b9f6640d4a8d37affc683657'
def sha(p):
    with open(p,'rb') as f:return hashlib.file_digest(f,'sha256').hexdigest()
class Offline165(Student165):
    def __init__(self,folder,custom=None,device='cpu'):
        if not __debug__:raise RuntimeError('Assertions required')
        root=Path(folder);d=root/'value165'
        if sha(d/'selection.json')!=SELECTION:raise ValueError('Mismatch in operating point')
        c=json.loads((d/'selection.json').read_text())
        if sha(root/'paired/choice.json')!=c['source']:raise ValueError('Wrong base')
        if sha(d/'loop.safetensors')!=c['loop']:raise ValueError('Wrong proposal module')
        if sha(d/'similar.safetensors')!=c['router']:raise ValueError('Wrong router')
        for k in ('wide','new_ok'):
            if sha(d/(k+'.safetensors'))!=c['weights'][k]:raise ValueError('Mismatch '+k)
        assert c['research'] and c['limit']==1 and c['steps']==3 and c['seed']==160121
        super().__init__(Offline1514(root,custom=custom,device=device),load161(d/'loop.safetensors',device),
            load165(d/'wide.safetensors',device),load_policy(Router,d/'similar.safetensors',device),
            load_policy(Consent,d/'new_ok.safetensors',device),c)
        self.research_only=True
