"""Only the locked first seed, no teacher and no control networks."""
from runtime166 import Student166,load165,torch,Router,Split,load_policy
from model161 import load161
from offline1514 import Offline1514,normalized
from pathlib import Path
import json,hashlib
SELECTION='35bed70c174f2c27ba3c4fbdbbe9d249b94a4ac5eddc79897fe10ab3efc572e3'
def sha(p):
    with open(p,'rb') as f:return hashlib.file_digest(f,'sha256').hexdigest()
class Offline166(Student166):
    def __init__(self,folder,custom=None,device='cpu'):
        if not __debug__:raise RuntimeError('Assertions required')
        root=Path(folder);d=root/'mine166'
        if sha(d/'selection.json')!=SELECTION:raise ValueError('Mismatch in operating point')
        c=json.loads((d/'selection.json').read_text())
        if sha(root/'paired/choice.json')!=c['source']:raise ValueError('Wrong base')
        if sha(d/'loop.safetensors')!=c['loop']:raise ValueError('Wrong proposal module')
        if sha(d/'similar.safetensors')!=c['router']:raise ValueError('Wrong router')
        for k in ('mined','diverse_split'):
            if sha(d/(k+'.safetensors'))!=c['weights'][k]:raise ValueError('Mismatch '+k)
        assert c['research'] and c['limit']==1 and c['steps']==3 and c['seed']==160121
        super().__init__(Offline1514(root,custom=custom,device=device),load161(d/'loop.safetensors',device),
            load165(d/'mined.safetensors',device),load_policy(Router,d/'similar.safetensors',device),
            load_policy(Split,d/'diverse_split.safetensors',device),c)
        self.research_only=True

    def compare(self,requests):
        if not requests:return [],[]
        return super().compare(requests)
