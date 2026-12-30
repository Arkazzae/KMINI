"""Deployment requires a locked intent adapter and its approved sequence reader."""
from runtime1512 import *
from offline1511 import Offline1511
class Offline1512(System1512):
    def __init__(self,folder,custom=None,device='cpu'):
        if not __debug__:raise RuntimeError('Assertions required')
        root=Path(folder);d=root/'spoken';c=read(d/'choice.json')
        if not c['advance'] or not c['qualified']:raise ValueError('Not selected')
        if sha(d/'intent.safetensors')!=c['weights']:raise ValueError('Wrong weights')
        if sha(root/'sequence/choice.json')!=c['parent']['v1511']:raise ValueError('Wrong sequence model')
        base=Offline1511(root,custom=custom,device=device)
        if c['source']!=base.config['source']:raise ValueError('Wrong source')
        super().__init__(base,load1512(base.model,d/'intent.safetensors',device),c)
    def earlier(self,generate=True):
        return self.prior if generate else self.prior.earlier(False)
