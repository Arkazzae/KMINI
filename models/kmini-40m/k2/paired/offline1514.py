"""Deployment requires a locked literal adapter and its approved intent reader."""
from views1514 import *
from offline1512 import Offline1512
class Offline1514(System1514):
    def __init__(self,folder,custom=None,device='cpu'):
        if not __debug__:raise RuntimeError('Assertions required')
        root=Path(folder);d=root/'paired';c=read(d/'choice.json')
        if not c['advance'] or not c['qualified']:raise ValueError('Not selected')
        if sha(d/'paired.safetensors')!=c['weights']:raise ValueError('Wrong weights')
        if sha(root/'spoken/choice.json')!=c['parent']['v1512']:raise ValueError('Wrong intent model')
        base=Offline1512(root,custom=custom,device=device)
        if c['source']!=base.config['source']:raise ValueError('Wrong source')
        super().__init__(base,load1513(base.model,d/'paired.safetensors',device),c)
    def earlier(self,generate=True):
        return self.prior if generate else self.prior.earlier(False)
