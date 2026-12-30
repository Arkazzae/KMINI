"""Deployment requires an approved sequence adapter and the original frozen weights."""
from runtime1511 import *
from offline159 import Offline159
class Offline1511(System1511):
    def __init__(self,folder,custom=None,device='cpu'):
        if not __debug__:raise RuntimeError('Assertions required')
        root=Path(folder);d=root/'sequence';c=read(d/'choice.json')
        if not c['advance'] or not c['qualified']:raise ValueError('not selected')
        if sha(d/'sequence.safetensors')!=c['weights']:raise ValueError('wrong weights')
        if sha(root/'fusion/choice.json')!=c['parent']['v159']:raise ValueError('wrong baseline')
        base=Offline159(root,custom=custom,device=device)
        if c['source']!=base.config['source']:raise ValueError('wrong source')
        super().__init__(base,load1511(base.editor,d/'sequence.safetensors',device),c)
    def earlier(self,generate=True):
        return self.prior if generate else self.prior.earlier(False)
