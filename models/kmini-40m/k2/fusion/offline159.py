"""One shared backbone, two frozen readers and the locked scorer."""
from runtime159 import *
from offline157 import Offline157
class Offline159(System159):
    def __init__(self,folder,custom=None,device='cpu'):
        if not __debug__:raise RuntimeError('Assertions required')
        root=Path(folder);d=root/'fusion'
        c=read(d/'choice.json')
        if not c['advance'] or not c['qualified']:raise ValueError('not selected')
        if sha(d/'judge.safetensors')!=c['weights'] or sha(d/'reader.safetensors')!=c['parent']['reader8']:raise ValueError('wrong weights')
        if sha(root/'binding/choice.json')!=c['parent']['v157']:raise ValueError('wrong baseline')
        base=Offline157(root,custom=custom,device=device)
        if c['source']!=base.config['source']:raise ValueError('wrong source')
        super().__init__(base,load158(d/'reader.safetensors',device),judge(d/'judge.safetensors',device),c)
    def earlier(self,generate=True):
        return self.prior if generate else self.prior.earlier(False)
