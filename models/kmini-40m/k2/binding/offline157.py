"""CPU deployment of the locked v15.7 weights with a shared encoder."""
from runtime157 import *
class Offline157(System157):
    def __init__(self,folder,custom=None,device='cpu'):
        if not __debug__:raise RuntimeError('Assertions required')
        root=Path(folder);d=root/'offline';g=root/'binding'
        c=read(g/'choice.json')
        if not c['advance'] or not c['qualified']:raise ValueError('not selected')
        def check(f,h):
            if sha(f)!=h:raise ValueError(f.name)
            return f
        cfg=read(check(root/'editor/choice.json',c['parent']['v153']))
        check(root/'general/choice.json',cfg['source']['choice'])
        if c['source']!=cfg['source']:raise ValueError('wrong version')
        base=Offline14(root,custom=custom,device=device)
        net=Extractor(base.model)
        net.load_state_dict(load_file(str(check(root/'editor/writer.safetensors',cfg['weights']))))
        models=[selector(check(g/f'epoch-{i}.safetensors',digest),device) for i,digest in zip((4,5,6),c['selectors'],strict=True)]
        spell=speller(check(g/'speller.safetensors',c['speller']),device)
        m=verifier(check(g/'verifier.safetensors',c['weights']),device)
        super().__init__(base.model,net.to(device).eval(),models,spell,m,d/'tokenizer.json',c,cfg,base.tools)
    def earlier(self,generate=True):
        c=self.previous if generate else dict(self.previous,margin=None)
        return Earlier(self,c)
class Earlier:
    def __init__(self,engine,c):
        self.model=engine;self.c=c
    def result(self,text,tools=None,menus=None):
        e=self.model
        items=e.reader.raw([dict(text=text,tools=e.tools if tools is None else tools,menus=menus)])
        first=initial(items,e.reader.threshold)
        edits=[p[5] if p is not None else None for p in capture(e.editor,items,e.reader.codec,True)]
        return prev.finalize(first,edits,self.c)[0]
    def __call__(self,text,tools=None):return self.result(text,tools)['call']
