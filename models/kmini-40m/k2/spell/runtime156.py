"""Learned character-level edits on top of frozen typed hypotheses."""
import sys
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'compose'))
from runtime155 import *
from codec156 import field_input,decode as value156
from model156 import Speller,generate
def speller(path,dev):
    net=Speller()
    net.load_state_dict(load_file(str(path)))
    return net.to(dev).eval()
class FieldTable(Tables):
    def __init__(self,reader,net,cfg,raw,models,observe=True):
        super().__init__(reader,net,cfg,raw,observe)
        self.z=np.mean([self.logits(m) for m in models],axis=0) if models else None
        self.examples=[]
        for x,p in zip(raw,self.plans,strict=True):
            if p is None:continue
            k,tool,options=p
            pack=x['_p']
            assert len(options)==len(pack[8])
            for j,(spec,(path,_,_)) in enumerate(zip(pack[8],options,strict=True)):
                assert path==spec[0]
                ids=field_input(pack[6],spec)
                if ids:self.examples.append((ids,k+j,spec[1]))
        self.examples.sort(key=lambda t:len(t[0]))
    def rewrite(self,net):
        dev=next(net.parameters()).device
        score=np.full(self.size,-np.inf,np.float32)
        prob=np.zeros(self.size,np.float32);values=[None]*self.size
        for i in range(0,len(self.examples),256):
            z=self.examples[i:i+256]
            width=min(300,24*((len(z[-1][0])+23)//24))
            data=np.zeros((len(z),width),np.int64)
            for k,(ids,*_) in enumerate(z):data[k,:len(ids)]=ids
            for j,tokens,margin,logp in generate(net,torch.from_numpy(data).to(dev)):
                _,idx,typ=z[j]
                assert np.isfinite(margin) and np.isfinite(logp)
                v=value156(tokens,typ)
                if v is not None:
                    score[idx]=margin;prob[idx]=logp;values[idx]=v
        return score,prob,values
    def picks(self,config,outputs=None):
        ids=self.select(self.z,config['keep'],config['omit']) if config['ranked'] else self.original
        if outputs is None:return ids
        score,lp,_=outputs
        return np.where((score+config['confidence']*lp)>=config['margin'],-1,ids)
    def predict156(self,outputs,config):
        ids=self.picks(config,outputs).tolist()
        values=outputs[-1] if outputs is not None else []
        out=[]
        for p,o in zip(self.plans,self.old,strict=True):
            if p is None:out.append(o);continue
            k,tool,options=p
            opts=[(path,values[k+j] if ids[k+j]<0 else v[ids[k+j]],1.,r) for j,(path,v,r) in enumerate(options)]
            call=assemble(tool,opts,0.,False) if o['score']>=config['threshold'] else None
            out.append(dict(o,call=call))
        return out
class System156(System15):
    def __init__(self,teacher,editor,models,net,tokenizer,c,prior,custom=None):
        super().__init__(teacher,editor,tokenizer,c,custom)
        self.models=models;self.previous=prior;self.net=net
    def table(self,raw,observe=True):
        return FieldTable(self.reader,self.editor,self.previous,raw,self.models,observe)
    def paired(self,raw,observe=True):
        t=self.table(raw,observe)
        return t.first,t.old,t.predict156(t.rewrite(self.net),self.config)
    def raw(self,rows,observe=True):
        return self.paired(self.reader.raw(rows),observe)[-1]
class Offline156(System156):
    def __init__(self,folder,custom=None,device='cpu'):
        if not __debug__:raise RuntimeError('Assertions required')
        root=Path(folder);d=root/'offline'
        c=read(root/'spell/choice.json');weights=root/'spell/speller.safetensors'
        if not c['advance'] or sha(weights)!=c['weights'] or sha(root/'editor/choice.json')!=c['parent']['v153']:raise ValueError('wrong version')
        cfg=read(root/'editor/choice.json')
        w=root/'editor/writer.safetensors'
        if sha(w)!=cfg['weights'] or sha(root/'general/choice.json')!=cfg['source']['choice']:raise ValueError('wrong editor')
        base=Offline14(root,custom=custom,device=device)
        net=Extractor(base.model)
        net.load_state_dict(load_file(str(w)))
        models=[]
        for i,h in enumerate(c['selectors']):
            p=root/'spell'/f'group-{i}.safetensors'
            if sha(p)!=h:raise ValueError('wrong selector')
            models.append(selector(p,device))
        if len(models)!=(3 if c['ranked'] else 0):raise ValueError('selector count')
        super().__init__(base.model,net.to(device).eval(),models,speller(weights,device),d/'tokenizer.json',c,cfg,base.tools)
