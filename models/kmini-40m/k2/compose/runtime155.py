"""Compose one call from typed alternatives, with an explicit omission candidate."""
from pool155 import *
from model155 import ChoiceNet
from safetensors.torch import load_file
def selector(path,device):
    model=ChoiceNet()
    model.load_state_dict(load_file(str(path)))
    return model.to(device).eval()
class Tables:
    def __init__(self,reader,net,cfg,raw,observe=True):
        self.first=initial(raw,reader.threshold)
        cap=capture(net,raw,reader.codec,observe)
        self.old=prev.finalize(self.first,[item[5] if item is not None else None for item in cap],cfg)
        offset=0;rows=[];self.plans=[];omit=[]
        for x,item in zip(raw,cap,strict=True):
            if item is None:
                self.plans.append(None);continue
            t=vectorize(x,item,observe)
            tool=item[0][7]
            options=choose152(item[5],0.)[2]
            if t is None:
                assert not options
                self.plans.append((offset,tool,[]));continue
            *xs,vals=t;rows.append(xs)
            omit.extend(v.index(None) for v in vals)
            self.plans.append((offset,tool,[(o[0],v,o[3]) for o,v in zip(options,vals,strict=True)]))
            offset+=len(vals)
        self.size=offset
        self.omit=np.array(omit,dtype=np.int64)
        self.col=np.arange(offset)
        self.data=[np.concatenate(g) for g in zip(*rows)] if rows else []
        self.original=self.data[-1] if rows else self.omit
        self.routed=np.array([p is not None for p in self.plans],dtype=bool)
        self.scores=np.array([p['score'] if p['score'] is not None else 0 for p in self.old])
    @torch.inference_mode()
    def logits(self,model):
        if not self.size:return np.empty((0,CAP),np.float32)
        dev=next(model.parameters()).device
        out=[]
        for i in range(0,self.size,768):
            b=[torch.from_numpy(x[i:i+768]).to(dev) for x in self.data[:4]]
            out.append(model(*b).cpu().numpy())
        result=np.concatenate(out)
        if not np.all(np.isfinite(result)):raise RuntimeError('invalid selector scores')
        return result
    def select(self,z,keep,omit):
        z=z.copy()
        z[self.col,self.original]+=keep
        z[self.col,self.omit]+=omit
        return z.argmax(-1)
    def calls(self,picks):
        ids=picks.tolist()
        result=[]
        for plan,o in zip(self.plans,self.old,strict=True):
            if plan is None:
                result.append(o['call']);continue
            k,tool,points=plan
            opts=[(p,vs[ids[k+j]],1.,r) for j,(p,vs,r) in enumerate(points)]
            result.append(assemble(tool,opts,0.,False))
        return result
    def predict(self,z,cfg):
        picks=self.select(z,cfg['keep'],cfg['omit'])
        values=self.calls(picks)
        active=~self.routed|(self.scores>=cfg['threshold'])
        return [dict(o,call=value if used else None) for o,value,used in zip(self.old,values,active,strict=True)]
    def verify(self):
        calls=self.calls(self.original)
        assert all(as_json(p['call'])==as_json(v if not used or s>=-3 else None) for p,v,used,s in zip(self.old,calls,self.routed,self.scores,strict=True))
class System155(System15):
    def __init__(self,teacher,editor,ranker,tokenizer,c,prior,custom=None):
        super().__init__(teacher,editor,tokenizer,c,custom)
        self.ranker=ranker;self.previous=prior
    def paired(self,raw,observe=True):
        t=Tables(self.reader,self.editor,self.previous,raw,observe)
        return t.first,t.old,t.predict(t.logits(self.ranker),self.config)
    def raw(self,rows,observe=True):
        return self.paired(self.reader.raw(rows),observe)[-1]
class Offline155(System155):
    def __init__(self,folder,custom=None,device='cpu'):
        if not __debug__:raise RuntimeError('Assertions required')
        root=Path(folder);d=root/'offline'
        c=read(root/'selector/choice.json');weights=root/'selector/selector.safetensors'
        if not c['advance'] or sha(weights)!=c['weights'] or sha(root/'editor/choice.json')!=c['parent']['v153']:raise ValueError('wrong version')
        cfg=read(root/'editor/choice.json')
        w=root/'editor/writer.safetensors'
        if sha(w)!=cfg['weights'] or sha(root/'general/choice.json')!=cfg['source']['choice']:raise ValueError('wrong editor')
        base=Offline14(root,custom=custom,device=device)
        net=Extractor(base.model)
        net.load_state_dict(load_file(str(w)))
        super().__init__(base.model,net.to(device).eval(),selector(weights,device),d/'tokenizer.json',c,cfg,base.tools)
