"""One learned permission to propose. A prediction never invokes the named function."""
from model1512 import *
class Requests:
    def __init__(self,parent):
        self.parent=parent
        for key in ('model','threshold','tok','device','codec','classify'):
            setattr(self,key,getattr(parent,key))
    def raw(self,req,bs=112):
        out=self.parent.raw(req,bs)
        for x,v in zip(req,out,strict=True):v['_intent']=pack_choice(self.codec,x,v)
        return out
def actions(logits,score,legacy,available,old,can,c):
    # The legacy catalog has no scalar rank threshold. Only explicit withdrawals can suppress its proposal.
    call,cancel=logits[:,0],logits[:,1]
    hard=(cancel>=c['cancel'])
    uncertain=(~legacy)&(call<c['veto'])
    reject=old&available&(hard|uncertain)
    recover=(~old)&can&available&(~legacy)&(~hard)&(score>=c['floor'])&(call>=c['restore'])
    return reject,recover
class Proposals:
    def __init__(self,prior,raw,observe=True):
        self.packs=[p['_intent'] for p in raw]
        self.available=np.array([p is not None for p in self.packs],bool)
        self.logits=None
        if not raw:
            self.old=[];self.first=[];self.low=[]
        else:
            # One evaluation of v15.9 followed by its list reader. Restore the original cutoff for comparison.
            wider=copy.copy(prior.prior)
            wider.config=dict(wider.config,threshold=-1.e6)
            t=Edits(prior.reader,wider,raw,observe)
            t.score(prior.net)
            self.first=t.first
            self.low=t.predict(dict(prior.config,threshold=-1.e6))
            def clipped(x):
                if x['score'] is not None and x['score']<prior.config['threshold']:return dict(x,call=None)
                return x
            self.old=[clipped(x) for x in self.low]
        self.prev=np.array([x['call'] is not None for x in self.old],bool)
        self.can=np.array([x['call'] is not None and not x['error'] for x in self.low],bool)
        self.score=np.array([x['score'] if x['score'] is not None else -1.e6 for x in self.old],np.float64)
        self.legacy=np.array([x['branch']=='legacy' for x in self.old],bool)
    def rate(self,net):self.logits=score_inputs(net,self.packs)
    def masks(self,c):return actions(self.logits,self.score,self.legacy,self.available,self.prev,self.can,c)
    def predict(self,c):
        drop,restore=self.masks(c)
        out=[]
        for i,x in enumerate(self.old):
            reason='keep'
            if drop[i]:reason='withhold';x=dict(x,call=None)
            elif restore[i]:reason='recover';x=self.low[i]
            index=int(self.logits[i,2])
            out.append(dict(x,intent=LABELS[index] if index>=0 else None,revision=reason))
        return out
class System1512:
    def __init__(self,prior,net,config):
        self.prior=prior;self.net=net;self.config=config
        self.model=prior.model;self.reader=Requests(prior.reader);self.tools=prior.tools
    def table(self,raw,observe=True):
        t=Proposals(self.prior,raw,observe)
        t.rate(self.net);return t
    def paired(self,raw,observe=True):
        t=self.table(raw,observe)
        return t.first,t.old,t.predict(self.config)
    def raw(self,rows,observe=True):return self.paired(self.reader.raw(rows),observe)[-1]
    def result(self,text,tools=None,menus=None):
        return self.raw([dict(text=text,tools=tools if tools is not None else self.tools,menus=menus)])[0]
    def __call__(self,text,tools=None):return self.result(text,tools)['call']
