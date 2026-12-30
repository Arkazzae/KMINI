"""Runtime for a standalone one-encoder KMINI v16.1 student. No action execution."""
from features161 import rows14,encode16,as_json,assemble,OPTIONS
from model161 import STEPS,load161
from collections import defaultdict
import numpy as np
import torch
@torch.inference_mode()
def read_steps(net,bank,steps=STEPS,feedback=True,refresh=True):
    size=len(bank['x'])
    result=np.empty((steps,size,OPTIONS+1),np.float32)
    if not size:return result
    dev=next(net.parameters()).device
    index=bank['idx']
    widths=(index>=0).sum(axis=1)
    for width in sorted(set(widths)-{0}):
        rows=np.flatnonzero(widths==width)
        for start in range(0,len(rows),160):
            sel=index[rows[start:start+160],:width]
            assert (sel>=0).all()
            x=[torch.as_tensor(bank[key][sel],device=dev) for key in ('x','word','field','valid')]
            x.extend(torch.as_tensor(bank[key][rows[start:start+160]],device=dev) for key in ('ctx','attend'))
            path=net(*x,steps=steps,feedback=feedback,refresh=refresh)
            for i,(scores,_) in enumerate(path):result[i,sel]=scores.cpu().numpy()
    assert np.isfinite(result).all()
    return result
class Board161:
    def __init__(self,parent,requests):
        raw,self.base,units,self.first,self.twelve=rows14(parent,requests)
        self.bank,self.plans,self.keys,self.values=encode16(parent.model,[r.get('_p') if r['branch']=='general' else None for r in raw],units)
        self.active={i for i,j in self.keys}
        self.options=sum(len(x) for x in self.values.values())
    def evaluate(self,net,steps=STEPS,feedback=True,refresh=True):
        return read_steps(net,self.bank,steps,feedback,refresh=refresh)
    def predict(self,scores,c):
        assert scores.shape==(len(self.keys),OPTIONS+1)
        edits=defaultdict(list)
        if self.keys:
            alt=scores[:,1:OPTIONS].argmax(1)+1
            gain=scores[np.arange(len(alt)),alt]-np.maximum(scores[:,0],scores[:,OPTIONS])
            for k in np.flatnonzero((gain>c['margin']) & (scores[np.arange(len(alt)),alt]>scores[:,OPTIONS])):
                i,j=self.keys[k];value=self.values[i,j][int(alt[k])]
                edits[i].append((-float(gain[k]),j,value))
        out=self.base.copy()
        for i,updates in edits.items():
            p,opts=self.plans[i];args=opts.copy()
            for _,j,value in sorted(updates)[:c['limit']]:
                path,old,b,req=opts[j]
                assert as_json(old)!=as_json(value)
                args[j]=(path,value,b,req)
            proposed=assemble(p[7],args,0.,False)
            if proposed is not None:out[i]=dict(self.base[i],call=proposed)
        return out
class Student161:
    def __init__(self,parent,net,config):
        self.prior=parent;self.model=parent.model;self.reader=parent.reader;self.tools=parent.tools
        self.loop=net;self.config=config
    def table(self,requests):return Board161(self.prior,requests)
    def compare(self,requests):
        b=self.table(requests)
        return b.base,b.predict(b.evaluate(self.loop)[-1],self.config)
    def raw(self,requests):return self.compare(requests)[1]
    def result(self,text,tools=None,menus=None):
        return self.raw([dict(text=text,tools=tools if tools is not None else self.tools,menus=menus)])[0]
    def __call__(self,text,tools=None):return self.result(text,tools)['call']
