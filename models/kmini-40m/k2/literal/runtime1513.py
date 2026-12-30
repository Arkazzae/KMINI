"""Paired scalar alternatives with a learned semantic read and the earlier ranking."""
from model1513 import *
class Recheck(Pool):
    def __init__(self,parent,raw,observe=True):
        super().__init__(parent,raw,observe)
        self.inputs=[];self.net_scores=None
        for row,x in enumerate(self.items):
            data=build_input(parent.reader.codec,x,self.old[x[0]]['call'])
            if data is not None:self.inputs.append((row,data))
        self.inputs.sort(key=lambda t:len(t[1][0]))
        self.prior=np.full((len(self.items),MAX_OPTIONS),-1.e4,np.float32)
        for i,(_,_,_,v) in enumerate(self.items):
            for j,opt in enumerate(v):self.prior[i,j]=max(-30.,opt[1])
    @torch.inference_mode()
    def rate(self,net):
        dev=next(net.parameters()).device
        out=np.full((len(self.items),MAX_OPTIONS,2),-1.e4,np.float32);out[:,0]=0
        for offset in range(0,len(self.inputs),128):
            rows,data=zip(*self.inputs[offset:offset+128],strict=True)
            b=tensors(data)
            pred=net(*[torch.from_numpy(x).to(dev).long() for x in b[:3]],torch.from_numpy(b[3]).to(dev))
            out[list(rows)]=pred.cpu().numpy()
        assert np.isfinite(out).all()
        self.net_scores=out
    def select(self,c):
        z=self.net_scores
        k=c['mix']
        a=z[:,:,0]*(1.-k)+k*z[:,:,1]+c['prior_scale']*self.prior
        a[:,0]+=c['keep']
        a[self.prior< -9000.]=-1.e4
        return a.argmax(-1)
    def predict(self,c):return self.apply(self.select(c))
class System1513:
    def __init__(self,prior,net,config):
        self.prior=prior;self.net=net;self.config=config
        self.model=prior.model;self.reader=prior.reader;self.tools=prior.tools
    def table(self,raw,observe=True):
        t=Recheck(self.prior,raw,observe)
        t.rate(self.net);return t
    def paired(self,raw,observe=True):
        t=self.table(raw,observe)
        return t.first,t.old,t.predict(self.config)
    def raw(self,rows,observe=True):return self.paired(self.reader.raw(rows),observe)[-1]
    def result(self,text,tools=None,menus=None):
        return self.raw([dict(text=text,tools=tools if tools is not None else self.tools,menus=menus)])[0]
    def __call__(self,text,tools=None):return self.result(text,tools)['call']
