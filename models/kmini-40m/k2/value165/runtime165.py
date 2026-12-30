"""One-encoder proposals, a frozen router, a learned value scorer and an independent learned veto."""
from offers165 import *
from runtime161_fixed import Student161
from objective165 import torch,load165,gains
from consent165 import Consent,Router,reroute,gate,rep,scores,load_policy,suppress
class Pool:
    def __init__(self,board,loop):
        self.board=board
        self.path=board.evaluate(loop)
        self.batch=offers(board.bank,board_flags(board),self.path)
        self.idx=board.bank['idx']
        self.word=words(board.bank,self.batch['ids'])
    def edit(self,k,index):
        assert index>0 and self.batch['valid'][k,index]
        b=self.board;i,j=b.keys[k]
        p,opts=b.plans[i]
        path,old,bias,req=opts[j]
        v=b.values[i,j][self.batch['ids'][k,index]]
        assert as_json(v)!=as_json(old)
        args=opts.copy();args[j]=(path,v,bias,req)
        prop=assemble(p[7],args,0.,False)
        if prop is None:raise ValueError('Candidate validation mismatch')
        return dict(b.base[i],call=prop)
    @torch.inference_mode()
    def rate(self,net,cap=15):
        dev=next(net.parameters()).device
        width=(self.idx>=0).sum(1)
        result=np.full((len(self.word),N),-2.,np.float32)
        for k in sorted(set(width)-{0}):
            rows=np.flatnonzero(width==k)
            for start in range(0,len(rows),160):
                key=self.idx[rows[start:start+160],:k];assert (key>=0).all()
                x,v,w,f=[torch.as_tensor(z[key],device=dev) for z in (self.batch['x'],self.batch['valid'],self.word,self.board.bank['field'])]
                v=v.clone();v[:,:,cap+1:]=False
                g=gains(net(x,v,w,f),v)
                result[key]=g.cpu().numpy()
        assert np.isfinite(result).all() and np.array_equal(result>-2.,self.batch['valid'][:,1:]&(np.arange(N)<cap))
        return result
class Ranking:
    def __init__(self,pool,net,cap=15):
        self.pool=pool;self.board=pool.board
        self.gain=pool.rate(net,cap)
        self.best={}
        for i in sorted(self.board.active):
            active=pool.idx[i];keys=active[active>=0]
            options=self.gain[keys];a,b=divmod(int(options.argmax()),N)
            top=float(options[a,b])
            if top<=-2.:continue
            k=keys[a]
            self.best[i]=(top,pool.edit(k,b+1))
        self.ordered=sorted(self.best,key=lambda i:(-self.best[i][0],i))
    def predict(self,c):
        assert -1.<=c['margin']<=1. and c['limit']==1
        out=self.board.base.copy()
        for i in self.ordered:
            score,edit=self.best[i]
            if score<=c['margin']:break
            out[i]=edit
        return out
    def top(self,count):
        out=self.board.base.copy()
        for i in self.ordered[:count]:out[i]=self.best[i][1]
        return out
class Student165(Student161):
    def __init__(self,parent,loop,head,router,permission,config):
        super().__init__(reroute(parent,router,config['route_cut']),loop,config)
        self.head=head;self.permission=permission
    def rank(self,requests):return Ranking(Pool(self.table(requests),self.loop),self.head)
    def compare(self,requests):
        rank=self.rank(requests)
        edit=rank.predict(self.config)
        return rank.board.base,suppress(edit,gate(self.prior,requests,edit,self.permission),self.config['gate_cut'])
