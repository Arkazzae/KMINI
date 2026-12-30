"""Use the v16.2 pool and select a single edit by estimated net gain."""
from objective163 import gains,load162,torch
from runtime162 import Pool as OriginalPool,Ranking as OriginalRanking,Joint162,N,STEPS,np,as_json
class Pool(OriginalPool):
    @torch.inference_mode()
    def rate(self,net,method='risk'):
        dev=next(net.parameters()).device
        width=(self.idx>=0).sum(1)
        result=np.full((len(self.word),N),-2.,np.float32)
        for k in sorted(set(width)-{0}):
            rows=np.flatnonzero(width==k)
            for start in range(0,len(rows),160):
                key=self.idx[rows[start:start+160],:k];assert (key>=0).all()
                x,v,w,f=[torch.as_tensor(z[key],device=dev) for z in (self.batch['x'],self.batch['valid'],self.word,self.board.bank['field'])]
                g=gains(net(x,v,w,f),v,method)
                result[key]=g.cpu().numpy()
        assert np.isfinite(result).all() and np.array_equal(result>-2.,self.batch['valid'][:,1:])
        return result

class Ranking(OriginalRanking):
    def __init__(self,pool,net,method='risk',reference=None):
        self.pool=pool;self.board=pool.board
        self.gain=pool.rate(net,method)
        self.best={};self.selected={}
        for i in sorted(self.board.active):
            active=pool.idx[i];keys=active[active>=0]
            options=self.gain[keys]
            a,b=divmod(int(options.argmax()),N)
            if options[a,b]<=-2.:continue
            if method=='offset':
                assert reference.pool is pool
                a,b=reference.selected[i]
                assert options[a,b]>=options.max()-2.e-6
            self.selected[i]=(a,b)
            self.best[i]=(float(options[a,b]),pool.edit(keys[a],b+1))
        self.ordered=sorted(self.best,key=lambda i:(-self.best[i][0],i))
class Risk163(Joint162):
    def rank(self,requests):
        return Ranking(Pool(self.table(requests),self.loop),self.head)
