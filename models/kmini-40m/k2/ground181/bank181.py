"""Candidate union, greedy ablation and batched UTF-8 beam search. No references available."""
from pathlib import Path
import sys
PATH181=Path(__file__).resolve().parent
for folder in ('write18','choose174'):
    sys.path.insert(0,str(PATH181.parent/folder))
from choose174 import Table,score_all,encode_values,evidence,as_json,Joint,Writer,First,assemble,np,torch,nn,FIELD,M,WIDTH,WORD
from runtime18 import Writer18,run_fields
from writer18 import pick
from features18 import extract,combine18,target,parse,START,EOS,OFF,LIMIT,PAD
from collections import Counter
import math
WIDTH181=WIDTH+17
SIZE=M+3
BEAM=3

@torch.inference_mode()
def search(net,h,f,s):
    B=BEAM;n=len(f);dev=f.device
    info=net.encode(h,f,s)
    active=torch.arange(n,device=dev)
    result=torch.zeros(n,B,LIMIT,device=dev,dtype=torch.long)
    seq=result[:,:1].clone();score=torch.zeros(n,1,device=dev)
    done=torch.zeros(n,1,device=dev,dtype=torch.bool)
    cur=torch.full((n,1),START,dtype=torch.long,device=dev);cache=None
    for at in range(LIMIT):
        z,cache=net.decode(info,cur,at,cache)
        lp,choices=z[:,0].clamp_min(1e-18).log().topk(B,-1)
        prev=score.shape[1];b=len(active)
        lp=lp.view(b,prev,B);choices=choices.view(b,prev,B)
        skip=done[...,None]
        # Exactly one zero-cost transition for a completed path.
        pad=torch.full_like(lp,-1.e8);pad[:,:,0]=0
        lp=torch.where(skip,pad,lp)+score[:,:,None]
        choices=torch.where(skip,PAD,choices)
        score,loc=lp.flatten(1).topk(B,1)
        parent=loc//B
        token=choices.flatten(1).gather(1,loc)
        seq=seq.gather(1,parent[:,:,None].expand(-1,-1,LIMIT))
        seq[:,:,at]=token
        done=done.gather(1,parent)|(token==EOS)
        result[active]=seq
        if at==LIMIT-1:break
        running=(~done.all(1)).nonzero().flatten()
        if not len(running):break
        src=(running[:,None]*prev+parent[running]).flatten()
        if prev==1 or len(running)!=b:info=pick(info,src)
        cache=pick(tuple(cache),src)
        cur=token[running].reshape(-1,1)
        active=active[running];seq=seq[running];score=score[running];done=done[running]
    return result.cpu().numpy()

@torch.inference_mode()
def sequence_scores(net,h,f,s,answers,side):
    items=[]
    for i,row in enumerate(answers):
        for j,v in enumerate(row):
            a=target(v)
            if a:items.append((len(a),i,j,a))
    items.sort()
    for start in range(0,len(items),256):
        block=items[start:start+256];length=block[-1][0]
        ids=torch.tensor([t[1] for t in block],device=h.device)
        y=torch.tensor([a+[0]*(length-k) for k,i,j,a in block],device=h.device)
        prob=net(h,f[ids],s[ids],y)
        sel=prob.gather(2,y.unsqueeze(-1)).squeeze(-1).clamp_min(1.e-8)
        mask=y.ne(0);n=mask.sum(-1)
        ll=sel.log()*mask
        last=sel.gather(1,(n-1).unsqueeze(-1)).squeeze(-1)
        q=torch.stack([sel[:,0],last,sel.masked_fill(~mask,1.).amin(1),
           ll.sum(1)/n,ll.sum(1)/n.float().sqrt(),((prob.argmax(-1)==y)|~mask).all(1).float()],1)
        rr=np.array([i for k,i,j,a in block]);col=np.array([j for k,i,j,a in block])
        side[rr,col,-7:-1]=q.clamp(-9.,1.).cpu().numpy()
        side[rr,col,-1]=1.

class Bank181:
    @torch.inference_mode()
    def __init__(self,m,ptr,adapter,rank,writer,req,cache=None):
        t=self.t=Table(m,ptr,adapter,req,cache)
        self.base=t.base;self.keys=t.keys;self.values=t.values;self.pp=t.pp
        n=len(t.keys)
        x=np.zeros((n,SIZE,WIDTH181),np.float16)
        x[:,:M,:WIDTH]=t.a['x']
        greedy=t.a['wide'].copy();wide=greedy.copy();origin=greedy.copy()
        prior=score_all(rank,'D',t.a)
        x[:,:M,WIDTH]=np.clip(prior,-1.,1.)
        x[:,:M,WIDTH+1]=np.arange(M)[None,:]<origin[:,None]
        extra={};addresses=[]
        spans=sorted(t.pp,key=lambda i:len(t.pp[i][0][0]))
        lookup={key:k for k,key in enumerate(t.keys)}
        for st in range(0,len(spans),384):
            ids=spans[st:st+384]
            ks=[lookup[i,j] for i in ids for j in range(len(t.pp[i][1]))]
            data=combine18([extract(m,[t.pp[i][0] for i in ids[k:k+96]]) for k in range(0,len(ids),96)])
            dev=m.reader.device
            one=run_fields(writer,data,[t.values[k][0] for k in ks],dev)
            h=torch.from_numpy(data['h']).to(dev)
            order=np.argsort(data['f'][:,2],kind='stable')
            for pos in range(0,len(order),160):
                idx=order[pos:pos+160];cells=[ks[r] for r in idx]
                s=torch.from_numpy(data['s'][idx,:int(data['f'][idx,2].max())]).to(dev)
                f=torch.from_numpy(data['f'][idx]).to(dev)
                paths=search(writer,h,f,s)
                for k,r,choices in zip(cells,idx,paths,strict=True):
                    i,j=t.keys[k];p,opts=t.pp[i];vs=t.values[k]
                    mapped={as_json(z):v for v,z in enumerate(vs)}
                    emitted=set()
                    for rank_no,seq in enumerate([one[r][0],*choices]):
                        valid,val=parse(seq,p[8][j])
                        if valid:
                            key=as_json(val)
                            if key not in emitted and len(emitted)<3 and (rank_no==0 or len(vs)<int(greedy[k])+2 or key in mapped):
                                emitted.add(key)
                                if key not in mapped:
                                    l=mapped[key]=len(vs)
                                    assert l<SIZE
                                    vs.append(val)
                                    x[k,l,:40]=evidence(p,j,opts,val,0.,l)
                                    addresses.append((k,l,extra.setdefault(key,len(extra))))
                                    x[k,l,WIDTH]=-1
                                l=mapped[key]
                                x[k,l,WIDTH+2+rank_no]=1.
                        if rank_no==0:greedy[k]=len(vs)
                    wide[k]=len(vs)
                    for l,v in enumerate(vs):
                        text=v if isinstance(v,str) else as_json(v)
                        x[k,l,WIDTH+6:WIDTH+10]=[len(text)/128.,v is None, v is not None and text in p[6],
                                                   v is not None and text.casefold() in p[6].casefold()]
                block=x[cells]
                sequence_scores(writer,h,f,s,[t.values[k] for k in cells],block)
                x[cells]=block
        if addresses:
            vec=encode_values(m,ptr,extra)
            row,col,keys=map(list,zip(*addresses))
            x[row,col,WIDTH-WORD:WIDTH]=vec[keys]
        assert (origin<=greedy).all() and (greedy<=wide).all() and (wide<=SIZE).all() and np.isfinite(x).all()
        self.a=dict(x=x,fields=t.a['fields'],idx=t.idx,origin=origin,greedy=greedy,wide=wide)
    def change(self,edits):return self.t.change(edits)
