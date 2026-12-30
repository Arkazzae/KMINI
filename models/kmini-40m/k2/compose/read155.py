"""Capture the frozen editor's contextual vectors alongside its unchanged outputs."""
from pathlib import Path
import sys
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'combine'))
from runtime153 import *
import runtime153 as prev
from model153 import Writer as FrozenWriter
class Extractor(FrozenWriter):
    def forward(self,ids,pos,lens,tags,en,flags,owners,proposal,score,observe):
        b,n=ids.shape;dev=ids.device;enc=self.base.enc
        f=pos.size(1)
        word=F.embedding(ids,torch.cat([self.special,enc.emb.weight[16:]]))
        bits=(((flags-1).clamp_min(0)[:,:,None]>>torch.arange(9,device=dev))&1).float()
        mask=(tags>0).float()*observe[:,None]
        # Independently mark the draft's proposed span, predicted truth value,
        # confidence, number of list elements and global call score.
        ptr=proposal[:,:,:2].long()
        active=ptr.gt(0).float()*mask[:,:,None]
        pre=ptr.float()/lens[:,None,None].clamp_min(1)
        bools=(proposal[:,:,2:3]==torch.arange(1,3,device=dev)).float()
        conf=proposal[:,:,3:5]/12.
        totals=proposal[:,:,5:7].clamp_max(8)/8.
        route=(score/12).clamp(-1,1)[:,None,None].expand(-1,f,1)
        data=torch.cat([pre,active,bools,conf,totals,route,torch.ones_like(route)],-1)
        mark=torch.zeros(b,n,2,device=dev).scatter_add_(1,ptr,active)
        delta=self.letter(bits)+self.mark(mark.clamp_max(2))
        add=self.feedback(data)*mask[:,:,None]
        x=word+delta.scatter_add(1,pos[:,:,None].expand(-1,-1,384),add)
        cos,sin=rotary(n,enc.c.dim//enc.c.heads,enc.c.rope_theta,dev)
        pad=ids.ne(0)[:,None,None,:]
        with torch.autocast(device_type=dev.type,dtype=torch.bfloat16,enabled=ids.is_cuda,cache_enabled=False):
            for i,block in enumerate(enc.blocks):
                update={}
                for j,name in enumerate(('qkv','o','w12','w3')):
                    w=getattr(block,name).weight
                    update[name+'.weight']=self.deltas[i*4+j](w)
                x=torch.func.functional_call(block,update,(x,pad,cos,sin))
            h=enc.norm(x).float()
        fields=h.gather(1,pos[:,:,None].expand(-1,-1,384))
        def att(query,key,d):
            q=query(fields).view(b,-1,2,d).transpose(1,2)
            k=key(h).view(b,n,2,d).permute(0,2,3,1)
            return (q@k).transpose(1,2)/math.sqrt(d)
        score2=self.rank(h[:,0]).squeeze(-1)
        z=att(self.field,self.word,96)
        # Summarize only the tokens belonging to this field, wherever it was serialized.
        ix=torch.arange(n,device=dev)
        left=pos+1
        div=(ids<=15)&(ids!=1)
        ends=torch.where(div,ix[None,:],n).flip(-1).cummin(-1).values.flip(-1)
        right=ends.gather(1,left.clamp_max(n-1))
        mem=(left[:,:,None]<=ix[None,None,:])&(ix[None,None,:]<right[:,:,None])
        name=mem.float()@h/mem.sum(-1,keepdim=True).clamp_min(1)
        role=self.roles(torch.cat([fields,name],-1)).reshape(b,f,2,96).transpose(1,2)
        cand=self.contrast(h).reshape(b,n,2,96).permute(0,2,3,1)
        z=z+(role@cand).transpose(1,2)/math.sqrt(96)
        ix=torch.arange(n,device=dev)
        direct=(ix[None,None,:,None]==ptr[:,:,None,:]).float()*mask[:,:,None,None]
        feedback=torch.cat([direct,direct*conf[:,:,None,:],mark[:,None,:,:].expand(-1,f,-1,-1)],-1)
        z=z+self.evidence(feedback).transpose(2,3)
        ok=ix[None,None,:]<lens[:,None,None]
        em=torch.zeros((b,f,n),dtype=torch.bool,device=dev)
        em.scatter_(-1,en,True);em[:,:,0]=True
        own=owners[:,None,:]==(1+torch.arange(f,device=dev))[None,:,None]
        allow=torch.where(en[:,:,:1]>0,em,ok|own)
        z=z.masked_fill(~allow[:,:,None,:],-1.e5)
        return score2,z,self.boolean(fields),att(self.rep_field,self.rep_word,64)-3.,self.flag(fields),self.characters(h,fields,pad),h
@torch.inference_mode()
def capture(net,raw,codec,observe=True,bs=64,mirror=True):
    dev=next(net.parameters()).device
    ix=[i for i,p in enumerate(raw) if p['branch']=='general' and not p['error']]
    extended={i:extend(codec,raw[i]['_p']) for i in ix}
    ix.sort(key=lambda i:len(extended[i][0]))
    out=[None]*len(raw)
    for k in range(0,len(ix),bs):
        idx=ix[k:k+bs];rows=[raw[i] for i in idx];packs=[extended[i] for i in idx]
        batch=inputs(packs);b,n=batch[0].shape
        flags=np.zeros((b,n),np.int64);owners=np.zeros_like(flags);arr=np.zeros((b,batch[1].shape[1],7),np.float32)
        for j,(p,x) in enumerate(zip(packs,rows,strict=True)):
            annotate(p,flags[j],owners[j])
            arr[j,:len(p[1])]=signal152(x['_p'],p,x['_sig'])
        rawscore=torch.tensor([p['score'] for p in rows],device=dev)
        show=torch.full((b,),float(observe),device=dev)
        data=[torch.from_numpy(x).to(dev) for x in (*batch,flags,owners,arr)]
        logits=net(*data,rawscore,show)
        sc,z,cl,ar,m,ch=[v.float().cpu().numpy() for v in logits[:6]]
        hidden=logits[6].half().cpu().numpy()
        if not np.all((z==-1.e5)|(np.abs(z)<500.)):raise RuntimeError('invalid review scores')
        if mirror:
            pv=[reverse_order(p,arr[j,:len(p[1])]) for j,p in enumerate(packs)]
            shifted=inputs([x[0] for x in pv])
            flags=np.zeros_like(flags);owners=np.zeros_like(owners);arr=np.zeros_like(arr)
            for j,(p,signal) in enumerate(pv):
                arr[j,:len(signal)]=signal
                annotate(p,flags[j],owners[j],packs[j])
            ds=[torch.from_numpy(x).to(dev) for x in (*shifted,flags,owners,arr)]
            r2,w,c2,a2,m2,ch2=[v.float().cpu().numpy() for v in net(*ds,rawscore,show)[:6]]
            if not np.all((w==-1.e5)|(np.abs(w)<500.)):raise RuntimeError('invalid reversed scores')
            for j,(p,_) in enumerate(pv):
                for i,opts in enumerate(p[4]):
                    if opts:
                        w[j,i,:,packs[j][4][i]]=w[j,i,:,opts].copy()
                    else:
                        l,q=p[9][i];start=l+p[1][i]-packs[j][1][i]
                        width=q[2]-1
                        if width:w[j,i,:,l:l+width]=w[j,i,:,start:start+width].copy()
            z=np.where(z>-90000,.5*(z+w),z)
            sc,cl,ar,m,ch=(sc+r2)*.5,(cl+c2)*.5,(ar+a2)*.5,(m+m2)*.5,(ch+ch2)*.5
        for j,i in enumerate(idx):
            p=packs[j]
            symbols=ch[j].argmax(-1)
            writes=generated(p,m[j],symbols)
            n=len(p[0]);f=len(p[1]);h=hidden[j,:n].copy()
            base=alternatives(p,z[j],cl[j],ar[j],m[j,:,:23])
            doc=document_values(p,z[j],m[j,:,:23],base)
            opt=(float(sc[j]),p[7],doc,writes,base)
            out[i]=(p,z[j,:f,:,:n].copy(),cl[j,:f].copy(),m[j,:f].copy(),h,opt,ch[j,:f].copy())
    return out
