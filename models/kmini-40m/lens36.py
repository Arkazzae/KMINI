"""Field-conditioned readout of local context. No task labels or fixed token lists."""
from policy36 import question
from torch import nn
import torch
import torch.nn.functional as F
import numpy as np
from safetensors.torch import load_file

class Local(nn.Module):
    def __init__(self):
        super().__init__()
        self.token=nn.Linear(384,20)
        self.context=nn.Linear(384,16)
        self.local=nn.Sequential(nn.Linear(40*5,36),nn.SiLU(),nn.Dropout(.08))
        self.pool=nn.Sequential(nn.Linear(36*5,36),nn.SiLU(),nn.Linear(36,4))
    @staticmethod
    def neighbors(x):
        return F.pad(x,(0,0,2,2)).unfold(1,5,1).flatten(2)
    def forward(self,h,ids,features,length,embedding):
        h1=self.context(F.layer_norm(h,(384,)))
        raw=self.token(F.layer_norm(F.embedding(ids,embedding),(384,)))
        mask=torch.arange(ids.size(1),device=h.device)[None,:]<length[:,None]
        z=torch.cat([h1,raw,features],dim=-1)*mask[:,:,None]
        z=self.local(self.neighbors(z))*mask[:,:,None]
        y=self.pool(self.neighbors(z))
        attention=y[:,:,3].masked_fill(~mask,-1.e4).softmax(1)
        return (y[:,:,:3]*attention[:,:,None]).sum(1)
def indicators(p):
    # All columns are derived from tokenizer positions and unnormalized token equality.
    ids=p['ids']
    pos=p['pos'][0]
    key=[];desc=[]
    for j in range(pos+1,len(ids)-1):
        if ids[j]==15:break
        key.append(ids[j])
    desc=[ids[i] for i,x in enumerate(p['owner']) if x==1]
    result=np.zeros((len(ids),4),np.float32)
    for n,v in enumerate(ids[:p['length']]):
        result[n]=[v in key,v in desc,bool(key) and v==key[0],bool(key) and v==key[-1]]
    return result
def load_local(path,seed,device):
    m=Local()
    m.load_state_dict(load_file(str(path/f'local-{seed}.safetensors')))
    return m.to(device).eval().requires_grad_(False)
@torch.inference_mode()
def local_correct(net,codec,encoder,layers,encode,tensorize,requests,items,cut):
    out=list(items)
    jobs=[];skipped=0
    for i,(r,item) in enumerate(zip(requests,items,strict=True)):
        if not item.get('call') or item.get('error'):continue
        tool=r['tools'][item['selected']]
        raw=tool.get('function',tool)
        assert item['call']['name']==raw['name']
        for field,v in item['call']['arguments'].items():
            if type(v)!=bool:continue
            if (raw.get('parameters',{}).get('properties') or {}).get(field,{}).get('type')!='boolean':continue
            try:p=encode(codec,r['text'],question(tool,field))
            except (ValueError,TypeError):
                skipped+=1
                continue
            jobs.append((i,field,v,p))
    jobs.sort(key=lambda t:len(t[-1]['ids']))
    changed=0;unknown=0
    for start in range(0,len(jobs),96):
        batch=jobs[start:start+96]
        p=tensorize([j[-1] for j in batch])
        ids,length=[torch.as_tensor(p[n],device=next(net.parameters()).device,dtype=torch.long) for n in ('ids','length')]
        h=encoder.hidden(layers,ids)
        vec=np.zeros((*ids.shape,4),np.float32)
        for j,(_,_,_,pack) in enumerate(batch):vec[j,:len(pack['ids'])]=indicators(pack)
        logits=net(h,ids,torch.tensor(vec,device=ids.device),length,layers[0].emb.weight)
        if not torch.isfinite(logits).all():raise ValueError('invalid Boolean logits')
        conf,pred=logits.softmax(1).max(1)
        for (i,key,old,_),v,c in zip(batch,pred.tolist(),conf.tolist(),strict=True):
            if v==2 or c<cut:unknown+=1;continue
            if bool(v)!=old:
                call=out[i]['call']
                out[i]=dict(out[i],call=dict(call,arguments={**call['arguments'],key:bool(v)}))
                changed+=1
    return out,dict(eligible=len(jobs),changed=changed,skipped=skipped,uncertain=unknown)
