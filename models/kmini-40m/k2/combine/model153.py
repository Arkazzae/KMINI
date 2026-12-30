"""A trainable second reading of the same request and schema plus its first draft."""
from base153 import *
from signals15 import *
from model import rotary
from shape15 import *
from base153 import *
from safetensors.torch import load_file,save_file
import copy
class Characters(nn.Module):
    """Parallel ASCII and EOS predictions using positions and cross-attention to request and schema."""
    def __init__(self):
        super().__init__()
        self.positions=nn.Parameter(torch.randn(25,128)*.32)
        self.start=nn.Linear(384,128)
        self.memory=nn.Linear(384,256)
        self.layers=nn.ModuleList(nn.ModuleList([
           nn.Sequential(nn.LayerNorm(128),nn.Linear(128,128)),
           nn.Linear(128,128),nn.Sequential(nn.LayerNorm(128),nn.Linear(128,256),nn.SiLU(),nn.Linear(256,128))
        ]) for _ in range(2))
        self.output=nn.Sequential(nn.LayerNorm(128),nn.Linear(128,96))
    def forward(self,h,fields,mask):
        b,n,_=h.shape;f=fields.shape[1]
        def to_heads(x):return x.reshape(b,-1,4,32).transpose(1,2)
        with torch.autocast(device_type=h.device.type,dtype=torch.bfloat16,enabled=h.is_cuda,cache_enabled=False):
            kv=self.memory(h)
            k,v=(to_heads(a) for a in kv.chunk(2,-1))
            x=(self.start(fields)[:,:,None]+self.positions).reshape(b,f*25,128)
            for proj,out,ff in self.layers:
                y=F.scaled_dot_product_attention(to_heads(proj(x)),k,v,attn_mask=mask)
                x=x+out(y.transpose(1,2).reshape(b,f*25,128))
                x=x+ff(x)
            return self.output(x).float().view(b,f,25,96)
class Writer(nn.Module):
    def __init__(self,teacher):
        super().__init__()
        object.__setattr__(self,'base',teacher.base)
        self.path=teacher.path
        for key in ('deltas','word','field','rank','boolean','rep_field','rep_word'):
            setattr(self,key,copy.deepcopy(getattr(teacher,key)).requires_grad_(True))
        self.special=nn.Parameter(teacher.special.detach().clone())
        self.letter=nn.Linear(9,384,bias=False)
        self.feedback=nn.Linear(12,384,bias=False)
        self.mark=nn.Linear(2,384,bias=False)
        for layer in (self.letter,self.mark,self.feedback):nn.init.zeros_(layer.weight)
        self.flag=nn.Sequential(nn.LayerNorm(384),nn.Linear(384,128),nn.SiLU(),nn.Linear(128,24))
        self.characters=Characters()
        self.roles=nn.Sequential(nn.LayerNorm(768),nn.Linear(768,192),nn.SiLU(),nn.Linear(192,192))
        self.contrast=nn.Linear(384,192)
        nn.init.zeros_(self.roles[-1].weight);nn.init.zeros_(self.roles[-1].bias)
        self.evidence=nn.Sequential(nn.Linear(6,24),nn.SiLU(),nn.Linear(24,2))
        nn.init.zeros_(self.evidence[-1].weight);nn.init.zeros_(self.evidence[-1].bias)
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
        return score2,z,self.boolean(fields),att(self.rep_field,self.rep_word,64)-3.,self.flag(fields),self.characters(h,fields,pad)
def writernet(teacher,weights,device):
    model=Writer(teacher).to(device)
    model.load_state_dict(load_file(str(weights)));return model.eval()

def starting(teacher):
    assert source153()
    net=Writer(teacher)
    missing,extra=net.load_state_dict(load_file(str(Z/'writer.safetensors')),strict=False)
    assert missing and not extra and all(k.startswith(('roles.','contrast.')) for k in missing)
    return net
