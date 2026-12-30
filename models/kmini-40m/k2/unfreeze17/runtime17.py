"""Private English draft-only runner. Evaluate all fields synchronously at each step."""
from model17 import *
from base14 import read,sha
THRESH=.75
MODES={'step1':(0,THRESH),'step2':(1,THRESH),'main':(2,THRESH),'open':(2,0.)}
def get_base(m,req):
    raw=m.prior.reader.raw(req)
    drafts=m.prior.table(raw).predict(m.prior.config)
    final=decide(m.prior,req,drafts,m.permission,m.config['gate_cut'])
    packs={}
    for i,(r,o) in enumerate(zip(raw,final,strict=True)):
        if not o['call'] or o.get('intent')!='call' or o['error'] or r['branch']!='general':continue
        p=r.get('_p')
        if not p or not p[8] or o['call']['name']!=p[7]['name']:continue
        opts=[(path,value_at(o['call'],path),1.,required) for path,_,required,_,_ in p[8]]
        if as_json(assemble(p[7],opts,0.,False))==as_json(o['call']):packs[i]=(p,opts)
    return final,packs
def change(row,proposal,sp,cl,n,cut):
    p,opts=proposal;out=opts.copy()
    for j,(path,k,req,en,_) in enumerate(p[8]):
        if k.startswith('array:'):continue
        if k=='boolean':
            if cl[j,0]<cut:continue
            val=(None,False,True)[int(cl[j,1])]
        else:
            if min(sp[j,:,0])<cut:continue
            l,r=map(int,sp[j,:,1])
            if l==n or r==n:continue
            try:
                if l==r==0:val=None
                elif en:
                    if l!=r or l not in p[4][j]:continue
                    val=en[p[4][j].index(l)]
                else:val=parse_span(p,k,l,r)
            except (ValueError,TypeError,IndexError,OverflowError):continue
        out[j]=(path,val,1.,req)
    prop=assemble(p[7],out,0.,False)
    if prop is None or as_json(row['call'])==as_json(prop):return row,0
    count=sum(as_json(a[1])!=as_json(b[1]) for a,b in zip(opts,out,strict=True))
    assert count>0 and prop['name']==row['call']['name']
    return dict(row,call=prop,revision='pointer17'),count
@torch.inference_mode()
def proposals(m,head,base,packs,modes=MODES):
    result={k:base.copy() for k in modes}
    changed={k:np.zeros(len(base),np.int16) for k in modes}
    ids=sorted(packs,key=lambda i:len(packs[i][0][0]))
    def compact(z):
        conf,idx=z.softmax(-1).max(-1)
        return torch.stack((conf,idx.float()),-1).cpu().numpy()
    for at in range(0,len(ids),96):
        sel=ids[at:at+96]
        data=[torch.as_tensor(a,device=m.reader.device) for a in inputs([packs[i][0] for i in sel])]
        steps=head(m.model,*data)
        for t in sorted({v[0] for v in modes.values()}):
            sp,cl=map(compact,steps[t])
            if not np.isfinite(sp).all() or not np.isfinite(cl).all():raise ValueError('Nonfinite predictions')
            for k,(step,cut) in modes.items():
                if step!=t:continue
                for j,i in enumerate(sel):
                    result[k][i],changed[k][i]=change(base[i],packs[i],sp[j],cl[j],data[0].shape[1],cut)
    return result,changed

class Trial:
    def __init__(self,name='T17001',device='cpu'):
        lock=read(W17/'fit.json')
        assert name in lock['arms']
        assert lock['arms'][name]==sha(W17/(name+'.json'))
        cfg=read(W17/(name+'.json'));weight=W17/(name+'.safetensors')
        assert cfg['weights']==sha(weight) and read(W17/'prepared.json')['export']==sha(E17/'SHA256SUMS')
        m=self.m=backbone(device)
        self.head=Readout(m.model,cfg['depth']).to(device)
        apply_weights(m,self.head,weight)
        assert count((m,self.head))==(cfg['total'],1)
        self.tools=m.tools
    @torch.inference_mode()
    def raw(self,req):
        if not req:return []
        old,packs=get_base(self.m,req)
        return proposals(self.m,self.head,old,packs,dict(main=MODES['main']))[0]['main']
    def result(self,text,tools=None,menus=None):
        return self.raw([dict(text=text,tools=tools if tools is not None else self.tools,menus=menus)])[0]
    def __call__(self,text,tools=None):return self.result(text,tools)['call']
