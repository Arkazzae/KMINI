"""Inputs of the single-encoder recurrent reader. No teacher or reference calls here."""
import sys,math,torch,numpy as np
from pathlib import Path
from collections import defaultdict
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'paired'))
from views1514 import value_at,assemble
from schema14 import inputs,valid,as_json,parse_span,KINDS
OPTIONS=16
WINDOWS=24
HIDDEN=384
def student_views(t,c):
    bank=defaultdict(list)
    for k,(i,j,p,values) in enumerate(t.items):
        v=t.net_scores[:,k,:len(values)]
        s=(v[:,:,0]*(1.-c['mix'])+c['mix']*v[:,:,1]+c['prior_scale']*t.prior[k,:len(values)][None,:])
        s[:,0]+=c['keep']
        bank[i].append([j,[[x[0],float(x[1]),float(x[2]),bool(x[3]),bool(x[4])] for x in values],s.tolist()])
    return bank

def rows14(parent,requests):
    raw=parent.reader.raw(requests)
    t=parent.table(raw)
    base=t.predict(parent.config)
    alts=student_views(t,parent.config)
    units=[]
    for i,x in enumerate(base):
        valid=bool(x['call'] and x.get('intent')=='call' and not x['error'])
        units.append(dict(eligible=valid,first=t.first[i]['call'],twelve=t.old[i]['call'],draft=x['call'],pool=alts[i]))
    return raw,base,units,t.first,t.old
def plan(p,u):
    if not u['eligible'] or not p or not p[8] or u['draft']['name']!=p[7]['name']:return
    opts=[(path,value_at(u['draft'],path),1.,req) for path,ty,req,en,d in p[8]]
    if as_json(assemble(p[7],opts,0.,False))==as_json(u['draft']):return opts
def scalar(v):
    return v if isinstance(v,str) else as_json(v)
def valid16(v,t,req,en):
    if v is None:return not req
    if t.startswith('array:'):return type(v)==list and all(valid(i,t[6:]) for i in v)
    return valid(v,t) and (not en or v in en)
def whole(s,left,right):
    return int(left<right and (left==0 or not (s[left-1].isalnum() and s[left].isalnum()))
               and (right==len(s) or not (s[right-1].isalnum() and s[right].isalnum())))
def match_span(p,v,z,spans=()):
    token=scalar(v);s=p[6]
    if v is None or not token:return 0,0,0,0
    matches={};pos=0
    def add(a,b,flag,aligned):
        matches[a,b]=max(matches.get((a,b),(-1,)),(flag,aligned,float(z[0,a]+z[1,b]),-a,-b))
    for a,b in spans:add(a,b,whole(s,p[5][a][0],p[5][b][1]),1)
    while True:
        at=s.find(token,pos)
        if at<0:break
        end=at+len(token);pos=at+1
        ids=[k for k,(a,b) in enumerate(p[5]) if a<end and b>at]
        if ids:
            a,b=ids[0],ids[-1]
            add(a,b,whole(s,at,end),int(p[5][a][0]==at and p[5][b][1]==end))
    if not matches:return 0,0,0,0
    a,b=max(matches,key=matches.get)
    return a,b,len(matches),matches[a,b][0]
def memory(h,n,ctx,attend):
    # Small requests preserve every token. Long ones use contiguous pooled regions.
    length=n-1
    assert length>0
    if length<=WINDOWS:ctx[:length]=h[1:n];attend[:length]=True
    else:
        edge=np.arange(WINDOWS+1,dtype=np.int32)*length//WINDOWS+1
        ctx[:]=np.add.reduceat(h[:n].astype(np.float32),edge[:-1],axis=0)/np.diff(edge)[:,None]
        attend[:]=True
def semantic(model,packs):
    # Reuse the frozen v14 encoder. Project the span logits from this same hidden state.
    dev=next(model.parameters()).device
    ids,pos,lens,tags,en=[torch.as_tensor(x,device=dev) for x in inputs(packs)]
    h=model.hidden(ids);f=h.gather(1,pos[:,:,None].expand(-1,-1,HIDDEN))
    b,n=ids.shape
    q=model.field(f).view(b,-1,2,96).transpose(1,2)
    k=model.word(h).view(b,n,2,96).permute(0,2,3,1)
    z=(q@k).transpose(1,2)/math.sqrt(96)
    allow=torch.zeros((b,pos.size(1),n),dtype=torch.bool,device=dev)
    allow.scatter_(-1,en,True);allow[:,:,0]=True
    ok=torch.arange(n,device=dev)[None,None,:]<lens[:,None,None]
    z=z.masked_fill(~torch.where(en[:,:,:1]>0,allow,ok)[:,:,None,:],-1.e5)
    return h.half().cpu().numpy(),z.log_softmax(-1).cpu().numpy(),model.boolean(f).log_softmax(-1).cpu().numpy()
def proposals(p,u,j,z,cl,ranked):
    path,t,req,en,_=p[8][j]
    incumbent=value_at(u['draft'],path)
    mandatory=req and (len(path)==1 or path[0] in (p[7]['parameters'].get('required') or []))
    if not valid16(incumbent,t,mandatory,en):return []
    locations=defaultdict(list)
    first,prev=[value_at(x,path) if x and x['name']==p[7]['name'] else None for x in (u['first'],u['twelve'])]
    vals={}
    def add(x):
        if len(vals)<OPTIONS and valid16(x,t,mandatory,en):vals.setdefault(as_json(x),x)
    add(incumbent);add(None);add(prev);add(first)
    options,scores=ranked.get(j,([],[]))
    metadata={}
    for k,item in enumerate(options):
        v,b,q,g,r=item
        add(v)
        metadata[as_json(v)]=[float(b),float(q),int(g),int(r),scores[0][k],scores[1][k]]
    if t=='boolean':
        add(True);add(False)
    elif en:
        for index in sorted(range(len(en)),key=lambda i:-z[0,p[4][j][i]]):add(en[index])
    elif not t.startswith('array:'):
        left,right=np.argsort(-z[:,1:p[2]],axis=-1,kind='stable')[:,:8]+1
        spans=[]
        for i,a in enumerate(left):
            for l,b in enumerate(right):
                if a>b:continue
                flag=whole(p[6],p[5][a][0],p[5][b][1])
                spans.append((i<4 and l<4,float(z[0,a]+z[1,b]),flag,int(a),int(b)))
        # Retain the old reader's first ten. Then admit additional spans using endpoint scores.
        for _,_,_,a,b in sorted(spans,reverse=True):
            if len(vals)>=10:break
            try:v=parse_span(p,t,a,b)
            except (ValueError,TypeError,OverflowError,IndexError):continue
            add(v);locations[as_json(v)].append((a,b))
        for _,_,_,a,b in sorted(spans,key=lambda x:(x[2],x[1]),reverse=True):
            if len(vals)>=OPTIONS:break
            try:v=parse_span(p,t,a,b)
            except (ValueError,TypeError,OverflowError,IndexError):continue
            add(v);locations[as_json(v)].append((a,b))
    if len(vals)<2:return []
    out=[]
    norm=max(1,p[2]-1)
    for k,(key,v) in enumerate(vals.items()):
        text=scalar(v);a,b,count,bounded=match_span(p,v,z,locations[key])
        norm_text=text.casefold();source=p[6].casefold()
        l,r=a,b
        if en and v is not None:l=r=p[4][j][en.index(v)]
        if t=='boolean':logu=logv=float(cl[0 if v is None else 1+int(v)])
        else:logu,logv=float(z[0,l]),float(z[1,r])
        score,qual,gen,pr,s1,s2=metadata.get(key,(-24.,0.,0.,0.,-24.,-24.))
        def clip(v):return max(-1.,min(1.,v/12.))
        side=[float(k==0),float(v is None),float(req),float(bool(en)),float(len(path)>1),
            float(as_json(first)==key),float(as_json(prev)==key),float(key in metadata),
            clip(score),clip(qual),float(gen),float(pr),clip(s1),clip(s2),clip(abs(s1-s2)),
            float(bool(a)),a/norm,b/norm,(b-a+1)/norm if a else 0.,min(count,4)/4.,
            float(norm_text in source),min(1.,len(text)/64.),float(text!=text.lower()),
            float(text.isdecimal()),clip(logu),clip(logv),clip(logu+logv),
            len(p[8])/20.,j/20.,float(bool(a and a==b)),float(bounded),float(mandatory)]
        side.extend(float(t==kind) for kind in KINDS)
        out.append((v,side,l,r))
    return out
SIDE=32+len(KINDS)
def options16(u,p,h,z,cl):
    ranked={j:(values,scores) for j,values,scores in u['pool']}
    for j in range(len(p[8])):
        opts=proposals(p,u,j,z[j],cl[j],ranked)
        if not opts:continue
        side=np.zeros((OPTIONS,SIDE),np.float32)
        word=np.zeros((OPTIONS,HIDDEN),np.float16)
        valid=np.zeros(OPTIONS,bool)
        vals=[]
        for k,(v,s,l,r) in enumerate(opts):
            vals.append(v);side[k]=s;valid[k]=True
            if l and r:word[k]=h[l:r+1].mean(0,dtype=np.float32)
        yield j,vals,side,word,h[p[1][j]],valid
@torch.inference_mode()
def encode16(model,packs,units):
    plans={};data={};keys=[];features=[];lookup=np.full((len(units),20),-1,np.int32)
    assert len(packs)==len(units)
    for i,(p,u) in enumerate(zip(packs,units,strict=True)):
        if not u['eligible']:continue
        opts=plan(p,u)
        if opts:plans[i]=(p,opts)
    ctx=np.zeros((len(units),WINDOWS,HIDDEN),np.float16)
    attend=np.zeros((len(units),WINDOWS),bool)
    ids=sorted(plans,key=lambda i:len(packs[i][0]))
    for off in range(0,len(ids),160):
        part=ids[off:off+160]
        h,z,c=semantic(model,[packs[i] for i in part])
        for r,i in enumerate(part):
            memory(h[r],packs[i][2],ctx[i],attend[i])
            for j,vals,side,word,field,mask in options16(units[i],packs[i],h[r],z[r],c[r]):
                lookup[i,j]=len(keys);data[i,j]=vals;keys.append((i,j))
                features.append((side,word,field,mask))
    arrays=dict(ctx=ctx,attend=attend)
    for l,(k,shape,tp) in enumerate([('x',(OPTIONS,SIDE),np.float32),('word',(OPTIONS,HIDDEN),np.float16),('field',(HIDDEN,),np.float16),('valid',(OPTIONS,),bool)]):
        arrays[k]=np.stack([v[l] for v in features]) if features else np.empty((0,*shape),tp)
        assert arrays[k].shape==(len(keys),*shape) and np.isfinite(arrays[k]).all()
    arrays['idx']=np.sort(np.where(lookup==-1,2**30,lookup),axis=1)
    arrays['idx'][arrays['idx']==2**30]=-1
    return arrays,plans,keys,data
