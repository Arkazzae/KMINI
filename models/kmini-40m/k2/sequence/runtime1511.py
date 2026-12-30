"""One ranked function, learned list edits and optional typed structure restoration."""
from model1511 import *
from runtime14 import normalized,with_options
from lists1511 import constraints
class Cards:
    """Retain the original winning schema on errors without changing retrieval."""
    def __init__(self,reader):
        self.parent=reader
        for key in ('model','threshold','tok','device','codec','classify'):
            setattr(self,key,getattr(reader,key))
    def raw(self,req,bs=112):
        raw=self.parent.raw(req,bs)
        for item,source in zip(raw,req,strict=True):
            if item['branch']=='general' and item['error']=='unsupported_input' and item['selected'] is not None:
                item['_card']=with_options(normalized(source['tools'][item['selected']]),source.get('menus'))
        return raw
def projected(reader,raw):
    pairs=[];orders=[];info={}
    for i,item in enumerate(raw):
        if '_card' not in item:continue
        try:
            t,metadata=project(item['_card'])
            p=reader.codec.pack(item['_p'][6],t)
        except (ValueError,TypeError,KeyError,AttributeError,IndexError,OverflowError):continue
        pairs.append((len(orders),item['selected'],p,''))
        orders.append(i);info[i]=metadata
    aug=[None]*len(pairs)
    if pairs:
        with torch.inference_mode():reader.parent._pairs(pairs,aug,112)
    for i,r in zip(orders,aug,strict=True):
        assert r['selected']==raw[i]['selected']
        r['rank']=raw[i]['rank']
    return aug,orders,info
class Edits:
    def __init__(self,reader,prior,raw,observe=True):
        self.reader=reader;self.observe=observe
        c=prior.config
        baseline=prior.table(raw,observe)
        self.old=baseline.predict(c)
        self.first=baseline.ctx.t.first
        self.entries=[]
        def collect(raw,idx,board,infos,was_rejected):
            ids=board.picks(c)
            earlier=board.predict(c) if was_rejected else self.old
            for m,(x,i,p,o) in enumerate(zip(raw,idx,board.ctx.t.plans,earlier,strict=True)):
                if p is None:continue
                k,tool,fields=p
                if not any(t.startswith('array:') for path,t,*_ in x['_p'][8]):continue
                try:specs=infos[i] if was_rejected else project(tool)[1]
                except (TypeError,AttributeError,ValueError,KeyError):continue
                opts=[];js=[]
                for j,(path,_,required) in enumerate(fields):
                    val=board.options[k+j][ids[k+j]]
                    opts.append((path,val,1.,required))
                    if path in specs:js.append((j,specs[path]))
                if not js:continue
                # Disallow recovery of unrelated abstentions. A missing required array can be corrected.
                if o['call'] is None and not was_rejected and not any(opts[j][3] and opts[j][1] is None for j,_ in js):continue
                self.entries.append((i,x['_p'],js,tool,opts,o,was_rejected))
        collect(raw,range(len(raw)),baseline,{},False)
        aug,idx,specs=projected(reader,raw)
        if aug:collect(aug,idx,prior.table(aug,observe),specs,True)
        self.entries.sort(key=lambda t:len(t[1][0]))
        self.z=None
    @torch.inference_mode()
    def score(self,net,feedback=None):
        dev=next(net.parameters()).device
        self.z=[]
        observation=self.observe if feedback is None else feedback
        n=0
        while n<len(self.entries):
            end=n+1
            while end<len(self.entries) and end-n<80 and (end+1-n)*len(self.entries[end][1][0])**2<5200000:end+=1
            block=self.entries[n:end]
            items=[(p,[(j,m[1]) for j,m in js]) for i,p,js,*rest in block]
            b=encode_lists(self.reader.model,items,dev)
            z,cls=net(*b,torch.full((len(items),),float(observation),device=dev))
            z=z.cpu().numpy();cls=cls.cpu().numpy()
            assert np.isfinite(z).all() and np.isfinite(cls).all()
            self.z.extend(zip(z,cls,strict=True));n=end
    def predict(self,c):
        out=self.old.copy()
        for (i,p,js,tool,base,o,restored),(logits,flags) in zip(self.entries,self.z,strict=True):
            if o['score']<c['threshold']:
                out[i]=dict(o,call=None);continue
            updated=base.copy();cache={}
            for k,(j,meta) in enumerate(js):
                path,old,b,req=base[j]
                try:
                    v=decode_list(p,meta,logits[k],flags[k],c['margin'],c['present'],cache)
                    if c['fallback'] and v is None and req and old is not None and constraints(old,meta[-1]):v=old
                except (TypeError,OverflowError,ValueError,IndexError):
                    v=None
                updated[j]=path,v,b,req
            val=assemble(tool,updated,0.,False)
            out[i]=dict(o,call=val)
        return out
class System1511:
    def __init__(self,prior,net,config):
        self.prior=prior;self.net=net;self.config=config
        self.model=prior.model;self.reader=Cards(prior.reader);self.tools=prior.tools
    def table(self,raw,observe=True):
        t=Edits(self.reader,self.prior,raw,observe)
        t.score(self.net)
        return t
    def paired(self,raw,observe=True):
        t=self.table(raw,observe)
        return t.first,t.old,t.predict(self.config)
    def raw(self,rows,observe=True):
        return self.paired(self.reader.raw(rows),observe)[-1]
    def result(self,text,tools=None,menus=None):
        return self.raw([dict(text=text,tools=tools if tools is not None else self.tools,menus=menus)])[0]
    def __call__(self,text,tools=None):return self.result(text,tools)['call']
