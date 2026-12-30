"""Evaluation only. No imports from the training generator. Text and labels are stored separately."""
import random,itertools,json,copy
from scheduling36 import tasks
from withdraw36 import examples
from collections import Counter
import math
def flip(text,style,yes):
    a,b=('weekend allowed true','weekend allowed false') if style=='explicit' else ('A weekend would be fine.','Weekdays only.')
    if not yes:a,b=b,a
    assert text.count(a)==1
    return text.replace(a,b)
def schedule():
    for i,style,text,ts,t,a in tasks():
        size=len(ts)
        for j in (0,1):
            b=dict(a)
            if j:b['weekend_allowed']=not b['weekend_allowed']
            v=flip(text,style,a['weekend_allowed']) if j else text
            yield row('known',style,i,size,v,ts,t,b,'weekend_allowed',original=not j)
def row(split,style,i,size,text,ts,t,args,f,**kw):
    return dict(split=split,style=style,group=i,size=size,text=text,tools=ts,target=t['name'],answer=None if args is None else dict(name=t['name'],arguments=args),field=f,**kw)

# The concepts, schema names, surface contrasts and service families below are held out of training.
SPECS=[
 ('digitize','a manuscript','handwritten_notes','handwritten notes','Include the marginalia','Leave out the marginalia'),
 ('package','a specimen','fragile_label','a fragile label','Mark it as fragile','Do not mark it as fragile'),
 ('publish','a newsletter','author_credit','author credit','Show the author byline','Leave the byline off'),
 ('register','a bicycle','theft_cover','theft cover','Cover it for theft','No cover for theft'),
 ('rent','a kayak','life_vest','a life vest','A life jacket is wanted','I have my own life jacket, leave yours out'),
 ('reserve','a cabin','linen_service','linen service','Provide bedding','I will bring my own bedding'),
 ('print','a catalogue','color_proof','a color proof','Send me a colour proof','Skip the colour proof'),
 ('ship','a poster','rigid_tube','a rigid tube','Roll it into a hard tube','No hard tube'),
]
LOCATIONS=['Bath','Dover','Reading','Truro','Derby','Exeter','Lincoln','Norwich']
UNITS=['silver','jade','mist','ocean','slate','ruby','coral','indigo']
EXTRA=['client','quantity','fee','district','date','window','remark','weight','second_copy','code']
def card(si,c,u):
    act,obj,key,label,_,_=SPECS[si]
    extra=EXTRA[:[1,2,4,5,6,7,8,10][si]]
    props={'ticket':dict(type='string',description='Ticket code.'),key:dict(type='boolean',description='Whether to include '+label+'.')}
    for k in extra:props[k]={'type':{'quantity':'integer','fee':'number','weight':'number','second_copy':'boolean'}.get(k,'string')}
    return dict(name=f'{c}_{u}_{act}_{obj.split()[-1]}'.lower(),description=f'{act.capitalize()} {obj} at the {u} desk in {c}.',
                parameters=dict(type='object',properties=props,required=list(props)))
def fresh():
    r=random.Random(437919)
    pool={(si,c,u):card(si,c,u) for si,c,u in itertools.product(range(8),LOCATIONS,UNITS)}
    for si,(act,obj,key,label,yes,no) in enumerate(SPECS):
        for j in range(8):
            c=r.choice(LOCATIONS);u=r.choice(UNITS)
            t=pool[si,c,u]
            vals=dict(ticket='YZ'+str(r.randint(11100,99999)),client=r.choice(['Mara Snow','Wendy Hall','Kari Blake','Sami Tan']),
                quantity=r.randint(2,18),fee=r.randint(60,300)+.35,district=r.choice(['Brookfield','Ashford','Lynwood']),
                date=f'2029-06-{r.randint(1,28):02d}',window=f'{r.randint(8,19):02d}:25',remark=r.choice(['Keep indoors','Meet at gate','See the janitor','Avoid stairs']),
                weight=r.randint(1,50)+.75,second_copy=r.choice([False,True]),code='HQ'+str(r.randint(20,99)))
            args={k:vals[k] for k in t['parameters']['properties'] if k!=key}
            prefix=f'{act.capitalize()} {obj} at the {u} desk in {c}. '
            clauses=[f'{k.replace("_"," ")} {str(v).lower() if type(v)==bool else v}' for k,v in args.items()]
            r.shuffle(clauses)
            ix=r.randrange(len(clauses)+1)
            menu=list(pool.values());r.shuffle(menu)
            for style in ('direct','natural'):
                for truth in (True,False):
                    clause=key.replace('_',' ')+' '+str(truth).lower() if style=='direct' else yes if truth else no
                    text=prefix+', '.join(clauses[:ix]+[clause]+clauses[ix:])+'.'
                    for size in ([1,512] if j<2 else [1]):
                        yield row('fresh',style,si*8+j,size,text,[t] if size==1 else menu,t,dict(args,**{key:truth}),key)
            incomplete=prefix+', '.join(v for v in clauses if not v.startswith('ticket '))+'. '+yes+'.'
            cancel=prefix+', '.join(clauses)+'. '+no+'. Please disregard this entire instruction.'
            for style,text in [('incomplete',incomplete),('cancel',cancel)]:
                yield row('negative',style,si*8+j,1,text,[t],t,None,key)
def single():
    r=random.Random(36088)
    for i,(act,obj,key,label,yes,no) in enumerate(SPECS):
        for j in range(8):
            other=SPECS[(i+3)%8][2]
            props={key:{'type':'boolean'}}
            if j>=4:props[other]=dict(type='boolean')
            t=dict(name=act+'_'+obj.split()[-1],description=act.capitalize()+' '+obj+'.',
                   parameters=dict(type='object',properties=props,required=list(props)))
            distractor=r.choice([True,False])
            for style in ('direct','natural'):
                for v in (True,False):
                    base=key.replace('_',' ')+' '+str(v).lower() if style=='direct' else yes if v else no
                    args={key:v}
                    if j>=4:
                        args[other]=distractor
                        side=other.replace('_',' ')+' '+str(distractor).lower()
                        base=base+', '+side if j%2 else side+', '+base
                    txt=['Please ','Can you ','I need you to ','Go ahead and '][j%4]+act+' '+obj+'. '+base+'.'
                    yield row('double' if j>=4 else 'single',style,i*8+j,1,txt,[t],t,args,key)
def withdrawals():
    for i,(ts,name,tag,text,want) in enumerate(examples()):
        yield dict(split='withdraw',style=tag,group=i//8,size=12,text=text,tools=ts,target=name,answer=want,field='')
def records():
    return [*schedule(),*fresh(),*single(),*withdrawals()]
def same(a,b):
    if type(a)==type(b)==dict:return a.keys()==b.keys() and all(same(a[k],b[k]) for k in a)
    if type(a)==type(b)==list:return len(a)==len(b) and all(same(i,j) for i,j in zip(a,b))
    if type(a)==bool or type(b)==bool:return a is b
    return a==b
def assess(r,p):
    c=p['call'];a=r['answer'];key=r['field']
    got=c['arguments'].get(key) if c and key else None
    y=a['arguments'].get(key) if a and key else None
    return dict(split=r['split'],style=r['style'],group=r['group'],size=r['size'],original=r.get('original'),positive=a is not None,
                expected=y,got=got,called=bool(c),routed=p['selected'] is not None and r['tools'][p['selected']]['name']==r['target'],
                wrong_bool=type(y)==type(got)==bool and got!=y,correct_bool=type(y)==type(got)==bool and got==y,
                error=p.get('error') or '',exact=bool(not p.get('error') and same(a,c)))
def summary(rows):
    groups={}
    for q in rows:
        key=(q['split'],q['size'],q['style'])
        groups.setdefault(key,[]).append(q)
    result=[]
    for (part,size,style),rs in groups.items():
        d=dict(split=part,size=size,style=style,n=len(rs),**{f:sum(bool(x[f]) for x in rs) for f in ('routed','called','exact','error','wrong_bool','correct_bool')})
        if all(r['expected'] is not None for r in rs):
            paired={}
            for q in rs:paired.setdefault(q['group'],[]).append(q)
            assert all(len(q)==2 and {t['expected'] for t in q}=={True,False} for q in paired.values())
            d.update(pairs=len(paired),both=sum(all(t['exact'] for t in q) for q in paired.values()),
                     false=sum(x['exact'] for x in rs if not x['expected']),true=sum(x['exact'] for x in rs if x['expected']))
        result.append(d)
    return result
