"""One card per request. Each task crosses schema width with each phrasing."""
from probes36 import row
import random
TASKS=[
 ('Frame a photograph','glass_front','glass front','Put glass over the picture','Leave the glass out'),
 ('Bind a thesis','gold_lettering','gold lettering','Emboss the title in gold','Avoid gold on the cover'),
 ('Wash a car','wax_finish','wax finish','Wax it at the end','Leave it unwaxed'),
 ('Tune a piano','pedal_check','pedal check','Check the pedals as well','Leave the pedals alone'),
 ('Bake a cake','sugar_glaze','sugar glaze','Glaze the top with sugar','Keep the top free of glaze'),
 ('Restore a clock','brass_polish','brass polish','Polish the brass parts','Leave the brass untouched'),
 ('Prepare a map','contour_lines','contour lines','Draw terrain contours','Leave elevation contours off the map'),
 ('Tailor a jacket','silk_lining','silk lining','Line it with silk','Leave it unlined')]
def new_cases():
    r=random.Random(582134)
    for i,(act,key,label,yes,no) in enumerate(TASKS):
        for j,n in enumerate([1,2,5,10]):
            t=dict(name=act.lower().replace(' ','_'),description=act+'.')
            for k in range(2):
                vals=dict(receipt=bool(k),order_id=f'UF{r.randint(2044,9555)}',copies=r.randint(2,9),price=r.randint(55,87)+.85,
                     customer=r.choice(['Mo Patel','Ram Roy','Ava Grey']),date=f'2031-02-{r.randint(1,28):02d}',
                     counter=r.choice(['West','North','East']),time=f'1{k}:35',notes=r.choice(['Box separately','Call on arrival']))
                args=dict(list(vals.items())[:n-1])
                props={key:dict(type='boolean',description='Whether to include the '+label+'.')}
                props.update({f:dict(type={bool:'boolean',int:'integer',str:'string',float:'number'}[type(v)]) for f,v in args.items()})
                tool=dict(t,parameters=dict(type='object',properties=props,required=list(props)))
                rest=[f.replace('_',' ')+' '+(str(v).lower() if type(v)==bool else str(v)) for f,v in args.items()]
                r.shuffle(rest)
                pos=r.randrange(len(rest)+1)
                for style,a,b in [('direct',label+' true',label+' false'),('negation','I would like the '+label,'I would not like the '+label),
                                  ('paraphrase',yes,no)]:
                    for truth in (True,False):
                        q=rest[:pos]+[a if truth else b]+rest[pos:]
                        text=(act+'. ' if not k else 'Please '+act.lower()+'. ')+', '.join(q)+'.'
                        yield row('new',style,8*i+2*j+k,1,text,[tool],tool,dict(args,**{key:truth}),key,width=n)
