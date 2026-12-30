"""Boundary checks against the actual Mac package, on synthetic data only."""
from pathlib import Path
import sys
sys.path.insert(0,str(Path(__file__).resolve().parent))
from kmini import *
import bank181,read192
from schema261 import compatible,sc,decode15
from time import perf_counter
def wrap(schema):
    return dict(type='object',properties={'order':schema},required=['order'])
def cases():
    menu=['color'+str(i) for i in range(64)]
    for n in (16,17,32,64):
        for d in (0,2):
            spec=dict(type='object',properties={'color':dict(type='string',enum=menu[:n])},required=['color'])
            args={'color':menu[n-1]}
            for j in range(d):spec=wrap(spec);args={'order':args}
            yield 'menu_'+str(n)+'_depth_'+str(d),'Set the order color to '+menu[n-1]+'.',dict(name='set_color',description='Set the order color.',parameters=spec),args
    yield 'deep','Set the depth to 42.',dict(name='set_depth',description='Set the depth.',parameters=wrap(wrap(dict(type='object',properties={'depth':{'type':'integer'}},required=['depth'])))),dict(order=dict(order=dict(depth=42)))
    yield 'array','Record blue and red in this order.',dict(name='record',description='Record the colors in order.',parameters=dict(type='object',properties={'colors':dict(type='array',items=dict(type='string',enum=['blue','red','green']))},required=['colors'])),dict(colors=['blue','red'])

def run():
    model=engine_for()
    original=model.tools
    menu=original
    log=[]
    ref=(sc.inputs,decode15.assemble,model.reader.codec,read192.expand192,bank181.extract)
    def trial(label,text,expected='unscored'):
        start=perf_counter()
        v=compare(model,text,menu)
        ms=round(1000*(perf_counter()-start),2)
        assert not v['executed'] and 'review_required' not in v and not v['error'], (label,v)
        assert ref==(sc.inputs,decode15.assemble,model.reader.codec,read192.expand192,bank181.extract)
        q=v['proposal']
        if q:
            t=next(t for t in menu if t['name']==q['name'])
            assert compatible(q['arguments'],t['parameters'])
        exact=None if expected=='unscored' else (not v['error'] and q==expected)
        log.append(dict(name=label,ms=ms,exact=exact,**v))
        return q
    def expect_failure(f):
        try:f()
        except ValueError:return
        raise AssertionError('Expected validation failure')
    req='Calculate the volume of a cylinder with radius 7.5 and height 31.'
    expected=dict(name='calculate_volume',arguments=dict(height=31,radius=7.5))
    assert trial('volume',req,expected)==expected
    assert model(req)==expected
    for name,text,t,args in cases():
        menu=[t]
        trial(name,text,dict(name=t['name'],arguments=args))
    menu=original
    trial('quote','Convert 35.5 USD to EUR.',dict(name='lookup_rates',arguments=dict(amount=35.5,from_currency='USD',to_currency='EUR')))
    trial('message','Send a message to Taylor saying I will be late.')
    trial('cancel',req+' Actually, cancel that request.',None)
    trial('negative','I am writing a poem about the moon.',None)
    trial('max_length',' '.join(['hello']*1024))
    assert log[-1]['tokens']==1024
    expect_failure(lambda:compare(model,' '.join(['hello']*1025)))
    expect_failure(lambda:compare(model,''))
    expect_failure(lambda:engine_for([]))
    expect_failure(lambda:engine_for([original[0]]*2))
    pool=[dict(name='archive_'+str(i),description='Archive a note in collection '+str(i)+'.',
               parameters={'type':'object','properties':{'note':{'type':'string'}},'required':['note']}) for i in range(511)]
    catalog=pool+[next(t for t in original if t['name']=='calculate_volume')]
    expect_failure(lambda:engine_for(catalog+[original[0]]))
    menu=catalog
    trial('catalog_512',req,expected)
    menu=original
    assert trial('repeat',req,expected)==expected
    required={'volume','cancel','negative','quote','deep','array','repeat','catalog_512'}
    required.update('menu_'+str(n)+'_depth_'+str(d) for n in (16,17,32) for d in (0,2))
    hits={q['name'] for q in log if q['exact'] is True}
    if not required<=hits:
        raise AssertionError('Regression in '+', '.join(sorted(required-hits)))
    from unittest.mock import patch
    import kmini
    import auto_math
    with patch.object(kmini,'encode34',side_effect=sc.Invalid('test pack')):
        skipped=compare(model,req)
        assert skipped['proposal']==expected and skipped['filter_status']=='skipped'
        assert auto_math.run(model,req)['executed'] is False
    assert compare(model,req)['filter_status']=='passed'
    for field in [dict(type='integer',minimum=1),dict(type='array',minItems=2,items=dict(type='string')),
                  dict(type='array',items=dict(type='integer',maximum=3)),wrap(dict(type='string',pattern='x'))]:
        expect_failure(lambda:kmini.normalize_catalog([dict(name='test',parameters=wrap(field))]))
    assert len(log)==18
    print(json.dumps(dict(records=log,limits=True,restored=True,architecture=count((model.nets,model.selector,model.choice,model.reader34,model.permission35,model.switch,model.binary)),
        storage=model.m.config['storage'],schema_cases=sum(r['exact'] for r in log[1:11])),allow_nan=False))

if __name__=='__main__':run()
