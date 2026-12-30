"""Small diagnostic of confusable catalogs. No API connection or external action."""
import itertools
import json
from pathlib import Path
import random
import sys
import time
sys.path.insert(0,str(Path(__file__).resolve().parent))
from kmini import engine_for, compare

def build():
    places=['west','north','south','east','lakeside','downtown','riverside','central']
    things=['parcel','order','ticket','booking','invoice','contract','subscription','shipment']
    actions=['locate','cancel','archive','duplicate','update','inspect','print','delete']
    rows=[]
    for site,kind,action in itertools.product(places,things,actions):
        rows.append(dict(name=f'{site}_{action}_{kind}',
                         description=f'{action.capitalize()} a {kind} at the {site} branch.',
                         parameters=dict(type='object',properties={'id':dict(type='string',description=f'The {kind} identifier.')},
                                         required=['id'])))
    assert len(rows)==len(set(t['name'] for t in rows))==512
    return rows

def run():
    model=engine_for()
    rng=random.Random(35001)
    tools=build()
    targets=rng.sample(tools,12)
    logs=[]
    for i,tool in enumerate(targets):
        site,action,kind=tool['name'].split('_')
        code='PT'+str(6407+i*19)
        text=f'{action.capitalize()} {kind} {code} at the {site} branch.'
        for size in (1,512):
            menu=[tool] if size==1 else list(tools)
            rng.shuffle(menu)
            start=time.perf_counter()
            result=compare(model,text,menu)
            assert result['executed'] is False
            call=result['proposal']
            logs.append(dict(index=i,size=size,position=menu.index(tool),function=bool(call and call['name']==tool['name']),
                             exact=call==dict(name=tool['name'],arguments={'id':code}),error=result['error'],
                             seconds=round(time.perf_counter()-start,3)))
    summary={}
    for size in (1,512):
        rows=[r for r in logs if r['size']==size]
        summary[size]=dict(n=len(rows),right_function=sum(r['function'] for r in rows),
                           full_calls=sum(r['exact'] for r in rows),errors=sum(bool(r['error']) for r in rows))
    print(json.dumps(dict(summary=summary,records=logs)))
    return 2 if any(r['error'] for r in logs) else 0

if __name__=='__main__':
    raise SystemExit(run())
