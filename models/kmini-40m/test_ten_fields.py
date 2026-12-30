"""Synthetic scheduling stress test. Same required fields, 12 tasks, two phrasings and two catalog sizes."""
from pathlib import Path
import itertools
import json
import random
import sys
import time
sys.path.insert(0,str(Path(__file__).resolve().parent))
import kmini as k

sites = ['Bristol','Oxford','Leeds','York','Cardiff','Glasgow','London','Edinburgh']
assets = ['printer','projector','monitor','scanner','camera','router','laptop','speaker']
services = {
    'inspection':'check over', 'repair':'fix', 'collection':'pick up', 'delivery':'drop off',
    'cleaning':'clean', 'installation':'set up', 'removal':'take away', 'maintenance':'service',
}
fields = {
    'reference':dict(type='string',description='Customer reference code'),
    'contact':dict(type='string',description='Contact person'),
    'date':dict(type='string',description='Appointment date, YYYY-MM-DD'),
    'time':dict(type='string',description='Start time, HH:MM'),
    'units':dict(type='integer',description='Number of devices'),
    'hours':dict(type='number',description='Duration in hours'),
    'budget':dict(type='number',description='Maximum cost in pounds'),
    'priority':dict(type='string',enum=['low','normal','high']),
    'weekend_allowed':dict(type='boolean',description='Accept a weekend appointment if needed'),
    'note':dict(type='string',description='Additional access instructions'),
}
def tasks():
    rng = random.Random(35001)
    keys = list(itertools.product(sites,assets,services))
    schema = dict(type='object',properties=fields,required=list(fields))
    menu = {t:dict(name=f'{city.lower()}_{asset}_{job}',description=f'Schedule {asset} {job} in {city}.',
                   parameters=schema) for t in keys for city,asset,job in [t]}
    assert len(menu)==512 and len(fields)==10
    for i,t in enumerate(rng.sample(keys,12)):
        city,asset,job=t
        ref=f'BX{3587+97*i}'
        who='Sam Lee,Mira West,Jo Hill,Ivan Bell,Mei Yu,Nora Young,Anya Park,Omar Day,Jean Wood,Ray Shaw,Eva Stone,Ravi Roy'.split(',')[i]
        day=f'2027-03-{1+7*(i//5)+i%5:02d}'
        start=f'{8+(i*3)%10:02d}:30'
        n=2+(i*5)%7
        duration=1.5+(i%4)
        limit=120.75+17*i
        level=['low','normal','high'][i%3]
        weekend=bool(i%2)
        note=['Use side entrance','Call on arrival','Ask at reception','Ring twice'][i%4]
        expected=dict(reference=ref,contact=who,date=day,time=start,units=n,hours=duration,
                      budget=limit,priority=level,weekend_allowed=weekend,note=note)
        target=menu[t]
        large=list(menu.values())
        rng.shuffle(large)
        direct=(f'Schedule {asset} {job} in {city}. Reference {ref}, contact {who}, date {day}, time {start}, '
                f'units {n}, hours {duration}, budget {limit}, priority {level}, weekend allowed {str(weekend).lower()}, note "{note}".')
        varied=(f'Can you {services[job]} {n} {asset}s in {city} on {day} at {start} for {duration} hours? '
                f'Talk to {who} about {ref}. Spend at most {limit} pounds. Give it {level} priority. '
                +('A weekend would be fine.' if weekend else 'Weekdays only.')+f' Add the note "{note}".')
        for style,text in [('explicit',direct),('paraphrase',varied)]:
            for catalog in [[target],large]:
                yield i,style,text,catalog,target,expected

def run():
    model=k.engine_for()
    records=[]
    for i,style,text,catalog,target,expected in tasks():
        t=time.perf_counter()
        q=k.compare(model,text,catalog)
        assert not q['executed']
        call=q['proposal'] or {}
        routed=call.get('name')==target['name']
        args=call.get('arguments',{})
        good={f:bool(routed and f in args and args[f]==x) for f,x in expected.items()}
        records.append(dict(index=i,style=style,size=len(catalog),position=catalog.index(target),tokens=q['tokens'],
                            function=routed,exact=bool(routed and args==expected),fields=good,
                            filter_status=q['filter_status'],error=q['error'],ms=round(1000*(time.perf_counter()-t),1)))
    summary=[]
    for style in ('explicit','paraphrase'):
        for size in (1,512):
            rows=[r for r in records if r['size']==size and r['style']==style]
            assert len(rows)==12
            summary.append(dict(style=style,size=size,n=len(rows),right_function=sum(r['function'] for r in rows),
                                full_calls=sum(r['exact'] for r in rows),errors=sum(bool(r['error']) for r in rows),
                                correct_fields={f:sum(r['fields'][f] for r in rows) for f in fields}))
    print(json.dumps(dict(summary=summary,records=records)))
    return 2 if any(q['error'] for q in records) else 0
if __name__=='__main__':
    raise SystemExit(run())
