"""Replay selected reports on CPU. No API connection or dispatch."""
from pathlib import Path
import sys,time,json,math,statistics,random,argparse
sys.path.insert(0,str(Path(__file__).resolve().parent))
import kmini as k
from probes36 import schedule,records,summary,assess
def run():
    ap=argparse.ArgumentParser()
    ap.add_argument('--all',action='store_true',help='Run all development groups including heterogeneous 512-tool catalogs')
    ap.add_argument('--original',action='store_true',help='Disable the new heads for the control')
    ap.add_argument('--fast',action='store_true',help='Run only the first two pairs of direct requests')
    ap.add_argument('--new',action='store_true',help='Test 192 paired contrasts across eight other services')
    ap.add_argument('--switch-only',action='store_true',help='Use learned reader switch without Boolean changes')
    args=ap.parse_args()
    if args.new and (args.all or args.fast):ap.error('use --new separately')
    if args.original and args.switch_only:ap.error('choose one reference')
    model=k.engine_for()
    if args.original:model.reader_mode='original';model.recheck_bool=False
    if args.switch_only:model.recheck_bool=False
    from newprobe36 import new_cases
    data=list(new_cases()) if args.new else records() if args.all else list(schedule())
    if args.fast:data=[q for q in data if q['split']=='known' and q['style']=='explicit' and q['size']==1 and q['group']<2]
    rng=random.Random(36001);rng.shuffle(data)
    rows=[]
    for i,r in enumerate(data):
        t=time.perf_counter()
        tools=k.normalize_catalog(r['tools'])
        p=model.predict(r['text'],tools)
        dt=time.perf_counter()-t
        d=assess(r,p)
        rows.append(dict(**d,switched=p['switched'],candidates=p['candidates'],ms=round(1000*dt,2),
                         boolean=p['boolean'],filter_status=p['filter_status']))
        if i%12==11:print('completed',i+1,len(data),file=sys.stderr,flush=True)
    stats=[]
    for size in (1,512):
        v=sorted(x['ms'] for x in rows if x['size']==size and x['split']=='known' and x['original'])
        if v:stats.append(dict(size=size,median=statistics.median(v),p95=v[math.ceil(.95*len(v))-1]))
    print(json.dumps(dict(metrics=summary(rows),timing=stats,rows=rows)))
    return 2 if any(q['error'] for q in rows) else 0
if __name__=='__main__':raise SystemExit(run())
