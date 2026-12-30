"""Observe the unmodified model at three stages in the scheduling probe.

The two wrappers return the original objects. The isolated field checks are
offline diagnoses of cached outputs. They are never used to build a proposal.
"""
from pathlib import Path
import sys, json
sys.path.insert(0,str(Path(__file__).resolve().parent))
from test_ten_fields import k, tasks, fields
from unittest.mock import patch
import typed_model

def run():
    model=k.engine_for()
    read,decode=k.one33,typed_model.decode_typed
    records=[]
    views=[]
    cache=[]
    def watch(*args,**kwargs):
        result=read(*args,**kwargs)
        row=result[0][0]
        name=args[1][0]['tools'][row['selected']]['name'] if row['selected'] is not None else None
        views.append((name,row['call'] is not None,row['intent']))
        return result
    def capture(p,span,cls):
        result=decode(p,span,cls)
        cache.append((p,span,cls,result is not None))
        return result
    for i,style,text,catalog,target,expected in tasks():
        views.clear()
        cache.clear()
        with patch.object(k,'one33',watch), patch.object(typed_model,'decode_typed',capture):
            q=k.compare(model,text,catalog)
        assert not q['executed'] and len(views)==3
        first=views[0]
        match=first[0]==target['name']
        missing=[]
        wrong=[]
        if cache:
            p,sp,cl,_=cache[0]
            assert p[6]['name']==first[0]
            for j,name in enumerate(p[3]):
                single=list(p)
                single[3]=[name]
                single[4]=[p[4][j]]
                single[6]=dict(p[6],parameters=dict(p[6]['parameters'],required=[name]))
                item=decode(single,[sp[j]],[cl[j]])
                if item is None:
                    missing.append(name)
                elif item['arguments'][name]!=expected[name]:
                    wrong.append(name)
        records.append(dict(index=i,size=len(catalog),style=style,route_correct=match,
                            first_call=first[1],first_intent=first[2],any_view=any(v[1] for v in views),
                            typed_reads=len(cache),typed_calls=sum(v[3] for v in cache),
                            missing_or_invalid=missing,wrong_value=wrong,final_call=bool(q['proposal']),
                            filter_status=q['filter_status'],error=q['error']))
    summary=[]
    for style in ('explicit','paraphrase'):
        for size in (1,512):
            rows=[r for r in records if r['size']==size and r['style']==style]
            summary.append(dict(style=style,size=size,n=len(rows),
                                **{key:sum(r[key] for r in rows) for key in ('route_correct','any_view','typed_reads','typed_calls','final_call')},
                                rejected_fields={key:sum(key in r['missing_or_invalid'] for r in rows) for key in fields}))
    print(json.dumps(dict(summary=summary,records=records)))
    return 2 if any(q['error'] for q in records) else 0
if __name__=='__main__':
    raise SystemExit(run())
