"""Measure candidate survival separately from full call success on paired reversals."""
import sys,json
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parent))
import kmini as k
from probes36 import schedule
from runtime36 import shortlist,switch_policy

@k.torch.inference_mode()
def run():
    model=k.engine_for()
    reader=model.reader.parent.parent
    data=[q for q in schedule() if q['size']==512]
    rows=[]
    for q in data:
        cards=k.normalize_catalog(q['tools'])
        i=next(i for i,t in enumerate(cards) if t['name']==q['target'])
        req=dict(text=q['text'],tools=cards)
        active=switch_policy(reader,model.switch,[req],model.cfg['reader_cut'])[0]
        retain={str(n):i in shortlist(reader,q['text'],cards,n) for n in (16,32,64,512)}
        assert list(retain.values())==sorted(retain.values())
        rows.append(dict(style=q['style'],group=q['group'],expected=q['answer']['arguments'][q['field']],
                         original=q['original'],switched=active,target_kept=retain))
    summary=[]
    for style in ('explicit','paraphrase'):
        sub=[q for q in rows if q['style']==style]
        summary.append(dict(style=style,n=len(sub),switched=sum(q['switched'] for q in sub),
            kept={str(n):sum(q['target_kept'][str(n)] for q in sub) for n in (16,32,64,512)}))
    print(json.dumps(dict(build=model.cfg['model'],summary=summary,rows=rows)))
if __name__=='__main__':run()
