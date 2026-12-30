from pathlib import Path
import sys
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'revise'))
from root15 import *
V=W
P=Path(__file__).resolve().parent
W=D/'runs/recast-v15-1'
def alive():
    if not __debug__ or (W/'STOP').exists():raise RuntimeError('Assertions required or stop requested')
def training():
    alive()
    if (W/'choice.json').exists():raise RuntimeError('Frozen decision')
def source():
    alive()
    c=read(V/'choice.json')
    assert c['source']==source15() and sha(V/'editor.safetensors')==c['weights']
    assert sha(V/'choice.json')=='3c006190ea933dc93e663f08efeb7c064fb58c7e34edba2d6f4412e7a01712eb'
    for k in ('dev','train'):assert sha(V/(k+'.jsonl'))==read(V/'data.json')[k]['sha']
    assert sha(V14/'guard.json')==read(V14/'reviewed.json')['files']['guard.json']
    return sha(V/'choice.json')
def seal(stage):
    f=W/(stage+'.sha256')
    for line in f.read_text().splitlines():
        h,q=line.split();assert sha(P/q)==h,q
    return sha(f)
