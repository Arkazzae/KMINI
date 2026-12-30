from pathlib import Path
import sys
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'recast'))
from base151 import *
import base151 as earlier
U=W;P=Path(__file__).resolve().parent
W=D/'runs/rerank-v15-2'
EX=D/'runs/fieldtests-15'
def alive():
    if not __debug__ or (W/'STOP').exists():raise RuntimeError('Assertions required or stop requested')
def training():
    alive()
    if (W/'choice.json').exists():raise RuntimeError('Frozen decision')
def source152():
    alive()
    assert earlier.source()==read(U/'choice.json')['parent']
    assert sha(U/'choice.json')=='9322a97d3be02b319b806856225754d1d4e24101e86b28eae5ba199e08e93dac'
    assert sha(U/'writer.safetensors')==read(U/'choice.json')['weights']
    assert sha(EX/'guard.json')==read(EX/'overlap.json')['guard']
    return dict(v15=sha(V/'choice.json'),v151=sha(U/'choice.json'),new_guard=sha(EX/'guard.json'))
def seal152(stage):
    f=W/(stage+'.sha256')
    for line in f.read_text().splitlines():
        h,q=line.split();assert sha(P/q)==h,q
    return sha(f)
