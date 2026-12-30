"""Fixed layout of the correction experiment. Prior generations remain read-only."""
from pathlib import Path
import sys
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'openapi'))
from base14 import *
import base14 as prior
V14=W
P=Path(__file__).resolve().parent
W=D/'runs/revise-v15'
def stop():
    if not __debug__ or (W/'STOP').exists():raise RuntimeError('Assertions required or stop requested')
def training():
    stop();assert not (W/'choice.json').exists()
def check_stage(k):
    for line in (W/(k+'.sha256')).read_text().splitlines():
        h,f=line.split();assert sha(P/f)==h,f
    return sha(W/(k+'.sha256'))
def source15():
    stop()
    c=read(V14/'choice.json');receipt=read(V14/'audit.json')
    assert c['source']==source14()
    assert c['weights']==sha(V14/'adapter.safetensors')
    assert receipt['files']['choice.json']==sha(V14/'choice.json') and c['seal']==prior.check_stage('tune14')
    assert sha(V14/'data.json')==receipt['files']['data.json']
    return dict(**c['source'],draft=c['weights'],cut=c['threshold'],choice=sha(V14/'choice.json'))
