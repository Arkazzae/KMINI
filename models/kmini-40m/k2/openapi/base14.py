"""Private v14 paths and small integrity helpers. No benchmark or model imports."""
from pathlib import Path
import math,random,hashlib,time,os,sys,json
from collections import Counter,defaultdict
import numpy as np
P=Path(__file__).resolve().parent
K=P.parent
D=(Path(__file__).resolve().parents[2]/'offline')
W=D/'runs/openapi-v14'
ROOT=D/'runs/full-mlm/final'
SEEDS=(1,2,3)
def read(p):return json.loads(Path(p).read_text())
def canonical(v):return json.dumps(v,ensure_ascii=False,separators=(',',':'),sort_keys=True,allow_nan=False)
def sig(v):return hashlib.sha256(canonical(v).encode()).hexdigest()
def sha(p):
    with open(p,'rb') as f:return hashlib.file_digest(f,'sha256').hexdigest()
def write(p,v):
    p=Path(p)
    assert not p.exists()
    with p.with_suffix('.partial').open('x') as out:json.dump(v,out,indent=2,sort_keys=True,ensure_ascii=False,allow_nan=False)
    p.with_suffix('.partial').replace(p)
def lines14(p):
    with open(p,encoding='utf-8') as fp:
        for x in fp:yield json.loads(x)
def dump14(p,items):
    assert not p.exists()
    with p.open('x') as o:
        for q in items:o.write(json.dumps(q,ensure_ascii=False,allow_nan=False)+'\n')
def stop():
    if not __debug__ or (W/'STOP').exists():raise RuntimeError('Assertions required or stop requested')
def training():
    stop();assert not (W/'choice.json').exists() and not (W/'scores').exists()
def check_stage(k):
    for line in (W/(k+'.sha256')).read_text().splitlines():
        h,f=line.split();assert sha(P/f)==h,f
    return sha(W/(k+'.sha256'))
def gpu_lock():
    import fcntl,torch
    stop()
    assert os.environ.get('HIP_VISIBLE_DEVICES')=='1'
    assert all(k not in os.environ for k in ('ROCR_VISIBLE_DEVICES','CUDA_VISIBLE_DEVICES','GPU_DEVICE_ORDINAL'))
    lock=(D/'runs/posttrain-v1/.lock').open('a')
    fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
    if int(Path('/sys/class/drm/card1/device/mem_info_vram_used').read_text())>1024**3:raise RuntimeError('GPU 1 busy')
    assert torch.cuda.is_available() and torch.cuda.device_count()==1
    torch.set_num_threads(2)
    return lock





V13=D/'runs/described-v13'
TYPED=D/'runs/typed-v13-1/broader'
BASE=V13/'offline'
def source14():
    c=read(V13/'choice.json')
    assert c['export']==2 and c['winner']=='whole'
    assert sha(V13/'choice.json')==read(BASE/'export.json')['choice']
    h=read(TYPED/'typed.json')
    assert h['base']==sha(BASE/'net.safetensors') and h['weights']==sha(TYPED/'typed.safetensors')
    assert sha(ROOT/'tokenizer.json')==sha(BASE/'tokenizer.json') and sha(K/'enc/model.py')==read(V13/'audit.json')['encoding']
    assert read(TYPED/'results.json')['choice']==sha(TYPED/'choice.json') and read(TYPED/'choice.json')['meta']==h
    return dict(base=h['base'],adapter=h['weights'],tokenizer=sha(BASE/'tokenizer.json'),code=sha(K/'enc/model.py'))
