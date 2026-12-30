"""Private v11 paths and small integrity helpers. No benchmark or model imports."""
from pathlib import Path
import math,random,hashlib,time,os,sys,json
from collections import Counter,defaultdict
import numpy as np
P=Path(__file__).resolve().parent
K=P.parent
D=(Path(__file__).resolve().parents[2]/'offline')
W=D/'runs/intent-v11'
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
def lines11(p):
    with open(p,encoding='utf-8') as fp:
        for x in fp:yield json.loads(x)
def dump11(p,items):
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


V10=D/'runs/dynamic-v10'
def parent(s):
    assert s in SEEDS
    return V10/f'seed-{s}/expanded/net.safetensors'
def source(s):
    p=parent(s)
    c=read(V10/'choice.json')
    assert c['winner']=='expanded'
    assert sha(p.parent/'meta.json')==c['checkpoints'][f'seed-{s}/expanded']
    assert read(p.parent/'meta.json')['weights']==sha(p)
    assert sha(K/'enc/model.py')==read(V10/'audit.json')['encoding']
    assert sha(V10/'offline/tokenizer.json')==sha(ROOT/'tokenizer.json')
    for f in ('model10.py','base10.py','metrics10.py'):
        assert sha(P/f)==sha(K/'dynamic'/f)
    return sha(p)
