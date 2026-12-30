"""Shared release and study code. Runs on the device of the backbone."""
import torch
import numpy as np
from policy36 import Switch,features
from safetensors.torch import load_file

def load36(path,seed,device):
    models=[]
    for cls,name in [(Switch,'switch')]:
        net=cls()
        net.load_state_dict(load_file(str(path/f'{name}-{seed}.safetensors')))
        models.append(net.to(device).eval().requires_grad_(False))
    return models

@torch.inference_mode()
def shortlist(reader,text,cards,k=16):
    if len(cards)<=k:return list(range(len(cards)))
    from typed_model import queries
    tok=reader.tok
    # Retrieval uses only the typed reader's full, learned ranking. The general
    # reader still sees the complete request when it resolves the shortlist.
    q=tok.t.encode(text,add_special_tokens=False)
    query=([2]+q.ids[:180]+[3],None)
    net=reader.model.base
    ids=queries([query],reader.device)
    names=tok.names(cards,reader.device)
    scores=net.route(ids,names)[0][0]
    assert len(scores)==len(cards) and torch.isfinite(scores).all()
    return sorted(scores.argsort(descending=True,stable=True)[:k].tolist())

@torch.inference_mode()
def switch_policy(reader,net,requests,cut):
    if not requests:return []
    values=reader.classify([r['tools'] for r in requests])
    ix=[i for i,v in enumerate(values) if v>0]
    out=[False]*len(requests)
    if ix:
        v=torch.tensor(np.array([features(requests[j]['text'],requests[j]['tools']) for j in ix]),device=reader.device,dtype=torch.float32)
        probs=net(v).sigmoid()
        if not torch.isfinite(probs).all():raise ValueError('invalid route probability')
        for i,b in zip(ix,(probs>=cut).tolist(),strict=True):out[i]=b
    return out

