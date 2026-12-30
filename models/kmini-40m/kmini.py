"""Shared UTF-8 argument writer over the frozen KMINI reader. Dry runs only."""
import os,sys,json,threading,hashlib
from pathlib import Path
from types import SimpleNamespace
root=Path(__file__).resolve().parent
sys.path.insert(0,str(root))
lock=threading.Lock()
def verify():
    if not __debug__:raise RuntimeError('Run without -O')
    for line in (root/'SHA256SUMS').read_text().splitlines():
        h,f=line.split('  ',1)
        if not (root/f).resolve().is_relative_to(root):raise ValueError('Unexpected path')
        with (root/f).open('rb') as stream:
            if hashlib.file_digest(stream,'sha256').hexdigest()!=h:raise ValueError('File mismatch '+f)
verify()
os.environ['KMINI17_BASE']=str(root)
os.environ['KMINI17_RUN']=str(root/'trial')
os.environ['HF_HUB_OFFLINE']='1'
os.environ['TOKENIZERS_PARALLELISM']='false'
os.environ['HIP_VISIBLE_DEVICES']=os.environ['CUDA_VISIBLE_DEVICES']=''
sys.path.insert(0,str(root/'k2/ground181'))
from chooser181 import Writer18, Writer, Joint, Bank181, Selector181, infer181
import numpy as np
from chooser181 import ordering,edits181
from reader171 import First,Bank,torch,count,load_file,read,sha
from offline1514 import Offline1514,normalized
from runtime166 import Router,Split,reroute,load_policy
torch.set_num_threads(2)
sys.path.insert(0,str(root/'k2/length221'))
sys.path.insert(0,str(root/'k2/schemas261'))
from inference import (Choice33, Reader34, Permit35, layers34, encode34, tensorize34, VIEWS,
                       permute33, one33, prob33, features33, apply33, choose331)
from schema261 import checked, flatten261, sc
import copy
from contextlib import nullcontext
from unittest.mock import patch
from runtime36 import load36,switch_policy,shortlist
from lens36 import load_local,local_correct
class Draft:
    def __init__(self,tools=None):
        if not __debug__:raise RuntimeError('Assertions required')
        cfg=read(root/'trial/config.json')
        for f,digest in cfg['files'].items():
            if sha(root/f)!=digest:raise ValueError('File mismatch '+f)
        if tools is not None:tools=[normalized(t) for t in tools]
        base=Offline1514(root,custom=tools)
        router=load_policy(Router,root/'trial/similar.safetensors','cpu')
        permission=load_policy(Split,root/'trial/diverse_split.safetensors','cpu')
        prior=reroute(base,router,cfg['route_cut'])
        self.m=SimpleNamespace(prior=prior,model=prior.model,reader=prior.reader,permission=permission,config=cfg)
        self.reader=prior.reader;self.tools=prior.tools
        self.writer=load_policy(Writer18,root/'trial/writer18.safetensors','cpu')
        self.adapter=load_policy(Writer,root/'trial/adapter.safetensors','cpu')
        self.ptr=load_policy(First,root/'trial/first.safetensors','cpu')
        self.rank=load_policy(Joint,root/'trial/gate.safetensors','cpu')
        self.selector=load_policy(Selector181,root/'trial/selector.safetensors','cpu')
        self.policy=cfg['policy']
        self.nets=(self.m,self.ptr,self.adapter,self.rank,self.writer)
        self.cfg = cfg
        self.choice = load_policy(Choice33, root/'trial/M33001.safetensors', 'cpu')
        teacher = self.m.prior.reader.model
        self.reader34 = load_policy(lambda:Reader34(teacher), root/'trial/J34001.safetensors', 'cpu')
        self.permission35 = load_policy(Permit35, root/'trial/T_35001.safetensors', 'cpu')
        self.layers = layers34(teacher)
        self.codec = sc.Codec(str(root/'offline/tokenizer.json'))
        self.models = (self.nets[:-1], (self.selector, None, self.policy), {'A':self.writer})
        self.switch=load36(root/'trial',cfg['seed'],'cpu')[0]
        self.binary=load_local(root/'trial',cfg['local_seed'],'cpu')
        self.reader_mode='learned'
        self.recheck_bool=True
        assert cfg['model']=='v36.1_36101' and cfg['neural']+6==cfg['total']==39996339
        assert count((self.nets,self.selector,self.choice,self.reader34,self.permission35,self.switch,self.binary))==(cfg['neural'],1)

    def __call__(self, text, tools=None):
        """Return {name, arguments} or None. Invalid inputs and runtime failures raise."""
        result = compare(self, text, tools)
        if result['error']:
            raise RuntimeError(result['error'])
        return result['proposal']

    def permit(self, pack):
        x = {k:torch.from_numpy(v) for k,v in tensorize34([pack]).items()}
        h = self.reader34.hidden(self.layers,x['ids'].long())
        keep = torch.arange(h.size(1))[None,:] < x['length'][:,None]
        weights = self.reader34.pool(h).transpose(1,2).masked_fill(~keep[:,None,:],-1.e5).softmax(-1)
        features = torch.cat([h[:,0],(weights@h).flatten(1)],dim=1)
        gate = self.reader34.gate
        mid = gate[:3](features)
        small = gate[3:6](mid)
        score = gate[6](small)
        avg = (h * keep.unsqueeze(-1)).sum(1) / keep.sum(1,keepdim=True)
        vector = torch.cat([h[:,0],avg,mid,small,score],-1)
        prob = self.permission35(vector).sigmoid()
        if not torch.isfinite(prob).all():
            raise ValueError('Non-finite score')
        return bool((prob>=self.cfg['cut']).item())

    @torch.inference_mode()
    def predict(self,text,tools):
        with lock:
            reader=self.reader.parent.parent
            req=[dict(text=text,tools=tools)]
            if self.reader_mode=='learned':
                use=switch_policy(reader,self.switch,req,self.cfg['reader_cut'])[0]
            elif self.reader_mode in ('original','forced','shortlist'):
                use=self.reader_mode!='original'
            else:
                raise ValueError('Unknown reader mode')
            ids=shortlist(reader,text,tools) if use and self.reader_mode!='forced' else list(range(len(tools)))
            active=[tools[i] for i in ids]
            request=[dict(text=text,tools=active)]
            context=patch.object(reader,'classify',lambda groups:[-1.0]*len(groups)) if use else nullcontext()
            with context:
                views, signals = [], []
                for name in VIEWS:
                    item = permute33(request,name)
                    pred, signal = one33(self.models,item)
                    views.append(pred)
                    signals.append(signal)
                data = features33(request,views,np.stack(signals,1))
                prob = prob33(self.choice,data)
                permitted = apply33(views,prob,self.cfg['permissions'])
                selected = apply33(views,prob,self.cfg['view'])
                result = choose331(permitted,selected)[0]
            if result['selected'] is not None:
                result=dict(result,selected=ids[result['selected']])
            condition = 'not_applicable'
            if result['call'] is not None:
                try:
                    pack = encode34(self.codec,text,tools[result['selected']])
                except sc.Invalid:
                    condition = 'skipped'
                else:
                    if self.permit(pack):
                        condition = 'passed'
                    else:
                        condition = 'withheld'
                        result = dict(result,call=None,intent='none')
            info=dict(eligible=0,changed=0,skipped=0)
            if self.recheck_bool:
                rows,info=local_correct(self.binary,self.codec,self.reader34,self.layers,encode34,tensorize34,req,[result],self.cfg['bool_cut'])
                result=rows[0]
            return dict(checked(req,[result])[0],filter_status=condition,switched=use,candidates=len(ids),boolean=info)


def validate_schema(s, path='parameters', depth=0):
    """Report unsupported constraints rather than discarding them at normalization."""
    if not isinstance(s,dict) or depth>6:
        raise ValueError(f'{path} is malformed or too deeply nested')
    if not isinstance(s.get('description',''),str):
        raise ValueError(f'{path}.description must be a string')
    kind=sc.clean_type(s.get('type','object' if depth==0 else ''))
    allowed={'type','description','default','title','examples','optional','$schema','$id','$comment'}
    if kind=='object':
        allowed.update(('properties','required','additionalProperties'))
        if 'additionalProperties' in s and type(s['additionalProperties']) is not bool:
            raise ValueError(f'{path}.additionalProperties must be a boolean')
        props = s.get('properties',{})
        required = s.get('required',[])
        if not isinstance(props,dict) or not isinstance(required,list) or not all(isinstance(k,str) and k in props for k in required):
            raise ValueError(f'{path} has invalid properties or required fields')
        for k,v in props.items():
            if not isinstance(k,str) or not k.strip():
                raise ValueError(f'{path} has an empty field name')
            validate_schema(v,path+'.'+k,depth+1)
    elif kind=='array':
        allowed.add('items')
        validate_schema(s.get('items'),path+'[]',depth+1)
    elif kind in ('integer','string','number'):
        allowed.add('enum')
    elif kind!='boolean':
        raise ValueError(f'{path} has an unsupported type')
    for key in s:
        if key not in allowed:
            raise ValueError(f'Unsupported schema keyword {path}.{key}')


def normalize_catalog(tools):
    if tools is None:
        tools = read(root/'examples.json')
    if isinstance(tools,dict):
        tools = tools.get('tools')
    if not isinstance(tools,list) or not 1<=len(tools)<=512:
        raise ValueError('Choose an array of 1 to 512 functions.')
    try:
        cleaned = []
        for record in copy.deepcopy(tools):
            t = record.get('function',record)
            validate_schema(t['parameters'],str(t.get('name','tool'))+'.parameters')
            tool = normalized(t)
            if not isinstance(tool['description'],str):
                raise ValueError('Expected a description string')
            flatten261(tool)
            cleaned.append(tool)
        if len({t['name'] for t in cleaned})!=len(cleaned):
            raise ValueError('Use unique function names')
        json.dumps(cleaned,allow_nan=False).encode('utf-8')
    except ValueError as exc:
        raise ValueError(f'Invalid catalog. {exc}') from exc
    except (AttributeError,KeyError,TypeError,RecursionError,OverflowError) as exc:
        raise ValueError('Invalid tool catalog. Check names, data types, required fields and enum limits.') from exc
    return cleaned

def engine_for(tools=None):
    return Draft(normalize_catalog(tools))

def compare(model,text,tools=None):
    if not isinstance(text,str) or not text.strip() or len(text)>65536:
        raise ValueError('Enter one request of up to 65,536 characters.')
    n = len(model.reader.codec.t.encode(text,add_special_tokens=False).ids)
    if not 1<=n<=1024:
        raise ValueError('This request has %d tokens. Use 1 to 1024.'%n)
    catalog = model.tools if tools is None else normalize_catalog(tools)
    detail={}
    try:
        result = model.predict(text,catalog)
        detail={k:result[k] for k in ('switched','candidates','boolean')}
        condition = result['filter_status']
        error = result['error'] or None
        proposal = result['call'] if not error else None
        json.dumps(proposal,allow_nan=False)
    except (ArithmeticError,RuntimeError,AssertionError,ValueError,IndexError,RecursionError,TypeError,KeyError) as exc:
        condition = 'error'
        error = 'inference_failed_' + type(exc).__name__
        proposal = None
    status = 'error' if error else 'proposal' if proposal else 'abstained'
    return dict(model='KMINI 40M',build=model.cfg['model'],tokens=n,executed=False,
                status=status,filter_status=condition,proposal=proposal,error=error,**detail)
