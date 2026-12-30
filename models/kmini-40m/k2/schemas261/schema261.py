"""Passive schema research in an isolated worker with no tool execution or score adjustments."""
from contextlib import contextmanager, ExitStack
from unittest.mock import patch
import sys,types,math
from pathlib import Path
import numpy as np
import schema14 as sc,decode15
from wide_measure import wider,symbols
ROOT=Path(__file__).resolve().parents[1]
ORIGINAL_INPUTS=sc.inputs
ORIGINAL_ASSEMBLE=decode15.assemble
MAX_CHOICES=64
MAX_DEPTH=4
def flatten261(tool):
    out=[]
    def visit(p,path):
        props=p.get('properties') or {};required=p.get('required') or []
        if not isinstance(props,dict) or not set(required)<=props.keys():raise sc.Invalid('schema')
        for k,v in props.items():
            t=sc.clean_type(v.get('type'))
            if t=='object' and len(path)<MAX_DEPTH and v.get('properties'):
                if v.get('enum'):raise sc.Invalid('object enum')
                visit(v,path+(k,));continue
            if t=='array':
                it=v.get('items') or {}
                if not isinstance(it,dict):raise sc.Invalid('array item')
                typ=sc.clean_type(it.get('type'));en=it.get('enum')
                if en is not None and not valid_set(en,typ):raise sc.Invalid('array enum')
                t+=':'+typ
            if t not in sc.KINDS:raise sc.Invalid('type')
            opt=v.get('enum') or []
            if 'enum' in v and not valid_set(opt,t):raise sc.Invalid('enum')
            if len(out)==sc.FIELDS:raise sc.Invalid('fields')
            out.append((path+(k,),t,k in required,opt,v.get('description') or ''))
    visit(tool.get('parameters') or {},())
    return out
def valid_set(xs,t):
    return t in ('string','integer','number') and isinstance(xs,list) and 1<=len(xs)<=MAX_CHOICES and all(sc.valid(x,t) for x in xs)
def compatible(v,schema):
    t=sc.clean_type(schema.get('type','object'))
    if t=='object':
        props=schema.get('properties',{})
        return (type(v)==dict and set(schema.get('required') or [])<=v.keys()<=props.keys()
            and all(compatible(val,props[k]) for k,val in v.items()))
    if t=='array':return type(v)==list and all(compatible(x,schema['items']) for x in v)
    return sc.valid(v,t) and ('enum' not in schema or v in schema['enum'])
def present(v,schema):
    if type(v)!=dict:return True
    props=schema.get('properties',{})
    return set(schema.get('required') or [])<=v.keys()<=props.keys() and all(present(x,props[k]) for k,x in v.items())
def assemble261(tool,options,bias,force):
    call=ORIGINAL_ASSEMBLE(tool,options,bias,force)
    if call is not None and present(call['arguments'],tool['parameters']):return call
    return None
def inputs261(packs):
    width=max((len(vals) for p in packs for vals in p[4]),default=0)
    if width<=16:return ORIGINAL_INPUTS(packs)
    if width>MAX_CHOICES:raise sc.Invalid('enum')
    # Preserve the trained token positions. The last tensor lists those positions, not learned weights.
    partial=[(*p[:4],[xs[:16] for xs in p[4]],*p[5:]) for p in packs]
    ids,pos,lens,tags,en=ORIGINAL_INPUTS(partial)
    en=np.pad(en,((0,0),(0,0),(0,width-16)))
    for i,p in enumerate(packs):
        for j,xs in enumerate(p[4]):en[i,j,:len(xs)]=xs
    return ids,pos,lens,tags,en
narrow=symbols(sc.Codec.pack,flatten=flatten261)
large=symbols(sc.Codec.pack,MAX=1280,flatten=flatten261)
def pack261(c,s,t,q=None):
    data=q or c.text(s)
    if len(data[1])>181:return large(c,s,t,data)
    try:return narrow(c,s,t,data)
    except sc.Invalid as e:
        if str(e)!='too long':raise
        return large(c,s,t,data)
def checked(req,items):
    out=[]
    for row,q in zip(req,items,strict=True):
        call=q['call']
        if call is not None:
            tool=row['tools'][q['selected']]
            tool=tool.get('function',tool)
            if call['name']!=tool['name'] or not compatible(call['arguments'],tool['parameters']):
                q=dict(q,call=None,error='invalid_arguments')
        out.append(q)
    return out
@contextmanager
def extended(m):
    # Isolated research worker. Restore all direct imports, including when a batch fails.
    with wider(m) as c, ExitStack() as stack:
        stack.enter_context(patch.object(c,'pack',types.MethodType(pack261,c)))
        for module in list(sys.modules.values()):
            src=getattr(module,'__file__',None)
            if not isinstance(src,str) or 'k2' not in Path(src).parts:continue
            # The frozen model also imports aliases from its private exported k2 subtree.
            for key,old,new in [('inputs',ORIGINAL_INPUTS,inputs261),('assemble',ORIGINAL_ASSEMBLE,assemble261)]:
                if vars(module).get(key) is old:stack.enter_context(patch.object(module,key,new))
        assert sc.inputs is inputs261 and decode15.assemble is assemble261
        yield c
