"""Regression tests for line alignment, invalid requests and real calculator dispatch."""
from pathlib import Path
import math
import os
import subprocess
import sys
import json
import tempfile

root = Path(__file__).resolve().parent
def run(script, args, stdin='', code=0):
    p = subprocess.run([sys.executable,'-I','-B',str(root/script),*args],cwd=root,input=stdin,
                       capture_output=True,text=True,timeout=180)
    assert p.returncode==code, (p.returncode,p.stderr[-500:])
    return p

def main():
    volume='Calculate the volume of a cylinder with radius 7.5 and height 31.'
    mean='Calculate the average of 42 and 57.'
    no='I am writing a poem about the moon.'
    data='\n'.join([volume,'',mean,' '.join(['hello']*1025),no])+'\n'
    for mode in ('--raw','--jsonl'):
        p=run('console.py',[mode],data,2)
        out=list(map(json.loads,p.stdout.splitlines()))
        assert len(out)==5
        if mode=='--jsonl':
            assert [r['line'] for r in out]==[1,2,3,4,5]
            assert [r['status'] for r in out]==['proposal','error','proposal','error','abstained']
            assert all(not r['executed'] for r in out)
            out=[r['proposal'] for r in out]
        else:
            assert 'Line 2 failed.' in p.stderr and 'Line 4 failed.' in p.stderr
        assert out[0]=={'name':'calculate_volume','arguments':{'height':31,'radius':7.5}}
        assert out[2]=={'name':'compute_average','arguments':{'values':[42,57]}}
        assert out[1] is out[3] is out[4] is None
    with tempfile.TemporaryDirectory() as td:
        catalog=Path(td)/'tools.json'
        catalog.write_text('{"tools":[],"tools":[]}')
        p=run('console.py',['--catalog',str(catalog),'--text',mean],code=2)
        assert not p.stdout and 'Duplicate key' in p.stderr
        src=Path(td)/'query.txt'
        src.write_text(volume,encoding='utf-8')
        assert json.loads(run('console.py',['--raw','--file',str(src)]).stdout)==out[0]
        if sys.platform=="darwin":
            # Use two file names which also exist in the installation.
            # A launcher which changes cwd will read the wrong data.
            (Path(td)/'examples.json').write_text(volume,encoding='utf-8')
            (Path(td)/'requirements.txt').write_bytes((root/'examples.json').read_bytes())
            cmd=[str(root/'KMINI-40M.command'),'--raw','--file','examples.json','--catalog','requirements.txt']
            p=subprocess.run(cmd,cwd=td,env=dict(os.environ,VIRTUAL_ENV=sys.prefix),
                             capture_output=True,text=True,timeout=180)
            assert p.returncode==0 and json.loads(p.stdout)==out[0],p.stderr[-500:]
    for text,expected in [(volume,math.pi*7.5**2*31),(mean,49.5)]:
        response=json.loads(run('auto_math.py',[text]).stdout)
        assert response['executed'] and math.isclose(response['result'],expected)
    print('Passed raw and structured streams, input files, duplicate keys and two local calculations.')

if __name__=='__main__':
    main()
