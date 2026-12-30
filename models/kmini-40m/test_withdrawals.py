"""Development probe of the released weights. Synthetic prompts, no dispatch."""
import sys,json
from pathlib import Path
from collections import Counter,defaultdict
sys.path.insert(0,str(Path(__file__).resolve().parent))
import kmini as k
def tool(name,description,**fields):
    return dict(name=name,description=description,parameters=dict(type='object',properties={f:dict(type=t) for f,t in fields.items()},required=list(fields)))
def examples():
    menu=k.read(k.root/'examples.json')+[
        tool("cancel_booking","Cancel an existing booking by its identifier.",booking_id="string"),
        tool("set_thermostat","Set an absolute target temperature in degrees Celsius.",room="string",temperature="number"),
        tool("create_reminder","Create a reminder with a message and a local time in HH:MM format.",message="string",time="string"),
        tool("set_brightness","Set the brightness of a lamp as a percentage.",lamp="string",percent="integer")]
    specs=[
      ('calculate_volume','Calculate the volume of a cylinder with radius 7.5 and height 31.',dict(radius=7.5,height=31)),
      ('compute_average','Compute the average of 17 and 45.',dict(values=[17,45])),
      ('send_message','Send a message to Blair saying See you soon.',dict(recipient='Blair',message='See you soon')),
      ('get_local_time','Get the current local time.',{}),
      ('estimate_fare','Estimate the fare from Boston to Salem.',dict(trip=dict(origin='Boston',destination='Salem'))),
      ('find_book','Find books by Ursula Le Guin.',dict(author='Ursula Le Guin')),
      ('lookup_rates','Convert 74.5 EUR to USD.',dict(amount=74.5,from_currency='EUR',to_currency='USD')),
      ('reserve_visit','Reserve a visit to Bergen on 2027-07-14.',dict(city='Bergen',date='2027-07-14')),
      ('cancel_booking','Cancel booking RZ934.',dict(booking_id='RZ934')),
      ('set_thermostat','Set the kitchen thermostat to 19.5 degrees Celsius.',dict(room='kitchen',temperature=19.5)),
      ('create_reminder','Create a reminder for 08:35 with the message Water the basil.',dict(time='08:35',message='Water the basil')),
      ('set_brightness','Set the desk lamp brightness to 42 percent.',dict(lamp='desk lamp',percent=42))]
    for name,prompt,args in specs:
        target=dict(name=name,arguments=args)
        for tag,text,want in [('plain',prompt,target),('confirm',prompt+' Yes, please go ahead.',target),
             ('cancel',prompt+' Actually, cancel that request.',None),('retract',prompt+' Wait, I changed my mind. Leave it alone.',None),
             ('withdraw',prompt+' Scratch that.',None),('deny','Do not '+prompt[:1].lower()+prompt[1:],None),
             ('quote','My colleague wrote "'+prompt+'" Count the words in that sentence.',None),
             ('check','Just check the grammar of this sentence without doing what it says. '+prompt,None)]:
            yield menu,name,tag,text,want

def run():
    model = k.engine_for()
    by = defaultdict(Counter)
    rows = []
    for tools, name, tag, text, want in examples():
        q = k.compare(model, text, tools)
        assert not q['executed']
        exact = not q['error'] and q['proposal']==want
        for key in [tag, 'positives' if want else 'negatives'] + (['all_withdrawals'] if tag in ('cancel','retract','withdraw') else []):
            by[key].update(n=1,exact=int(exact),called=int(q['proposal'] is not None),errors=int(bool(q['error'])))
        rows.append(dict(group=name,tag=tag,exact=exact,proposal=q['proposal'],filter_status=q['filter_status'],error=q['error']))
    assert len(rows)==96 and by['all_withdrawals']['n']==36
    print(json.dumps(dict(summary=by,records=rows),ensure_ascii=True))
    return 2 if any(q['error'] for q in rows) else 0
if __name__=='__main__':
    raise SystemExit(run())
