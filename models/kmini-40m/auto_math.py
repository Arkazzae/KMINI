"""Example application. Execute a predicted local math function without prompting."""
from pathlib import Path
import argparse
import json
import math
import statistics
import sys
sys.path.insert(0,str(Path(__file__).resolve().parent))
from kmini import engine_for, root, compare


def compute_average(values, precision=None):
    value = statistics.mean(values)
    return value if precision is None else round(value, precision)


def calculate_volume(height, radius, detailed=False):
    volume = math.pi * radius**2 * height
    if detailed:
        return {"volume": volume, "height": height, "radius": radius}
    return volume


HANDLERS = {"compute_average": compute_average, "calculate_volume": calculate_volume}


def run(model, text):
    reply = compare(model,text)
    if reply['error']:
        raise RuntimeError(reply['error'])
    call = reply['proposal']
    if reply['filter_status']=='skipped':
        return {"call":call,"executed":False,"result":None,"filter_status":"skipped"}
    if call is None:
        return {"call": None, "executed": False, "result": None}
    result = HANDLERS[call["name"]](**call["arguments"])
    return {"call": call, "executed": True, "result": result}


def main():
    parser = argparse.ArgumentParser(description="Run KMINI with two local Python math functions.")
    parser.add_argument("request", nargs="?", default="Calculate the volume of a cylinder with radius 7.5 and height 31.")
    args = parser.parse_args()
    tools = json.loads((root / "examples.json").read_text(encoding="utf-8"))
    model = engine_for([tool for tool in tools if tool["name"] in HANDLERS])
    try:
        print(json.dumps(run(model, args.request), indent=2, allow_nan=False))
    except (ValueError, KeyError, TypeError, ArithmeticError, RuntimeError) as error:
        parser.error(str(error))


if __name__ == "__main__":
    main()
