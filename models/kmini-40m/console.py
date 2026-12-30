"""One English command per line. Emit proposals as data, without executing them."""
import argparse
import json
from pathlib import Path
import sys
sys.path.insert(0,str(Path(__file__).resolve().parent))
from kmini import engine_for, compare


def unique(pairs):
    out = {}
    for key, value in pairs:
        if key in out:
            raise ValueError('Duplicate key in catalog')
        out[key] = value
    return out


def main():
    parser = argparse.ArgumentParser(description="KMINI 40M v36.1 · English single-call prediction")
    parser.add_argument('--catalog', type=Path, help='Local tool array or {"tools":[...]}')
    fmt = parser.add_mutually_exclusive_group()
    fmt.add_argument('--raw', action='store_true', help='Emit only the call or null for each input line')
    fmt.add_argument('--jsonl', action='store_true', help='Emit each result with its input line number and status')
    group = parser.add_mutually_exclusive_group()
    group.add_argument('--text', help='One English request')
    group.add_argument('--file', type=Path, help='UTF-8 file with one request')
    args = parser.parse_args()
    try:
        catalog = None
        if args.catalog:
            if args.catalog.stat().st_size > 2097152:
                parser.error('Catalog exceeds 2 MiB.')
            catalog = json.loads(args.catalog.read_text(encoding='utf-8'), object_pairs_hook=unique)
            if catalog is None:
                parser.error('Empty catalog')
        if args.file:
            if args.file.stat().st_size > 262144:
                parser.error('Input file exceeds 256 KiB.')
            args.text = args.file.read_text(encoding='utf-8')
        model = engine_for(catalog)
    except (OSError,ValueError,TypeError,KeyError,RecursionError) as exc:
        parser.error(str(exc))

    def show(text, index):
        try:
            q = compare(model, text)
        except (ValueError,TypeError,KeyError,RecursionError,OverflowError) as exc:
            q = dict(model='KMINI 40M',build=model.cfg['model'],executed=False,
                     tokens=None,filter_status='error',status='error', proposal=None, error=str(exc))
        if args.raw:
            obj = q['proposal']
            if q['filter_status']=='skipped':
                print(f'Line {index} retained the base call because the filter could not encode it.', file=sys.stderr)
            if q['error']:
                print(f"Line {index} failed. {q['error']}", file=sys.stderr)
        elif args.jsonl:
            obj = dict(line=index, **q)
        else:
            obj = q
        print(json.dumps(obj,indent=None if args.raw or args.jsonl else 2,
                         ensure_ascii=True,allow_nan=False),flush=True)
        return not q['error']

    if args.text is not None:
        return 0 if show(args.text,1) else 2
    if args.raw or args.jsonl:
        status = 0
        for line, text in enumerate(sys.stdin,1):
            if not show(text.rstrip('\r\n'),line):
                status = 2
        return status
    print('KMINI 40M · v36.1 · 36101 · English · up to 1024 request tokens')
    print('Returns a function call or null. Use auto_math.py to run the local calculator.')
    print('Available functions', ', '.join(t['name'] for t in model.tools[:10]))
    while True:
        try:
            text = input('Request (Enter to exit) > ').strip()
        except (KeyboardInterrupt,EOFError):
            return 0
        if not text:
            return 0
        show(text,1)


if __name__ == '__main__':
    raise SystemExit(main())
