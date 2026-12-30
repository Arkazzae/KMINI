"""Local BFCL v3 adaptation, using literal comparisons and no execution."""

import ast, json, os, re, math


def is_number(v):
    return isinstance(v, (int, float)) and not isinstance(v, bool) and math.isfinite(v)


NON_LATIN = re.compile(
    r"[\u0400-\u04ff\u0590-\u06ff\u0900-\u0dff\u0e00-\u0e7f\u3040-\u30ff\u3400-\u9fff\uac00-\ud7af]"
)  # the filter of tools/o3_bfcl.py
BFCL = [
    "simple",
    "multiple",
    "exec_simple",
    "exec_multiple",
    "live_simple",
    "live_multiple",
    "irrelevance",
    "live_irrelevance",
]


def lines(path):
    with open(path, encoding="utf-8") as fh:
        return [json.loads(x) for x in fh if x.strip()]


def literal(node):
    """A literal, or a sum, difference, product or quotient of numbers: a few keys are written as "10*1000"."""
    if isinstance(node, ast.BinOp) and type(node.op) in (ast.Add, ast.Sub, ast.Mult, ast.Div):
        a, b = literal(node.left), literal(node.right)
        if is_number(a) and is_number(b):
            return {
                ast.Add: lambda: a + b,
                ast.Sub: lambda: a - b,
                ast.Mult: lambda: a * b,
                ast.Div: lambda: a / b,
            }[type(node.op)]()
    if isinstance(node, (ast.List, ast.Tuple)):
        return [literal(x) for x in node.elts]
    return ast.literal_eval(node)


def call_of(source):
    """ "module.name(a=1, b=[2])" of BFCL's exec categories as (name, {argument: value}). Parsed as literals, never run."""
    node = ast.parse(source.strip(), mode="eval").body
    return ast.unparse(node.func), {
        **{f"#{i}": literal(a) for i, a in enumerate(node.args)},
        **{k.arg: literal(k.value) for k in node.keywords},
    }


def load_bfcl(raw):
    """Eight categories, including requests outside Latin script."""
    for cat in BFCL:
        path = os.path.join(raw, "possible_answer", f"BFCL_v3_{cat}.json")
        answers = {a["id"]: a["ground_truth"] for a in lines(path)} if os.path.exists(path) else {}
        prefix = {a.split("-")[0]: a for a in answers}
        for r in lines(os.path.join(raw, f"BFCL_v3_{cat}.json")):
            text = [m for m in r["question"][0] if m["role"] == "user"][-1]["content"]
            row = {
                "id": r["id"],
                "test": "bfcl",
                "category": cat,
                "text": text,
                "tools": r["function"],
                "now": None,
                "rule": "none",
                "key": None,
                "menu": len(r["function"]),
                "cannot": None,
                "latin": not NON_LATIN.search(text),
            }
            if "irrelevance" not in cat:
                exact = cat.startswith("exec_")
                truth = (
                    [call_of(x) for x in r["ground_truth"]]
                    if exact
                    else [
                        x
                        for g in answers.get(r["id"]) or answers[prefix[r["id"].split("-")[0]]]
                        for x in g.items()
                    ]
                )
                name, args = truth[0]
                offered = [f["name"] for f in r["function"]]
                if name not in offered:  # one answer leaves out the module in front of the name
                    name = next((x for x in offered if x.endswith("." + name)), name)
                doc = next((f for f in r["function"] if f["name"] == name), {"parameters": {}})
                if exact:
                    order = list(doc["parameters"].get("properties", {}))
                    args = {order[int(k[1:])] if k[0] == "#" else k: v for k, v in args.items()}
                row.update(
                    rule="exec" if exact else "bfcl",
                    key={"name": name, "accepted": args, "doc": doc},
                    cannot="two or more calls" if len(truth) > 1 else None,
                )
            yield row


PY = {
    "string": str,
    "integer": int,
    "float": float,
    "boolean": bool,
    "array": list,
    "tuple": list,
    "dict": dict,
    "any": str,
}


def standard(s):
    """BFCL compares texts without case, blanks and the signs , . / - _ * ^, and reads ' as "."""
    return re.sub(r"[ \,\.\/\-\_\*\^]", "", s).lower().replace("'", '"')


def std(x):
    return (
        standard(x)
        if isinstance(x, str)
        else [std(y) for y in x]
        if isinstance(x, (list, tuple))
        else x
    )


def is_in(x, accepted):
    """Python's `in` on lists of JSON values, where True is not 1."""
    same = lambda a, b: (
        (isinstance(a, bool) == isinstance(b, bool) and a == b)
        if not isinstance(a, list)
        else isinstance(b, list) and len(a) == len(b) and all(map(same, a, b))
    )
    return any(same(x, y) for y in accepted)


def dict_ok(value, accepted):
    for one in accepted:
        if one == "" or not isinstance(one, dict):
            continue
        if all(k in one and is_in(std(v), std(one[k])) for k, v in value.items()) and all(
            k in value or "" in alts for k, alts in one.items()
        ):
            return True
    return False


def bfcl_value(value, accepted, spec):
    """Is one argument among the accepted ones? The type has to be the declared one, or the one of the accepted answers."""
    want = PY.get(spec.get("type"), str)
    inner = PY.get((spec.get("items") or {}).get("type")) if want is list else None
    first = next((type(a) for a in accepted if a != ""), None)
    if want is float and type(value) is int:
        value = float(value)
    if inner is float and isinstance(value, list):  # JSON writes 2 and 2.0 alike
        value = [float(x) if type(x) is int else x for x in value]
    if type(value) is not want:
        return type(value) is first and is_in(value, accepted)
    if first is not None and first is not want:
        return is_in(value, accepted)
    if want is dict:
        return dict_ok(value, accepted)
    if want is list and inner is dict:
        return any(
            isinstance(a, list)
            and len(a) == len(value)
            and all(isinstance(v, dict) and dict_ok(v, [x]) for v, x in zip(value, a))
            for a in accepted
        )
    if want is str:
        return standard(value) in [standard(a) for a in accepted if isinstance(a, str)]
    return is_in(std(value), [std(a) for a in accepted]) if want is list else is_in(value, accepted)


def bfcl_problems(args, key):
    """What BFCL's checker finds in the arguments of a call to the right function: [[parameter, why]]."""
    ps, out = key["doc"]["parameters"].get("properties", {}), []
    out += [
        [k, "a required parameter is not there"]
        for k in key["doc"]["parameters"].get("required") or []
        if k not in args
    ]
    for k, v in args.items():
        if k not in ps or k not in key["accepted"]:
            out.append([k, "a parameter that was not expected"])
        elif not bfcl_value(v, key["accepted"][k], ps[k]):
            out.append([k, "another value"])
    return out + [
        [k, "a value is not there"]
        for k, alts in key["accepted"].items()
        if k not in args and "" not in alts and [k, "a required parameter is not there"] not in out
    ]


def exec_problems(args, key):
    """The local test compares arguments. It never executes a reference function."""
    same = lambda a, b: (
        std(a) == std(b)
        if not isinstance(b, dict)
        else isinstance(a, dict) and set(a) == set(b) and all(same(a[k], b[k]) for k in b)
    )
    listed = lambda x: [listed(y) for y in x] if isinstance(x, (list, tuple)) else x
    out = [[k, "a value is not there"] for k in key["accepted"] if k not in args]
    return out + [
        [k, "a parameter that was not expected" if k not in key["accepted"] else "another value"]
        for k, v in args.items()
        if k not in key["accepted"] or not same(v, listed(key["accepted"][k]))
    ]


def is_call(row):
    k = row["key"]
    return (
        bool(k) and (k.get("decision", "call") == "call") and ("calls" not in k or bool(k["calls"]))
    )
