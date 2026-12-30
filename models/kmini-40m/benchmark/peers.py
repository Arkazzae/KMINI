"""Replay the released baseline adapters with pinned files. No function is executed."""

from pathlib import Path
import sys, os, time, json, ast, math, re, argparse
import torch

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from suite import canonical, digest, file_hash, DATA, MODELS


def reject(*a):
    raise ValueError("invalid")


def unique(kv):
    if len(dict(kv)) != len(kv):
        reject()
    return dict(kv)


def parse(tag, s):
    def data(t):
        return json.loads(t, object_pairs_hook=unique, parse_constant=reject)

    s = s.strip()
    if not s:
        reject()
    if tag in ("qwen", "qwen25", "granite"):
        matches = re.findall(r"<tool_call>(.*?)</tool_call>", s, re.S)
        if s.count("<tool_call>") != len(matches) or s.count("</tool_call>") != len(matches):
            reject()
        if not matches:
            if re.search(
                r'</?tool_call|["\x27](?:arguments|tool_calls|name)["\x27]\s*:', s
            ) or s.startswith(("[", "{", "\x60\x60\x60")):
                reject()
            return []
        a = [data(t) for t in matches]
    else:
        if tag in ("hammer", "hammer_json"):
            # Hammer's template specifies an array. The card also shows a single call.
            fenced = re.fullmatch(r"\x60{3}(?:json)?\s*(\[.*\]|\{.*\})\s*\x60{3}", s, re.S)
            if fenced:
                s = fenced.group(1)
        if tag == "hammer":
            try:
                a = data(s)
            except json.JSONDecodeError:
                # Single quotes occur on the native interface. Parse a value tree only.
                try:
                    a = scalar(ast.parse(s, mode="eval").body)
                except SyntaxError:
                    reject()
            if isinstance(a, dict):
                a = [a]
        else:
            a = data(s)
        if tag == "xlam" and isinstance(a, dict):
            a = a["tool_calls"]
    if not isinstance(a, list):
        reject()
    for c in a:
        if (
            not isinstance(c, dict)
            or not isinstance(c.get("name"), str)
            or not c["name"]
            or not isinstance(c.get("arguments"), dict)
        ):
            reject()
    canonical(a).encode()
    return a


def readout(tag, triple):
    status, s, _ = triple
    if status != "finished":
        return (None, None, status), None
    try:
        a = parse(tag, s)
    except (ValueError, TypeError, KeyError, RecursionError, OverflowError):
        return (None, None, "malformed"), None
    if not a:
        return (None, None, ""), a
    if len(a) > 1:
        return (None, dict(name="", arguments={}), "multiple"), a
    return (a[0]["name"], a[0], ""), a


def checks():
    z = '{"name":"echo","arguments":{"v":1.5,"y":false}}'
    for tag, s in [
        ("smol", "[" + z + "]"),
        ("xlam", '{"tool_calls":[' + z + "]}"),
        ("qwen", "<tool_call>" + z + "</tool_call>"),
    ]:
        assert parse(tag, s) == [json.loads(z)]
        assert readout(tag, ("limit", s, 512))[0][2] == "limit"
        assert readout(tag, ("finished", s.replace('"v":', '"v":3,"v":'), 0))[0][2] == "malformed"
    for model in ("granite", "qwen25"):
        assert parse(model, "<tool_call>" + z + "</tool_call>") == [json.loads(z)]
    assert parse("hammer", "\x60\x60\x60json\n[" + z + "]\n\x60\x60\x60") == [json.loads(z)]
    py_example = "[{'name':'check','arguments':{'yes':True,'level':3}}]"
    assert parse("hammer", py_example) == [dict(name="check", arguments={"yes": True, "level": 3})]
    assert parse("hammer", z) == [json.loads(z)]
    assert readout("hammer_json", ("finished", py_example, 0))[0][2] == "malformed"
    for example in (
        "[f(x=1)]",
        "[{'name':'check','arguments':{'x':1,'x':2}}]",
        py_example + " trailing",
    ):
        assert readout("hammer", ("finished", example, 0))[0][2] == "malformed"
    assert not parse("qwen", "Please provide more details.")
    assert not parse("xlam", "[]") and not parse("xlam", '{"tool_calls":[]}')
    for s in ("<tool_call>" + z, z, ""):
        assert readout("qwen", ("finished", s, 0))[0][2] == "malformed"
    assert readout("smol", ("finished", "[" + z + "," + z + "]", 0))[0][2] == "multiple"


def scalar(x):
    if isinstance(x, ast.Constant) and type(x.value) in (str, int, float, bool, type(None)):
        if type(x.value) is float and not math.isfinite(x.value):
            raise ValueError()
        return x.value
    if (
        isinstance(x, ast.UnaryOp)
        and isinstance(x.op, (ast.USub, ast.UAdd))
        and isinstance(x.operand, ast.Constant)
        and type(x.operand.value) in (int, float)
    ):
        return (-1 if isinstance(x.op, ast.USub) else 1) * scalar(x.operand)
    if isinstance(x, ast.Dict):
        keys = list(map(scalar, x.keys))
        if not all(type(k) is str for k in keys) or len(keys) != len(set(keys)):
            raise ValueError()
        return dict(zip(keys, map(scalar, x.values), strict=True))
    if isinstance(x, ast.List):
        return list(map(scalar, x.elts))
    if isinstance(x, ast.Name) and x.id in ("false", "true", "null"):
        return json.loads(x.id)
    raise ValueError()


def lfm_parse(s):
    s = s.strip()
    if not s:
        raise ValueError()
    start = "<|tool_call_start|>"
    end = "<|tool_call_end|>"
    hits = re.findall(re.escape(start) + "(.*?)" + re.escape(end), s, re.S)
    if s.count(start) != len(hits) or s.count(end) != len(hits):
        raise ValueError()
    if not hits:
        if s.startswith(("[", "{", "```")) or re.search(
            r'<\|tool_|\b\w+\(\w+\s*=|["\x27](?:arguments|tool_calls|name)["\x27]\s*:', s
        ):
            raise ValueError()
        return []
    out = []
    for block in hits:
        src = block.strip()
        tree = ast.parse(src, mode="eval").body
        if not isinstance(tree, ast.List):
            raise ValueError()
        for call in tree.elts:
            if not isinstance(call, ast.Call) or call.args:
                raise ValueError()
            name = ast.get_source_segment(src, call.func)
            if not name or not re.fullmatch(r"[A-Za-z_]\w*(?:\.\w+)*", name):
                raise ValueError()
            values = {}
            for q in call.keywords:
                if not q.arg or q.arg in values:
                    raise ValueError()
                values[q.arg] = scalar(q.value)
            out.append(dict(name=name, arguments=values))
    canonical(out).encode()
    return out


def lfm_readout(triple):
    status, s, _ = triple
    if status != "finished":
        return (None, None, status), None
    try:
        a = lfm_parse(s)
    except (ValueError, TypeError, SyntaxError, KeyError, OverflowError, RecursionError):
        return (None, None, "malformed"), None
    if not a:
        return (None, None, ""), a
    if len(a) > 1:
        return (None, dict(name="", arguments={}), "multiple"), a
    return (a[0]["name"], a[0], ""), a


def lfm_checks():
    def case(x):
        return lfm_readout(("finished", "<|tool_call_start|>" + x + "<|tool_call_end|>", 1))[0]

    assert case('[a.b(k=-3,q=[True, "X"], r={"v":2.5})]')[1] == dict(
        name="a.b", arguments=dict(k=-3, q=[True, "X"], r={"v": 2.5})
    )
    assert case("[f(x=1,x=2)]")[2] == "malformed"
    assert case("[f(x=g())]")[2] == "malformed"
    assert case("[f(),g()]")[2] == "multiple"
    assert case("[]") == (None, None, "")
    assert lfm_readout(("limit", "", 512))[0][2] == "limit"


def simplify(tools):
    return [
        dict(
            name=t["name"],
            description=t.get("description", ""),
            parameters=t.get("parameters", {}).get("properties", {}),
        )
        for t in tools
    ]


class Runner:
    def __init__(self, tag, meta, folder, prompts_only):
        from transformers import AutoTokenizer, AutoModelForCausalLM

        self.tag = tag
        used = {
            k: v
            for k, v in meta["files"].items()
            if not (prompts_only and k.endswith(".safetensors"))
        }
        if folder is None:
            from huggingface_hub import snapshot_download

            root = Path(
                snapshot_download(
                    meta["model"], revision=meta["revision"], allow_patterns=list(used), token=False
                )
            )
        else:
            root = folder
        for file, expected in used.items():
            if file_hash(root / file) != expected:
                raise ValueError(f"Unexpected file {file}")
        local = dict(local_files_only=True, trust_remote_code=False)
        self.tok = AutoTokenizer.from_pretrained(root, **local)
        self.tok.padding_side = "left"
        if tag == "xlam":
            md = (root / "README.md").read_text()
            self.task, self.form = [
                re.search(key + '_instruction = """(.*?)"""', md, re.S)[1].strip()
                for key in ("task", "format")
            ]
        if prompts_only:
            return
        dtype = torch.bfloat16
        self.net = (
            AutoModelForCausalLM.from_pretrained(
                root, **local, dtype=dtype, attn_implementation="sdpa", use_safetensors=True
            )
            .to("cuda")
            .eval()
        )
        self.params = sum(x.numel() for x in self.net.parameters())
        cfg = self.net.generation_config
        eos = cfg.eos_token_id
        self.eos = [eos] if type(eos) is int else list(eos)
        self.pad = cfg.pad_token_id if cfg.pad_token_id is not None else self.eos[0]
        self.top = self.net.config.max_position_embeddings
        self.limit = meta["limit"]
        self.batch = meta["batch"]
        self.budget = meta["budget"]
        assert self.params == meta["params"] and self.top == meta["context"], (
            self.params,
            self.top,
        )
        if tag in ("lfm230", "lfm350"):
            self.pad = cfg.pad_token_id

    def encode(self, r):
        tag = self.tag
        text = r["text"]
        tools = [t.get("function", t) for t in r["tools"]]
        kwargs = {}
        messages = [dict(role="user", content=text)]
        if tag in ("lfm230", "lfm350", "hammer"):
            kwargs = dict(tools=tools)
        elif tag in ("qwen25", "granite"):
            kwargs = dict(tools=[dict(type="function", function=t) for t in tools])
        elif tag == "qwen":
            kwargs = dict(
                tools=[dict(type="function", function=t) for t in tools], enable_thinking=False
            )
        elif tag == "smol":
            messages.insert(
                0,
                dict(
                    role="system",
                    content="You are a function-calling assistant. Available tools:\n"
                    + json.dumps(simplify(tools)),
                ),
            )
        elif tag == "xlam":
            parts = [
                ("TASK INSTRUCTION", self.task),
                ("AVAILABLE TOOLS", json.dumps(simplify(tools))),
                ("FORMAT INSTRUCTION", self.form),
                ("QUERY", text),
            ]
            messages[0]["content"] = "".join(
                f"[BEGIN OF {k}]\n{v}\n[END OF {k}]\n\n" for k, v in parts
            )
        else:
            raise KeyError(tag)
        content = self.tok.apply_chat_template(
            messages, add_generation_prompt=True, tokenize=False, **kwargs
        )
        return self.tok.encode(content, add_special_tokens=False)

    def decode(self, ids):
        return self.tok.decode(
            ids, skip_special_tokens=self.tag not in ("lfm230", "lfm350", "granite")
        )

    @torch.inference_mode()
    def generate(self, prompts):
        n = len(prompts)
        out = [[] for _ in prompts]
        status = ["context" if len(p) >= self.top else "" for p in prompts]
        active = [i for i in range(n) if not status[i]]
        t = time.time()
        prev = 0
        while active:
            active.sort(key=lambda i: len(prompts[i]) + len(out[i]))
            left = []
            cur = 0
            while cur < len(active):
                end = cur
                while end < len(active) and end - cur < self.batch:
                    i = active[end]
                    size = len(prompts[i]) + len(out[i])
                    if end > cur and size * (end - cur + 1) > self.budget:
                        break
                    width = size
                    end += 1
                ids = active[cur:end]
                cur = end
                step = min(
                    self.top - width,
                    self.limit - max(len(out[i]) for i in ids),
                    96 if prev == 0 else 160 if prev == 1 else 512,
                )
                assert step > 0
                x = torch.tensor(
                    [
                        [self.pad] * (width - len(prompts[i]) - len(out[i])) + prompts[i] + out[i]
                        for i in ids
                    ],
                    device="cuda",
                )
                mask = (
                    torch.arange(width, device="cuda")[None, :]
                    >= torch.tensor(
                        [width - len(prompts[i]) - len(out[i]) for i in ids], device="cuda"
                    )[:, None]
                ).long()
                y = self.net.generate(
                    input_ids=x,
                    attention_mask=mask,
                    use_cache=True,
                    do_sample=False,
                    max_new_tokens=step,
                    eos_token_id=self.eos,
                    pad_token_id=self.pad,
                    return_dict_in_generate=False,
                )
                for i, seq in zip(ids, y[:, width:].tolist(), strict=True):
                    cut = next((k for k, v in enumerate(seq) if v in self.eos), len(seq))
                    out[i].extend(seq[:cut])
                    if cut < len(seq):
                        status[i] = "finished"
                    elif len(out[i]) >= self.limit:
                        status[i] = "limit"
                    elif len(out[i]) + len(prompts[i]) >= self.top:
                        status[i] = "context"
                    else:
                        left.append(i)
                del x, y, mask
                if cur == len(active) or cur % 384 < len(ids):
                    print(
                        "progress",
                        self.tag,
                        prev,
                        cur,
                        len(active),
                        "pending",
                        len(left),
                        "s",
                        round(time.time() - t, 1),
                        flush=True,
                    )
            active = left
            prev += 1
        assert all(status)
        return [(s, self.decode(a), len(a)) for s, a in zip(status, out, strict=True)]


def decode_response(tag, triple):
    if tag in ("lfm230", "lfm350"):
        return lfm_readout(triple)
    return readout(tag, triple)


def main():
    if not __debug__:
        raise SystemExit("Run without -O")
    os.umask(0o077)
    checks()
    lfm_checks()
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("tag", choices=MODELS[1:])
    ap.add_argument(
        "--model",
        type=Path,
        help="Local directory. By default fetch the pinned files on Hugging Face.",
    )
    ap.add_argument("--input", type=Path, required=True)
    group = ap.add_mutually_exclusive_group(required=True)
    group.add_argument(
        "--prompts-only", action="store_true", help="Check token IDs without a GPU or weights"
    )
    group.add_argument("--out", type=Path, help="Save parsed calls for suite.py")
    ap.add_argument(
        "--strict-hammer",
        action="store_true",
        help="Reproduce the initial JSON-array-only Hammer adapter",
    )
    args = ap.parse_args()
    if args.strict_hammer and args.tag != "hammer":
        ap.error("--strict-hammer requires hammer")
    ref = json.loads((DATA / (args.tag + ".json")).read_bytes())
    meta = ref["metadata"]
    if args.out and args.out.exists():
        raise FileExistsError(args.out)
    engine = Runner(args.tag, meta, args.model, args.prompts_only)
    results = {}
    for suite, rows in json.loads(args.input.read_bytes()).items():
        source = ref["results"][suite]
        assert source["input"] == digest(rows)
        prompts = [engine.encode(r) for r in rows]
        print(suite, len(prompts), digest(prompts), flush=True)
        assert source["prompt_sha256"] == digest(prompts), "Tokenized prompts changed"
        if args.prompts_only:
            continue
        samples = engine.generate(prompts)
        print("Raw generation hash matches:", digest(samples) == source["raw_generation_sha256"])
        output = []
        for triple in samples:
            p, _ = decode_response("hammer_json" if args.strict_hammer else args.tag, triple)
            output.append(dict(call=p[1], error=p[2]))
        results[suite] = dict(input=source["input"], output=output)
    assert set(ref["results"]) == set(json.loads(args.input.read_bytes()))
    if args.out:
        import transformers

        actual = dict(
            meta,
            torch=torch.__version__,
            transformers=transformers.__version__,
            device=torch.cuda.get_device_name(),
        )
        with args.out.open("x") as out:
            json.dump(dict(results=results, metadata=actual), out, allow_nan=False)


if __name__ == "__main__":
    main()
