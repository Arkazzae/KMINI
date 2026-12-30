"""Check the scoring contract offline or compare the two supported weight-loading paths."""

import argparse
import json
import os
import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from predict_needle import EXPORTS, parse, schema_types, suite


class Contract(unittest.TestCase):
    def test_suppressed(self):
        raw = {"name": "a", "arguments": {"x": 1}}
        r = {"success": True, "function_calls": [], "suppressed_calls": [raw]}
        self.assertEqual(parse(r), {"call": None, "error": ""})
        r.update(success=False)
        self.assertEqual(parse(r)["error"], "engine")

    def test_invalid(self):
        for r in (
            {"success": True},
            {"success": True, "function_calls": [{}]},
            {"success": True, "function_calls": [], "error": "failure"},
            {"success": True, "function_calls": ["broken"]},
        ):
            self.assertTrue(parse(r)["error"])

    def test_calls(self):
        call = {"name": "f", "arguments": {"value": 2.5, "ok": False}}
        self.assertEqual(
            parse({"success": True, "function_calls": [call]}), {"call": call, "error": ""}
        )
        self.assertEqual(
            parse({"success": True, "function_calls": [call, call]})["error"], "multiple"
        )

    def test_types(self):
        weird = {
            "type": "dict",
            "properties": {
                "type": {"type": "STRING", "enum": ["OBJECT"]},
                "X": {"type": "tuple", "items": {"type": "float"}},
            },
        }
        r = schema_types([{"name": "DICT", "parameters": weird}])[0]
        self.assertEqual(weird["type"], "dict")
        self.assertEqual(r["name"], "DICT")
        self.assertEqual(
            r["parameters"],
            {
                "type": "object",
                "properties": {
                    "type": {"type": "string", "enum": ["OBJECT"]},
                    "X": {"type": "array", "items": {"type": "number"}},
                },
            },
        )


def verify_loader(args):
    os.environ.update(CACTUS_TELEMETRY="0", DO_NOT_TRACK="1")
    assert not os.environ.get("CACTUS_NEEDLE_WEIGHTS")
    import cactus

    cactus.set_threads(3)
    cases = json.loads(args.input.read_bytes())
    original = json.loads(args.predictions.read_bytes())
    n = original["metadata"]["layers"]
    assert suite.file_hash(args.weights) == original["metadata"]["weights_sha256"] == EXPORTS[n][1]
    index = json.loads((suite.DATA / "index.json").read_bytes())
    checked = 0
    for dataset, rows in cases.items():
        assert suite.digest(rows) == suite.MANIFEST[dataset]["input_sha256"]
        result = original["results"][dataset]
        categories = index[dataset]["categories"]
        for group in dict.fromkeys(categories):
            i = categories.index(group)
            row = rows[i]
            with cactus.Cactus(
                weights=str(args.weights.resolve()),
                tools=row["tools"],
                auto_date=False,
                stateless=True,
            ) as model:
                response = model.complete(row["text"], max_new_tokens=512)
            assert suite.digest(parse(response)) == suite.digest(result["output"][i]), (
                dataset,
                group,
            )
            assert (result["suppressed"][i] == "1") == bool(response.get("suppressed_calls"))
            checked += 1
    print(n, "layers,", checked, "checks matched")


if __name__ == "__main__":
    if not __debug__:
        raise SystemExit("Run without -O")
    if len(sys.argv) == 1:
        unittest.main()
    else:
        ap = argparse.ArgumentParser(description=__doc__)
        for key in ("input", "weights", "predictions"):
            ap.add_argument("--" + key, type=Path, required=True)
        verify_loader(ap.parse_args())
