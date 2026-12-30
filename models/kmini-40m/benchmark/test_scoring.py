"""Offline unit tests. Fixtures here never contribute to a published score."""

from pathlib import Path
import json
import sys
import tempfile
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parent))
import suite as s
import scorer


class ScoringTests(unittest.TestCase):
    def setUp(self):
        self.tool = dict(
            name="read",
            parameters=dict(
                type="object", required=["value"], properties={"value": {"type": "boolean"}}
            ),
        )
        self.positive = dict(
            rule="bfcl",
            key=dict(name="read", accepted={"value": [True]}, doc=self.tool),
            cannot=None,
        )
        self.negative = dict(rule="none", key=None, cannot=None)
        self.call = dict(name="read", arguments={"value": True})

    def test_correct_positive_and_wrong_field(self):
        self.assertTrue(s.correct(self.positive, dict(call=self.call, error="")))
        for args in [{}, {"value": 1}, {"value": False}, {"value": True, "optional": True}]:
            self.assertFalse(
                s.correct(self.positive, dict(call=dict(name="read", arguments=args), error=""))
            )
        self.assertFalse(
            s.correct(self.positive, dict(call=dict(self.call, name="other"), error=""))
        )

    def test_only_clean_abstentions(self):
        self.assertTrue(s.correct(self.negative, dict(call=None, error="")))
        for reason in ["malformed", "limit", "input_ValueError", "context", "multiple"]:
            self.assertFalse(s.correct(self.negative, dict(call=None, error=reason)))
        self.assertFalse(s.correct(self.negative, dict(call=self.call, error="")))
        self.assertFalse(s.correct(self.positive, dict(call=self.call, error="limit")))

    def test_mobile_projection(self):
        row = {
            "metadata": "eval",
            "messages": [
                {"role": "developer", "content": "ignored clock"},
                {"role": "user", "content": "q"},
                {
                    "role": "assistant",
                    "tool_calls": [
                        {"function": {"name": "read", "arguments": '{"value":true,"unused":null}'}}
                    ],
                },
            ],
            "tools": [{"function": self.tool}],
        }
        with tempfile.TemporaryDirectory() as tmp:
            f = Path(tmp) / "dataset.jsonl"
            f.write_text(json.dumps(dict(row, metadata="train")) + "\n" + json.dumps(row) + "\n")
            [r] = s.load_mobile(Path(tmp))
            self.assertEqual(r["text"], "q")
            self.assertTrue(s.correct(r, dict(call=self.call, error="")))
            self.assertFalse(
                s.correct(r, dict(call=dict(self.call, arguments={"value": 1}), error=""))
            )
            self.assertFalse(s.correct(dict(r, cannot=True), dict(call=self.call, error="")))

    def test_literal_normalization(self):
        self.assertEqual(scorer.call_of("tools.count(n=2*4)"), ("tools.count", {"n": 8}))
        with self.assertRaises((ValueError, TypeError)):
            scorer.call_of("f(arg=another_function())")
        self.assertTrue(scorer.bfcl_value("New York", ["new_york"], dict(type="string")))
        self.assertTrue(scorer.bfcl_value(1, [1.0], dict(type="float")))
        self.assertFalse(scorer.bfcl_value(False, [0], dict(type="integer")))

    def test_paired_counts(self):
        index = {k: dict(categories=[s.SLICES[k]["call"][0]] * 4) for k in s.SLICES}
        records = {
            tag: dict(results={k: dict(ok=bits) for k in s.SLICES})
            for tag, bits in [("kmini", "1100"), ("peer", "1010")]
        }
        self.assertIn("peer,bfcl_v3,call,4,1,1,1,1", s.pairs_csv(records, index))


if __name__ == "__main__":
    unittest.main()
