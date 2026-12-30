"""Offline contract checks for the Mobile Actions clock and list adapters."""

import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import clock_report as report
from multi_calls import native
from with_time import validate_inputs


def call(value):
    return dict(name="event", arguments={"times": value})


def compare(expected, received, error=""):
    return report.match_list({"key": {"calls": expected}}, dict(calls=received, error=error))


class ClockTests(unittest.TestCase):
    def test_order_and_multiplicity(self):
        a, b = call([1, 2]), call([3])
        self.assertEqual(compare([a, b], [a, b]), (True, True))
        self.assertEqual(compare([a, b], [b, a]), (True, False))
        for guess in ([a], [b, a, b], [], [a, a], [b, call([2, 1])]):
            self.assertEqual(compare([a, b], guess), (False, False))
        self.assertEqual(compare([a, a], [a]), (False, False))
        self.assertEqual(compare([a, b, b], [a, b]), (False, False))

    def test_types_and_errors(self):
        self.assertEqual(compare([call(1)], [call(True)]), (False, False))
        self.assertEqual(compare([call("1")], [call(1)]), (False, False))
        self.assertEqual(compare([call(1)], [call(1)], "engine"), (False, False))

    def test_native_list(self):
        calls = [call([2]), call([1])]
        self.assertEqual(
            native(dict(success=True, function_calls=calls)), dict(calls=calls, error="")
        )
        self.assertEqual(native(dict(success=True, function_calls=[])), dict(calls=[], error=""))
        self.assertEqual(native(dict(success=True, function_calls=[*calls, {}]))["error"], "format")
        self.assertEqual(native(dict(success=False, function_calls=calls))["error"], "engine")

    def test_prefix_required(self):
        with self.assertRaises(AssertionError):
            validate_inputs({"mobile": [{"text": "test", "tools": []}]}, True)
        with self.assertRaises(AssertionError):
            validate_inputs({"mobile": [], "bfcl_v3": []}, True)

    def test_calendar_collision(self):
        now = "2024-01-02T03:04:05"
        example = dict(text=f"Now: {now} Tuesday\nUser: Book an event.")
        event = dict(name="create_calendar_event", arguments={"datetime": now})
        pred = dict(call=event, error="")
        target = dict(key=dict(calls=[dict(arguments={"datetime": "2024-01-03T03:04:05"})]))
        self.assertTrue(report.clock_collision(target, example, pred))
        self.assertFalse(report.clock_collision(dict(key=dict(calls=[event])), example, pred))
        self.assertFalse(report.clock_collision(target, example, dict(call=None, error="timeout")))

    def test_separator_diagnostic_preserves_failure(self):
        target = dict(
            name="create_calendar_event",
            arguments=dict(title="Test", datetime="2024-01-03T03:04:05"),
        )
        row = dict(key=dict(calls=[target]), cannot=False, rule="equal", category="single")
        pred = dict(
            call=dict(target, arguments=dict(title="Test", datetime="2024-01-03 03:04:05")),
            error="",
        )
        self.assertTrue(report.space_only(row, pred))
        self.assertFalse(report.suite.correct(row, pred))
        pred["call"]["arguments"]["title"] = "Changed"
        self.assertFalse(report.space_only(row, pred))

    def test_invalid_flags(self):
        r = dict(input="test", status="E", errors={"engine": 1}, ok="1")
        with self.assertRaises(AssertionError):
            report.check_record(r, "test", 1)
        with self.assertRaises(AssertionError):
            report.check_record(dict(r, ok="0", ordered="1"), "test", 1, True)


if __name__ == "__main__":
    unittest.main()
