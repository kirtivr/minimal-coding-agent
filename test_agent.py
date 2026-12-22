"""Focused regression tests for tool-call processing; no API key needed."""

import copy
import unittest
from unittest.mock import call, patch

import agent


class ProcessToolCallsTests(unittest.TestCase):
    def test_missing_required_keys_skip_without_dispatch(self):
        cases = [
            ("function", {"id": "incomplete", "payload": "private-marker"}),
            ("name", {"id": "incomplete", "function": {"arguments": "private-marker"}}),
            ("id", {"function": {"name": "write_file", "arguments": "private-marker"}}),
        ]
        for missing_field, entry in cases:
            with self.subTest(missing_field=missing_field):
                original = copy.deepcopy(entry)
                with patch("agent.dispatch") as dispatch:
                    with self.assertLogs(agent.LOGGER, level="WARNING") as logs:
                        results = agent.process_tool_calls([entry])
                self.assertEqual(results, [])
                dispatch.assert_not_called()
                self.assertEqual(entry, original)
                self.assertEqual(
                    [record.getMessage() for record in logs.records],
                    [f"Skipping tool call: missing required field {missing_field}"],
                )
                self.assertNotIn("private-marker", "\n".join(logs.output))

    def test_mixed_batch_preserves_valid_calls_and_inputs(self):
        entries = [
            {"id": "first", "function": {"name": "list_directory"}},
            {"id": "missing-function"},
            {"id": "missing-name", "function": {"arguments": "{}"}},
            {"function": {"name": "write_file", "arguments": "{}"}},
            {"id": "second", "function": {"name": "read_file", "arguments": '{ "path": "sample.txt" }'}},
            {"id": "third", "function": {"name": "list_directory", "arguments": ""}},
        ]
        original = copy.deepcopy(entries)
        with patch("agent.dispatch", side_effect=["first output", "second output", "third output"]) as dispatch:
            with self.assertLogs(agent.LOGGER, level="WARNING") as logs:
                results = agent.process_tool_calls(entries)
        self.assertEqual(
            dispatch.call_args_list,
            [
                call("list_directory", "{}"),
                call("read_file", '{ "path": "sample.txt" }'),
                call("list_directory", ""),
            ],
        )
        self.assertEqual(
            results,
            [
                {"role": "tool", "tool_call_id": "first", "content": "first output"},
                {"role": "tool", "tool_call_id": "second", "content": "second output"},
                {"role": "tool", "tool_call_id": "third", "content": "third output"},
            ],
        )
        self.assertEqual(len(logs.records), 3)
        self.assertEqual(entries, original)

    def test_empty_batch_does_not_dispatch(self):
        with patch("agent.dispatch") as dispatch:
            self.assertEqual(agent.process_tool_calls([]), [])
        dispatch.assert_not_called()

    def test_dispatch_key_error_propagates(self):
        entry = {"id": "valid", "function": {"name": "read_file"}}
        error = KeyError("dispatch failure")
        with patch("agent.dispatch", side_effect=error) as dispatch:
            with patch.object(agent.LOGGER, "warning") as warning:
                with self.assertRaises(KeyError) as raised:
                    agent.process_tool_calls([entry])
        self.assertIs(raised.exception, error)
        dispatch.assert_called_once_with("read_file", "{}")
        warning.assert_not_called()


if __name__ == "__main__":
    unittest.main()