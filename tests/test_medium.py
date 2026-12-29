"""Medium tests — edge cases, error handling, and combined tool workflows."""

from copy import deepcopy
import json
import os
import sys
import tempfile
import shutil
import unittest
from unittest.mock import call, patch

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from sandbox import run_command
from tools import dispatch
from agent import agent_loop, load_dotenv, get_config, setup_logging, LOGGER, process_tool_calls


# ---------------------------------------------------------------------------
# Dispatch edge cases
# ---------------------------------------------------------------------------

class TestDispatchErrors(unittest.TestCase):
    """Dispatch should handle bad inputs gracefully without raising."""

    def test_unknown_tool(self):
        result = dispatch("nonexistent_tool", "{}")
        self.assertIn("Unknown tool", result)

    def test_invalid_json(self):
        result = dispatch("read_file", "not json at all")
        self.assertIn("Error", result)

    def test_empty_json(self):
        result = dispatch("read_file", "")
        # Missing 'path' key — should error, not crash
        self.assertIsInstance(result, str)

    def test_extra_args_ignored(self):
        result = dispatch("list_directory", json.dumps({"path": ".", "extra": "ignored"}))
        self.assertIn("agent.py", result)


# ---------------------------------------------------------------------------
# Tool-call envelope validation / history integration
# ---------------------------------------------------------------------------

class TestProcessToolCalls(unittest.TestCase):
    """Malformed entries must not interrupt valid neighboring calls."""

    def test_missing_name_between_valid_calls(self):
        tool_calls = [
            {"id": "first", "function": {"name": "read_file", "arguments": "first args"}},
            {"id": "bad", "function": {"arguments": "{}"}},
            {"id": "last", "function": {"name": "list_directory", "arguments": "last args"}},
        ]
        with patch("agent.dispatch", side_effect=["first output", "last output"]) as mocked:
            results = process_tool_calls(tool_calls)
        self.assertEqual(mocked.call_args_list, [
            call("read_file", "first args"),
            call("list_directory", "last args"),
        ])
        self.assertEqual(results, [
            {"role": "tool", "tool_call_id": "first", "content": "first output"},
            {"role": "tool", "tool_call_id": "last", "content": "last output"},
        ])

    def test_malformed_entries_at_each_batch_position(self):
        malformed = [
            None, False, 42, "entry", [],
            {}, {"id": "bad"},
            {"id": "bad", "function": {}},
            {"function": {"name": "read_file"}},
        ]
        for value in (None, False, 42, "", "function", []):
            malformed.append({"id": "bad", "function": value})
        for value in (None, False, 42, "", [], {}):
            malformed.append({"id": "bad", "function": {"name": value}})
            malformed.append({"id": value, "function": {"name": "read_file"}})
        for value in (None, False, 42, [], {}):
            malformed.append({
                "id": "bad",
                "function": {"name": "read_file", "arguments": value},
            })
        valid = [
            {"id": "first", "function": {"name": "read_file", "arguments": "first args"}},
            {"id": "last", "function": {"name": "list_directory", "arguments": "last args"}},
        ]
        for entry in malformed:
            for position in range(3):
                with self.subTest(entry=entry, position=position):
                    batch = valid[:position] + [entry] + valid[position:]
                    with patch("agent.dispatch", side_effect=["one", "two"]) as mocked:
                        results = process_tool_calls(batch)
                    self.assertEqual(mocked.call_args_list, [
                        call("read_file", "first args"),
                        call("list_directory", "last args"),
                    ])
                    self.assertEqual(results, [
                        {"role": "tool", "tool_call_id": "first", "content": "one"},
                        {"role": "tool", "tool_call_id": "last", "content": "two"},
                    ])
        for batch in ([], malformed):
            with self.subTest(batch=batch):
                with patch("agent.dispatch") as mocked:
                    self.assertEqual(process_tool_calls(batch), [])
                mocked.assert_not_called()

    def test_argument_defaults_and_supplied_strings_are_preserved(self):
        tool_calls = [
            {"id": "default", "function": {"name": "list_directory"}},
            {"id": "empty", "function": {"name": "read_file", "arguments": ""}},
            {"id": "supplied", "function": {"name": "read_file", "arguments": "  {}  "}},
        ]
        with patch("agent.dispatch", side_effect=["one", "two", "three"]) as mocked:
            results = process_tool_calls(tool_calls)
        self.assertEqual(mocked.call_args_list, [
            call("list_directory", "{}"),
            call("read_file", ""),
            call("read_file", "  {}  "),
        ])
        self.assertEqual(results, [
            {"role": "tool", "tool_call_id": "default", "content": "one"},
            {"role": "tool", "tool_call_id": "empty", "content": "two"},
            {"role": "tool", "tool_call_id": "supplied", "content": "three"},
        ])

    def test_real_dispatch_error_results_are_preserved(self):
        cases = [
            ("read_file", "not json at all", "Error: Invalid JSON arguments: not json at all"),
            ("nonexistent_tool", "{}", "Error: Unknown tool 'nonexistent_tool'"),
        ]
        for name, arguments, expected in cases:
            with self.subTest(name=name):
                self.assertEqual(dispatch(name, arguments), expected)
                self.assertEqual(process_tool_calls([{
                    "id": "error",
                    "function": {"name": name, "arguments": arguments},
                }]), [{"role": "tool", "tool_call_id": "error", "content": expected}])

    def test_unexpected_dispatch_exception_propagates(self):
        failure = RuntimeError("unexpected dispatch failure")
        with patch("agent.dispatch", side_effect=failure) as mocked:
            with self.assertRaises(RuntimeError) as raised:
                process_tool_calls([{"id": "valid", "function": {"name": "read_file"}}])
        self.assertIs(raised.exception, failure)
        mocked.assert_called_once_with("read_file", "{}")


class TestAgentLoopToolHistory(unittest.TestCase):
    def test_mixed_batch_results_reach_next_api_call(self):
        assistant = {
            "role": "assistant",
            "content": None,
            "tool_calls": [
                {"id": "first", "function": {"name": "read_file", "arguments": "first args"}},
                {"id": "bad", "function": {"arguments": "{}"}},
                {"id": "last", "function": {"name": "list_directory", "arguments": "last args"}},
            ],
        }
        original_assistant = deepcopy(assistant)
        responses = [
            {"choices": [{"message": assistant}]},
            {"choices": [{"message": {"role": "assistant", "content": "Done"}}]},
        ]
        histories = []

        def respond(messages, tools, api_key, model):
            histories.append(deepcopy(messages))
            return responses[len(histories) - 1]

        with patch("agent.get_config", return_value=("test-key", "test-model")), \
                patch("builtins.input", side_effect=["Run tools", "/quit"]), \
                patch("builtins.print"), \
                patch("agent.LOGGER"), \
                patch("agent.call_openrouter", side_effect=respond) as api, \
                patch("agent.dispatch", side_effect=["one", "two"]) as mocked:
            agent_loop()
        self.assertEqual(api.call_count, 2)
        self.assertEqual(mocked.call_args_list, [
            call("read_file", "first args"),
            call("list_directory", "last args"),
        ])
        self.assertEqual(histories[1], histories[0] + [
            original_assistant,
            {"role": "tool", "tool_call_id": "first", "content": "one"},
            {"role": "tool", "tool_call_id": "last", "content": "two"},
        ])
        self.assertEqual(assistant, original_assistant)


# ---------------------------------------------------------------------------
# read_file edge cases
# ---------------------------------------------------------------------------

class TestReadFileEdges(unittest.TestCase):

    def test_nonexistent_file(self):
        result = dispatch("read_file", json.dumps({"path": "/no/such/file.txt"}))
        self.assertIn("Error", result)

    def test_read_empty_file(self):
        with tempfile.NamedTemporaryFile(delete=False, suffix=".txt") as f:
            path = f.name
        try:
            result = dispatch("read_file", json.dumps({"path": path}))
            self.assertEqual(result, "")
        finally:
            os.unlink(path)

    def test_read_unicode_content(self):
        with tempfile.NamedTemporaryFile(delete=False, suffix=".txt", mode="w", encoding="utf-8") as f:
            f.write("café résumé naïve")
            path = f.name
        try:
            result = dispatch("read_file", json.dumps({"path": path}))
            self.assertIn("café", result)
        finally:
            os.unlink(path)


# ---------------------------------------------------------------------------
# write_file edge cases
# ---------------------------------------------------------------------------

class TestWriteFileEdges(unittest.TestCase):

    def setUp(self):
        self.tmpdir = tempfile.mkdtemp()

    def tearDown(self):
        shutil.rmtree(self.tmpdir, ignore_errors=True)

    def test_creates_nested_directories(self):
        path = os.path.join(self.tmpdir, "a", "b", "c", "file.txt")
        result = dispatch("write_file", json.dumps({"path": path, "content": "deep"}))
        self.assertIn("Successfully wrote", result)
        with open(path) as f:
            self.assertEqual(f.read(), "deep")

    def test_overwrite_existing(self):
        path = os.path.join(self.tmpdir, "overwrite.txt")
        dispatch("write_file", json.dumps({"path": path, "content": "first"}))
        dispatch("write_file", json.dumps({"path": path, "content": "second"}))
        with open(path) as f:
            self.assertEqual(f.read(), "second")

    def test_write_empty_content(self):
        path = os.path.join(self.tmpdir, "empty.txt")
        result = dispatch("write_file", json.dumps({"path": path, "content": ""}))
        self.assertIn("Successfully wrote 0 bytes", result)


# ---------------------------------------------------------------------------
# run_command edge cases
# ---------------------------------------------------------------------------

class TestRunCommandEdges(unittest.TestCase):

    def test_timeout(self):
        result = run_command("sleep 10", timeout=1)
        self.assertEqual(result["returncode"], -1)
        self.assertIn("timed out", result["stderr"])

    def test_stderr_captured(self):
        result = dispatch("run_command", json.dumps({
            "command": "python -c \"import sys; sys.stderr.write('oops')\"",
        }))
        self.assertIn("oops", result)

    def test_custom_timeout_via_dispatch(self):
        result = dispatch("run_command", json.dumps({
            "command": "echo fast",
            "timeout": 5,
        }))
        self.assertIn("fast", result)
        self.assertIn("Return code: 0", result)

    def test_pipe_command(self):
        result = dispatch("run_command", json.dumps({
            "command": "echo hello world | grep hello",
        }))
        self.assertIn("hello world", result)

    def test_nonzero_exit_still_returns_output(self):
        result = dispatch("run_command", json.dumps({
            "command": "echo before_fail && python -c \"raise SystemExit(1)\"",
        }))
        self.assertIn("before_fail", result)
        self.assertIn("Return code: 1", result)


# ---------------------------------------------------------------------------
# list_directory edge cases
# ---------------------------------------------------------------------------

class TestListDirectoryEdges(unittest.TestCase):

    def test_nonexistent_directory(self):
        result = dispatch("list_directory", json.dumps({"path": "/no/such/dir"}))
        self.assertIn("Error", result)

    def test_empty_directory(self):
        tmpdir = tempfile.mkdtemp()
        try:
            result = dispatch("list_directory", json.dumps({"path": tmpdir}))
            self.assertIn("empty", result)
        finally:
            os.rmdir(tmpdir)

    def test_sorted_output(self):
        result = dispatch("list_directory", json.dumps({"path": "."}))
        lines = [l.strip() for l in result.split("\n") if l.strip().startswith("[")]
        names = [l.split("] ")[1] for l in lines]
        self.assertEqual(names, sorted(names))


# ---------------------------------------------------------------------------
# search_files edge cases
# ---------------------------------------------------------------------------

class TestSearchFilesEdges(unittest.TestCase):

    def test_search_specific_directory(self):
        result = dispatch("search_files", json.dumps({"pattern": "import", "path": "tests"}))
        self.assertIn("test_easy.py", result)

    def test_search_pattern_with_spaces(self):
        result = dispatch("search_files", json.dumps({"pattern": "def get_config"}))
        self.assertIn("agent.py", result)


# ---------------------------------------------------------------------------
# Combined tool workflows
# ---------------------------------------------------------------------------

class TestCombinedWorkflows(unittest.TestCase):
    """Test multi-tool sequences like an agent would use them."""

    def setUp(self):
        self.tmpdir = tempfile.mkdtemp()

    def tearDown(self):
        shutil.rmtree(self.tmpdir, ignore_errors=True)

    def test_write_then_read_roundtrip(self):
        path = os.path.join(self.tmpdir, "roundtrip.py")
        content = "print('hello from test')\n"
        dispatch("write_file", json.dumps({"path": path, "content": content}))
        result = dispatch("read_file", json.dumps({"path": path}))
        self.assertEqual(result, content)

    def test_write_run_verify(self):
        """Write a script, execute it, verify output."""
        path = os.path.join(self.tmpdir, "script.py")
        dispatch("write_file", json.dumps({
            "path": path,
            "content": "print(2 + 2)",
        }))
        result = dispatch("run_command", json.dumps({
            "command": f"python \"{path}\"",
        }))
        self.assertIn("4", result)
        self.assertIn("Return code: 0", result)

    def test_write_list_search(self):
        """Write a file, list its directory, search for content in it."""
        path = os.path.join(self.tmpdir, "findme.py")
        dispatch("write_file", json.dumps({
            "path": path,
            "content": "def unique_marker_xyz(): pass\n",
        }))
        # List should show the file
        ls_result = dispatch("list_directory", json.dumps({"path": self.tmpdir}))
        self.assertIn("findme.py", ls_result)
        # Search should find the marker
        search_result = dispatch("search_files", json.dumps({
            "pattern": "unique_marker_xyz",
            "path": self.tmpdir,
        }))
        self.assertIn("findme.py", search_result)

    def test_write_modify_read(self):
        """Write, overwrite, verify only latest content remains."""
        path = os.path.join(self.tmpdir, "evolve.txt")
        dispatch("write_file", json.dumps({"path": path, "content": "version 1"}))
        dispatch("write_file", json.dumps({"path": path, "content": "version 2"}))
        result = dispatch("read_file", json.dumps({"path": path}))
        self.assertEqual(result, "version 2")
        self.assertNotIn("version 1", result)


# ---------------------------------------------------------------------------
# Logging configuration / persistence
# ---------------------------------------------------------------------------

class TestLoggingConfig(unittest.TestCase):
    """Logging should support file persistence and logger-backed runtime paths."""

    def setUp(self):
        self.tmpdir = tempfile.mkdtemp()
        self._env_backup = {
            "AGENT_LOG_FILE": os.environ.get("AGENT_LOG_FILE"),
            "AGENT_LOG_LEVEL": os.environ.get("AGENT_LOG_LEVEL"),
            "AGENT_LOG_CONSOLE": os.environ.get("AGENT_LOG_CONSOLE"),
            "OPENROUTER_API_KEY": os.environ.get("OPENROUTER_API_KEY"),
            "OPENROUTER_MODEL": os.environ.get("OPENROUTER_MODEL"),
        }
        self._clear_logger_handlers()

    def tearDown(self):
        self._clear_logger_handlers()
        for key, value in self._env_backup.items():
            if value is None:
                os.environ.pop(key, None)
            else:
                os.environ[key] = value
        shutil.rmtree(self.tmpdir, ignore_errors=True)

    def _clear_logger_handlers(self):
        for handler in list(LOGGER.handlers):
            handler.close()
            LOGGER.removeHandler(handler)

    def test_get_config_writes_logs_to_configured_file(self):
        log_path = os.path.join(self.tmpdir, "agent-test.log")
        os.environ["AGENT_LOG_FILE"] = log_path
        os.environ["AGENT_LOG_LEVEL"] = "INFO"
        os.environ["AGENT_LOG_CONSOLE"] = "false"
        os.environ["OPENROUTER_API_KEY"] = "test-api-key"

        api_key, model = get_config()

        self.assertEqual(api_key, "test-api-key")
        self.assertEqual(model, "minimax/minimax-m2.5")
        self.assertTrue(os.path.exists(log_path))
        with open(log_path, "r", encoding="utf-8") as f:
            content = f.read()
        self.assertIn("Configuration loaded. Model", content)

    def test_process_tool_calls_logs_runtime_events(self):
        log_path = os.path.join(self.tmpdir, "agent-runtime.log")
        setup_logging(log_file=log_path, log_level="INFO", console_enabled=False)

        tool_calls = [{
            "id": "call_1",
            "function": {
                "name": "read_file",
                "arguments": json.dumps({"path": "sample.txt"}),
            },
        }]

        with patch("agent.dispatch", return_value="tool output"):
            result = process_tool_calls(tool_calls)

        for handler in LOGGER.handlers:
            if hasattr(handler, "flush"):
                handler.flush()

        self.assertEqual(result[0]["content"], "tool output")
        with open(log_path, "r", encoding="utf-8") as f:
            content = f.read()
        self.assertIn("🔧 read_file", content)


# ---------------------------------------------------------------------------
# Config / dotenv
# ---------------------------------------------------------------------------

# load_dotenv reads the repository's .env; a fresh clone has neither it nor the key.
_DOTENV = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), ".env")


@unittest.skipUnless(
    os.environ.get("OPENROUTER_API_KEY") or os.path.exists(_DOTENV),
    "needs OPENROUTER_API_KEY or a .env file",
)
class TestConfig(unittest.TestCase):

    def test_load_dotenv_sets_vars(self):
        load_dotenv()
        self.assertIsNotNone(os.environ.get("OPENROUTER_API_KEY"))

    def test_model_from_env(self):
        load_dotenv()
        _, model = get_config()
        self.assertEqual(model, "minimax/minimax-m2.5")
        self.assertGreaterEqual(len(LOGGER.handlers), 1)


if __name__ == "__main__":
    unittest.main()