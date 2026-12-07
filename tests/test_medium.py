"""Medium tests — edge cases, error handling, and combined tool workflows."""

import json
import os
import sys
import tempfile
import shutil
import unittest
import unittest.mock

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from sandbox import run_command
from tools import dispatch
from agent import load_dotenv, get_config, setup_logging, LOGGER, process_tool_calls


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
# Tool-call payload validation
# ---------------------------------------------------------------------------

class TestProcessToolCalls(unittest.TestCase):
    """Malformed entries must not interrupt or execute alongside valid calls."""

    def test_missing_name_preserves_results_and_order(self):
        valid_a = {
            "id": "call_a",
            "function": {"name": "read_file", "arguments": "{}"},
        }
        malformed = {"id": "bad", "function": {"arguments": "{}"}}
        valid_b = {
            "id": "call_b",
            "function": {"name": "list_directory", "arguments": ""},
        }
        for entries in (
            [valid_a, malformed, valid_b],
            [malformed, valid_a, valid_b],
            [valid_a, valid_b, malformed],
        ):
            with self.subTest(entries=entries):
                with unittest.mock.patch(
                    "agent.dispatch", side_effect=["output A", "output B"]
                ) as mocked_dispatch:
                    results = process_tool_calls(entries)
                self.assertEqual(mocked_dispatch.call_args_list, [
                    unittest.mock.call("read_file", "{}"),
                    unittest.mock.call("list_directory", ""),
                ])
                self.assertEqual(results, [
                    {"role": "tool", "tool_call_id": "call_a", "content": "output A"},
                    {"role": "tool", "tool_call_id": "call_b", "content": "output B"},
                ])

    def test_empty_and_all_malformed_batches(self):
        for entries in ([], [None, {}, {"id": "bad", "function": {}}]):
            with self.subTest(entries=entries):
                with unittest.mock.patch("agent.dispatch") as mocked_dispatch:
                    self.assertEqual(process_tool_calls(entries), [])
                mocked_dispatch.assert_not_called()

    def test_malformed_fields_never_dispatch_or_log_execution(self):
        malformed_entries = [
            None, False, 42, "not a mapping", [],
            {}, {"id": "bad"},
            {"id": "bad", "function": {}},
            {"function": {"name": "read_file", "arguments": "{}"}},
        ]
        for value in (None, False, 42, "function", []):
            malformed_entries.append({"id": "bad", "function": value})
        for value in (None, "", False, 42, [], {}):
            malformed_entries.append({"id": "bad", "function": {"name": value}})
            malformed_entries.append({"id": value, "function": {"name": "read_file"}})
        for value in (None, False, 42, [], {}):
            malformed_entries.append({
                "id": "bad",
                "function": {"name": "read_file", "arguments": value},
            })
        valid = {"id": "good", "function": {"name": "list_directory"}}
        for malformed in malformed_entries:
            with self.subTest(malformed=malformed):
                with unittest.mock.patch("agent.dispatch", return_value="ok") as mocked_dispatch:
                    with unittest.mock.patch.object(LOGGER, "info") as mocked_log:
                        results = process_tool_calls([malformed, valid, malformed])
                mocked_dispatch.assert_called_once_with("list_directory", "{}")
                mocked_log.assert_called_once_with(
                    "🔧 %s(%s%s)", "list_directory", "{}", ""
                )
                self.assertEqual(results, [
                    {"role": "tool", "tool_call_id": "good", "content": "ok"},
                ])

    def test_arguments_and_content_pass_through_unchanged(self):
        cases = [
            ({"name": "list_directory"}, "{}"),
            ({"name": "read_file", "arguments": ""}, ""),
            ({"name": "read_file", "arguments": " {\"path\": \"sample.txt\"} "},
             " {\"path\": \"sample.txt\"} "),
            ({"name": "nonexistent_tool", "arguments": "{}"}, "{}"),
            ({"name": "read_file", "arguments": "not json at all"}, "not json at all"),
        ]
        output = object()
        for function, expected_args in cases:
            with self.subTest(function=function):
                with unittest.mock.patch("agent.dispatch", return_value=output) as mocked_dispatch:
                    results = process_tool_calls([{"id": "call_1", "function": function}])
                mocked_dispatch.assert_called_once_with(function["name"], expected_args)
                self.assertEqual(results, [
                    {"role": "tool", "tool_call_id": "call_1", "content": output},
                ])
                self.assertIs(results[0]["content"], output)

    def test_dispatch_exception_propagates(self):
        failure = KeyError("dispatch failure")
        valid = {"id": "call_1", "function": {"name": "read_file"}}
        with unittest.mock.patch("agent.dispatch", side_effect=failure) as mocked_dispatch:
            with self.assertRaises(KeyError) as raised:
                process_tool_calls([valid])
        self.assertIs(raised.exception, failure)
        mocked_dispatch.assert_called_once_with("read_file", "{}")

    def test_execution_log_preserves_argument_truncation(self):
        for args in ("", "x" * 80, "x" * 81):
            with self.subTest(length=len(args)):
                valid = {
                    "id": "call_1",
                    "function": {"name": "read_file", "arguments": args},
                }
                with unittest.mock.patch("agent.dispatch", return_value="ok") as mocked_dispatch:
                    with self.assertLogs(LOGGER, level="INFO") as captured:
                        process_tool_calls([valid])
                mocked_dispatch.assert_called_once_with("read_file", args)
                suffix = "..." if len(args) > 80 else ""
                self.assertEqual(
                    [record.getMessage() for record in captured.records],
                    [f"🔧 read_file({args[:80]}{suffix})"],
                )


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

        with unittest.mock.patch("agent.dispatch", return_value="tool output"):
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