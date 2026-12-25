"""Unit and integration tests for v0.4 multilingual features, elastic PTR, bridge, and SessionStart hook."""
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest

REPO_ROOT = Path(__file__).resolve().parents[1]
PY_ROOT = REPO_ROOT / "python"
if str(PY_ROOT) not in sys.path:
    sys.path.insert(0, str(PY_ROOT))

import numpy as np
from sense_mcp.features import CausalFeatureBuilder


class TestV04Components(unittest.TestCase):
    def test_feature_builder_multilingual_and_bounded_lru(self):
        fb = CausalFeatureBuilder(max_seen=32)
        s64 = np.zeros(64, dtype=np.float32)

        f_rule_ru = fb.build(s64, "Строго запрещено ломать обратную совместимость для PROJ-42", 2, float("inf"))
        f_log = fb.build(s64, "[INFO] RUN go test ./... passed 12 packages", 0, 0.08)

        self.assertEqual(f_rule_ru.shape, (76,))
        self.assertEqual(f_rule_ru[67], 1.0)  # ticket match
        self.assertEqual(f_rule_ru[72], 1.0)  # rule marker match
        self.assertEqual(f_log[66], 1.0)      # log syntax match

        for i in range(100):
            fb.build(s64, f"EntityName{i} updated value_{i}", 0, 0.08)
        self.assertLessEqual(len(fb._seen), 32)

    def test_session_hook_fail_open_without_daemon(self):
        with tempfile.TemporaryDirectory() as td:
            env = os.environ.copy()
            env["SENSE_STATE_DIR"] = td
            proc = subprocess.run(
                [sys.executable, str(PY_ROOT / "sense_mcp" / "session_hook.py")],
                input=json.dumps({"cwd": td}),
                capture_output=True,
                text=True,
                env=env,
            )
            self.assertEqual(proc.returncode, 0)
            self.assertEqual(json.loads(proc.stdout), {})

    def test_bridge_stdlib_only_initialize_and_tools(self):
        with tempfile.TemporaryDirectory() as td:
            env = os.environ.copy()
            env["SENSE_STATE_DIR"] = td
            reqs = [
                {"jsonrpc": "2.0", "id": 1, "method": "initialize", "params": {}},
                {"jsonrpc": "2.0", "id": 2, "method": "tools/list", "params": {}},
                {"jsonrpc": "2.0", "id": 3, "method": "tools/call", "params": {"name": "sense_write", "arguments": {}}},
            ]
            proc = subprocess.run(
                [sys.executable, "-u", str(PY_ROOT / "sense_mcp" / "bridge.py"), "--state-dir", td],
                input="\n".join(json.dumps(r) for r in reqs) + "\n",
                capture_output=True,
                text=True,
                env=env,
            )
            self.assertEqual(proc.returncode, 0, proc.stderr)
            lines = [json.loads(ln) for ln in proc.stdout.strip().splitlines()]
            self.assertEqual(lines[0]["result"]["serverInfo"]["version"], "0.7.0")
            tool_names = [t["name"] for t in lines[1]["result"]["tools"]]
            self.assertEqual(
                tool_names,
                ["sense_write", "sense_query", "sense_stats", "sense_snapshot", "sense_namespaces", "sense_compact"],
            )
            self.assertEqual(lines[2]["error"]["code"], -32602)


if __name__ == "__main__":
    unittest.main()
