"""End-to-end stdio JSON-RPC integration tests for sense_mcp.server."""
import json
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest

REPO_ROOT = Path(__file__).resolve().parent.parent
SERVER_SCRIPT = REPO_ROOT / "python" / "sense_mcp" / "server.py"


class TestSenseMCPServer(unittest.TestCase):
    def _rpc(self, proc: subprocess.Popen, payload: dict) -> dict:
        proc.stdin.write(json.dumps(payload) + "\n")
        proc.stdin.flush()
        line = proc.stdout.readline()
        self.assertTrue(line, "server closed stdout unexpectedly")
        return json.loads(line)

    def test_stdio_lifecycle_errors_and_restart_persistence(self):
        with tempfile.TemporaryDirectory() as td:
            cmd = [sys.executable, str(SERVER_SCRIPT), "--state-dir", td, "--budget-bytes", "8192"]
            proc = subprocess.Popen(
                cmd,
                stdin=subprocess.PIPE,
                stdout=subprocess.PIPE,
                stderr=subprocess.PIPE,
                text=True,
                bufsize=1,
            )
            try:
                r = self._rpc(proc, {"jsonrpc": "2.0", "id": 1, "method": "initialize", "params": {}})
                self.assertEqual(r["result"]["serverInfo"]["name"], "sense-mcp")

                r = self._rpc(proc, {"jsonrpc": "2.0", "id": 2, "method": "tools/list", "params": {}})
                names = {t["name"] for t in r["result"]["tools"]}
                self.assertEqual(names, {"sense_write", "sense_query", "sense_stats", "sense_snapshot"})

                # Malformed JSON must return -32700 without crashing the server.
                proc.stdin.write("{broken json\n")
                proc.stdin.flush()
                err = json.loads(proc.stdout.readline())
                self.assertEqual(err["error"]["code"], -32700)

                r = self._rpc(
                    proc,
                    {
                        "jsonrpc": "2.0",
                        "id": 3,
                        "method": "tools/call",
                        "params": {
                            "name": "sense_write",
                            "arguments": {
                                "fact_id": "rule_auth",
                                "text": "Production API requests must include X-Atlas-Trace header and expire after 45 seconds.",
                                "source_type": "irreversible",
                            },
                        },
                    },
                )
                w_out = json.loads(r["result"]["content"][0]["text"])
                self.assertEqual(w_out["decision"], "LOCK")
                self.assertLessEqual(w_out["used_bytes"], 8192)

                r = self._rpc(
                    proc,
                    {
                        "jsonrpc": "2.0",
                        "id": 4,
                        "method": "tools/call",
                        "params": {"name": "sense_snapshot", "arguments": {"action": "save"}},
                    },
                )
                self.assertTrue(json.loads(r["result"]["content"][0]["text"])["saved"])
            finally:
                if proc.stdin:
                    proc.stdin.close()
                if proc.stdout:
                    proc.stdout.close()
                if proc.stderr:
                    proc.stderr.close()
                proc.wait(timeout=10)

            # Restart server against the same state directory and query persisted memory.
            proc2 = subprocess.Popen(
                cmd,
                stdin=subprocess.PIPE,
                stdout=subprocess.PIPE,
                stderr=subprocess.PIPE,
                text=True,
                bufsize=1,
            )
            try:
                r = self._rpc(
                    proc2,
                    {
                        "jsonrpc": "2.0",
                        "id": 10,
                        "method": "tools/call",
                        "params": {
                            "name": "sense_query",
                            "arguments": {"question": "Which header is required on production API requests?", "top_k": 3},
                        },
                    },
                )
                q_out = json.loads(r["result"]["content"][0]["text"])
                self.assertEqual(q_out["status"], "LOCK_HIT")
                self.assertEqual(q_out["best_hit"]["fact_id"], "rule_auth")
                self.assertIn("X-Atlas-Trace", q_out["best_hit"]["text"])

                r = self._rpc(
                    proc2,
                    {
                        "jsonrpc": "2.0",
                        "id": 11,
                        "method": "tools/call",
                        "params": {"name": "sense_stats", "arguments": {}},
                    },
                )
                st = json.loads(r["result"]["content"][0]["text"])
                self.assertEqual(st["lock_count"], 1)
                self.assertEqual(st["controller_weight_bytes"], 559)
            finally:
                if proc2.stdin:
                    proc2.stdin.close()
                if proc2.stdout:
                    proc2.stdout.close()
                if proc2.stderr:
                    proc2.stderr.close()
                proc2.wait(timeout=10)


if __name__ == "__main__":
    unittest.main()
