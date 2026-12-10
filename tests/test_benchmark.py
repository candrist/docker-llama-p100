import importlib.util
import io
from pathlib import Path
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from types import SimpleNamespace
import unittest
from unittest.mock import patch

SPEC = importlib.util.spec_from_file_location(
    "benchmark", Path(__file__).resolve().parents[1] / "scripts" / "benchmark.py"
)
benchmark = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(benchmark)


class BenchmarkTests(unittest.TestCase):
    def request(self, stream):
        with patch.object(benchmark.urllib.request, "urlopen",
                          return_value=io.BytesIO(stream.encode())):
            return benchmark.run_request(
                "http://localhost/v1", "qwen4", "hello", 16, 10,
                threading.Barrier(1), "",
            )

    def test_stream_with_reasoning_and_usage(self):
        result = self.request(
            'data: {"choices":[{"delta":{"reasoning_content":"think"}}]}\n\n'
            'data: {"choices":[{"delta":{"content":"answer"},"finish_reason":"stop"}]}\n\n'
            'data: {"choices":[],"usage":{"completion_tokens":5,"prompt_tokens":3}}\n\n'
            'data: [DONE]\n\n'
        )
        self.assertEqual(result["completion_tokens"], 5)
        self.assertEqual(result["response_text"], "answer")
        self.assertGreaterEqual(result["latency_seconds"], result["ttft_seconds"])

    def test_truncated_stream_is_failure(self):
        with self.assertRaisesRegex(RuntimeError, "Incomplete stream"):
            self.request('data: {"choices":[{"delta":{"content":"partial"}}]}\n\n')

    def test_server_error_is_failure(self):
        with self.assertRaisesRegex(RuntimeError, "Server error"):
            self.request('data: {"error":{"message":"context exceeded"}}\n\n')

    def test_four_real_concurrent_http_streams(self):
        gate = threading.Barrier(4)

        class Handler(BaseHTTPRequestHandler):
            def log_message(self, *args):
                pass

            def do_POST(self):
                self.rfile.read(int(self.headers["Content-Length"]))
                gate.wait(timeout=5)
                self.send_response(200)
                self.send_header("Content-Type", "text/event-stream")
                self.end_headers()
                self.wfile.write(
                    b'data: {"choices":[{"delta":{"content":"ok"},"finish_reason":"stop"}]}\n\n'
                    b'data: {"choices":[],"usage":{"completion_tokens":2,"prompt_tokens":4}}\n\n'
                    b'data: [DONE]\n\n'
                )

        with ThreadingHTTPServer(("127.0.0.1", 0), Handler) as server:
            thread = threading.Thread(target=server.serve_forever)
            thread.start()
            try:
                args = SimpleNamespace(
                    base_url=f"http://127.0.0.1:{server.server_port}/v1",
                    model="qwen4", output_tokens=2, timeout=10, api_key="",
                )
                result = benchmark.run_round(args, ["hello"] * 4)
                self.assertEqual(len(result["requests"]), 4)
                self.assertTrue(all(r["response_text"] == "ok" for r in result["requests"]))
                self.assertGreater(result["aggregate_completion_tokens_per_second"], 0)
            finally:
                server.shutdown()
                thread.join()
