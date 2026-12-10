import os
from pathlib import Path
import subprocess
import tempfile
import unittest

ENTRYPOINT = Path(__file__).resolve().parents[1] / "entrypoint.sh"


class EntrypointTests(unittest.TestCase):
    def setUp(self):
        self.directory = tempfile.TemporaryDirectory()
        self.addCleanup(self.directory.cleanup)
        self.root = Path(self.directory.name)
        self.model = self.root / "model-00001-of-00002.gguf"
        self.shard = self.root / "model-00002-of-00002.gguf"
        self.fake = self.root / "server"
        self.fake.write_text("#!/bin/sh\nprintf '%s\\n' \"$@\"\n")
        self.fake.chmod(0o755)
        self.script = self.root / "entrypoint.sh"
        self.script.write_text(ENTRYPOINT.read_text().replace(
            "/opt/llama/llama-server", str(self.fake)
        ))

    def run_entrypoint(self, extra=None, args=()):
        env = dict(os.environ, MODEL_PATH=str(self.model))
        env.update(extra or {})
        return subprocess.run(
            ["sh", str(self.script), *args], env=env,
            capture_output=True, text=True, check=False,
        )

    def test_missing_model_fails(self):
        result = self.run_entrypoint()
        self.assertNotEqual(result.returncode, 0)
        self.assertIn("Model is not readable", result.stderr)

    def test_missing_second_shard_fails(self):
        self.model.touch()
        result = self.run_entrypoint()
        self.assertNotEqual(result.returncode, 0)
        self.assertIn("Required second GGUF shard", result.stderr)

    def test_launch_and_override_arguments(self):
        self.model.touch()
        self.shard.touch()
        result = self.run_entrypoint({"PARALLEL": "6"}, ("--reasoning", "off"))
        self.assertEqual(result.returncode, 0, result.stderr)
        args = result.stdout.splitlines()
        self.assertEqual(args[args.index("--parallel") + 1], "6")
        self.assertIn("per_layer_token_embd=CPU", args)
        self.assertEqual(args[-2:], ["--reasoning", "off"])

    def test_mtp_is_opt_in(self):
        self.model.touch()
        self.shard.touch()
        default = self.run_entrypoint().stdout.splitlines()
        self.assertNotIn("--spec-type", default)
        result = self.run_entrypoint({"SPEC_DRAFT_N_MAX": "2"}, ("--reasoning", "off"))
        self.assertEqual(result.returncode, 0, result.stderr)
        args = result.stdout.splitlines()
        self.assertEqual(args[args.index("--spec-type") + 1], "draft-mtp")
        self.assertEqual(args[args.index("--spec-draft-n-max") + 1], "2")
        self.assertEqual(args[-2:], ["--reasoning", "off"])

    def test_invalid_mtp_depth_fails(self):
        self.model.touch()
        self.shard.touch()
        result = self.run_entrypoint({"SPEC_DRAFT_N_MAX": "0"})
        self.assertNotEqual(result.returncode, 0)
        self.assertIn("SPEC_DRAFT_N_MAX", result.stderr)

    def test_invalid_slot_count_fails(self):
        self.model.touch()
        self.shard.touch()
        result = self.run_entrypoint({"PARALLEL": "wrong"})
        self.assertNotEqual(result.returncode, 0)
        self.assertIn("positive integers", result.stderr)

    def test_help_needs_no_model(self):
        result = self.run_entrypoint(args=("--help",))
        self.assertEqual(result.returncode, 0)
        self.assertEqual(result.stdout.strip(), "--help")
