import io
import json
import sys
import tempfile
import unittest
from contextlib import redirect_stderr, redirect_stdout
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from bpe_tokenizer.cli import main  # noqa: E402

CORPUS = "tokenizers turn text into tokens. tokens tokens tokens. " * 10


def run(argv):
    out, err = io.StringIO(), io.StringIO()
    with redirect_stdout(out), redirect_stderr(err):
        code = main(argv)
    return code, out.getvalue(), err.getvalue()


class CliTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.dir = Path(self.tmp.name)
        self.corpus = self.dir / "corpus.txt"
        self.corpus.write_text(CORPUS, encoding="utf-8")
        self.model = self.dir / "model.json"

    def tearDown(self):
        self.tmp.cleanup()

    def train(self, *extra):
        return run([
            "train", str(self.corpus),
            "--vocab-size", "270",
            "--special", "<|endoftext|>",
            "--out", str(self.model),
            *extra,
        ])

    def test_train_then_encode_decode_round_trip(self):
        code, out, _ = self.train()
        self.assertEqual(code, 0)
        self.assertIn("vocabulary:", out)
        self.assertTrue(self.model.exists())

        code, out, _ = run([
            "encode", "--model", str(self.model), "tokens turn into text"
        ])
        self.assertEqual(code, 0)
        ids = out.strip().split()
        self.assertTrue(ids)

        code, out, _ = run(["decode", "--model", str(self.model), *ids])
        self.assertEqual(code, 0)
        self.assertEqual(out, "tokens turn into text")

    def test_train_json_output(self):
        code, out, _ = self.train("--json")
        self.assertEqual(code, 0)
        summary = json.loads(out)
        self.assertEqual(summary["vocab_size"], 270)
        self.assertEqual(summary["special_tokens"], ["<|endoftext|>"])

    def test_encode_json_and_show_tokens(self):
        self.train()
        code, out, _ = run([
            "encode", "--model", str(self.model), "--json", "tokens<|endoftext|>"
        ])
        self.assertEqual(code, 0)
        payload = json.loads(out)
        self.assertEqual(payload["count"], len(payload["ids"]))
        self.assertEqual(payload["tokens"][-1], "<|endoftext|>")

        code, out, _ = run([
            "encode", "--model", str(self.model), "--show-tokens", "tokens turn"
        ])
        self.assertEqual(code, 0)
        self.assertIn("|", out)

    def test_encode_no_special(self):
        self.train()
        code, out, _ = run([
            "encode", "--model", str(self.model), "--no-special", "<|endoftext|>"
        ])
        self.assertEqual(code, 0)
        self.assertNotIn("256", out.strip().split())

    def test_inspect_with_sample(self):
        self.train()
        code, out, _ = run([
            "inspect", "--model", str(self.model),
            "--sample-file", str(self.corpus), "--json",
        ])
        self.assertEqual(code, 0)
        report = json.loads(out)
        self.assertEqual(report["vocab_size"], 270)
        self.assertIn("bytes_per_token", report["sample"])

    def test_decode_rejects_bad_id_with_exit_2(self):
        self.train()
        code, _, err = run(["decode", "--model", str(self.model), "99999"])
        self.assertEqual(code, 2)
        self.assertIn("error:", err)

    def test_missing_model_file_exit_2(self):
        code, _, err = run(["encode", "--model", str(self.dir / "nope.json"), "hi"])
        self.assertEqual(code, 2)
        self.assertIn("error:", err)

    def test_demo(self):
        code, out, _ = run(["demo"])
        self.assertEqual(code, 0)
        self.assertIn("round-trip ok: True", out)


if __name__ == "__main__":
    unittest.main()
