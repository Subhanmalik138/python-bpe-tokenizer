import json
import sys
import tempfile
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from bpe_tokenizer import BPETokenizer, ModelError  # noqa: E402

CORPUS = (
    "the quick brown fox jumps over the lazy dog. "
    "the dog was not amused, but the fox kept jumping. "
) * 20


def trained(vocab_size=290, **kwargs):
    return BPETokenizer.train([CORPUS], vocab_size=vocab_size, **kwargs)


class TrainingTests(unittest.TestCase):
    def test_vocab_reaches_requested_size(self):
        self.assertEqual(trained(290).vocab_size, 290)
        self.assertEqual(len(trained(290).merges), 34)

    def test_training_is_deterministic(self):
        self.assertEqual(trained(300).merges, trained(300).merges)

    def test_most_frequent_pair_merges_first(self):
        tok = BPETokenizer.train(["aaab aaab aaab"], vocab_size=257)
        self.assertEqual(tok.merges, ((b"a", b"a"),))

    def test_tie_break_is_lexicographic(self):
        # After "aa" merges, pairs (aa, a) and (a, b) both occur 3 times;
        # (a, b) is lexicographically smaller and must win.
        tok = BPETokenizer.train(["aaab aaab aaab"], vocab_size=258)
        self.assertEqual(tok.merges[1], (b"a", b"b"))

    def test_min_frequency_stops_training_early(self):
        tok = BPETokenizer.train(["abcdef"], vocab_size=512, min_frequency=2)
        self.assertEqual(tok.merges, ())
        self.assertEqual(tok.vocab_size, 256)

    def test_vocab_size_below_base_is_rejected(self):
        with self.assertRaises(ModelError):
            BPETokenizer.train([CORPUS], vocab_size=255)

    def test_vocab_size_must_cover_special_tokens(self):
        with self.assertRaises(ModelError):
            BPETokenizer.train([CORPUS], vocab_size=256, special_tokens=["<end>"])

    def test_merges_never_cross_pretoken_boundaries(self):
        tok = BPETokenizer.train(["ab ab ab ab"], vocab_size=280)
        for first, second in tok.merges:
            self.assertNotIn(b" ", first + second)

    def test_special_tokens_are_excluded_from_training(self):
        tok = BPETokenizer.train(
            ["hello<|end|>hello<|end|>hello"],
            vocab_size=280,
            special_tokens=["<|end|>"],
        )
        for first, second in tok.merges:
            self.assertNotEqual(first + second, b"<|end|>")


class EncodeDecodeTests(unittest.TestCase):
    def test_round_trip_plain_text(self):
        tok = trained()
        text = "the quick fox jumps over 13 lazy dogs!"
        self.assertEqual(tok.decode(tok.encode(text)), text)

    def test_round_trip_unicode_and_emoji(self):
        tok = trained()
        text = "café — naïve façade 🚀\nsecond line\twith tabs"
        self.assertEqual(tok.decode(tok.encode(text)), text)

    def test_unseen_characters_fall_back_to_bytes(self):
        tok = BPETokenizer()  # no merges at all
        text = "Ω≈ç√∫"
        ids = tok.encode(text)
        self.assertEqual(len(ids), len(text.encode("utf-8")))
        self.assertEqual(tok.decode(ids), text)

    def test_empty_text(self):
        tok = trained()
        self.assertEqual(tok.encode(""), [])
        self.assertEqual(tok.decode([]), "")

    def test_common_words_compress_below_byte_count(self):
        tok = trained()
        text = "the the the the"
        self.assertLess(len(tok.encode(text)), len(text.encode()))

    def test_encode_is_stable_across_calls(self):
        tok = trained()
        self.assertEqual(tok.encode(CORPUS), tok.encode(CORPUS))

    def test_decode_rejects_out_of_range_id(self):
        with self.assertRaises(ModelError):
            trained().decode([10_000])
        with self.assertRaises(ModelError):
            trained().decode([-1])

    def test_decode_rejects_non_integer_id(self):
        with self.assertRaises(ModelError):
            trained().decode(["12"])  # type: ignore[list-item]

    def test_decode_strict_rejects_split_utf8(self):
        tok = BPETokenizer()
        first_byte_of_e_acute = "é".encode()[0]
        with self.assertRaises(UnicodeDecodeError):
            tok.decode([first_byte_of_e_acute])
        self.assertEqual(
            tok.decode([first_byte_of_e_acute], errors="replace"), "\ufffd"
        )


class SpecialTokenTests(unittest.TestCase):
    def setUp(self):
        self.tok = trained(290, special_tokens=["<|endoftext|>", "<|end|>"])

    def test_special_token_is_atomic(self):
        ids = self.tok.encode("hello<|endoftext|>")
        self.assertEqual(ids[-1], 256)
        self.assertTrue(self.tok.is_special_id(ids[-1]))

    def test_longest_special_wins(self):
        ids = self.tok.encode("<|endoftext|>")
        self.assertEqual(ids, [256])

    def test_special_round_trip(self):
        text = "one<|end|>two<|endoftext|>"
        self.assertEqual(self.tok.decode(self.tok.encode(text)), text)

    def test_specials_can_be_disabled(self):
        ids = self.tok.encode("<|end|>", allow_special_tokens=False)
        self.assertNotIn(257, ids)
        self.assertEqual(self.tok.decode(ids), "<|end|>")

    def test_duplicate_special_rejected(self):
        with self.assertRaises(ModelError):
            BPETokenizer(special_tokens=["<end>", "<end>"])

    def test_single_byte_special_rejected(self):
        with self.assertRaises(ModelError):
            BPETokenizer(special_tokens=["x"])


class ModelValidationTests(unittest.TestCase):
    def test_merge_with_unknown_component_rejected(self):
        with self.assertRaises(ModelError):
            BPETokenizer(merges=[(b"ab", b"c")])

    def test_duplicate_merge_result_rejected(self):
        with self.assertRaises(ModelError):
            BPETokenizer(merges=[(b"a", b"b"), (b"a", b"b")])

    def test_merge_colliding_with_special_rejected(self):
        with self.assertRaises(ModelError):
            BPETokenizer(
                merges=[(b"<", b"e"), (b"<e", b"n"), (b"<en", b"d"), (b"<end", b">")],
                special_tokens=["<end>"],
            )


class PersistenceTests(unittest.TestCase):
    def test_save_load_round_trip(self):
        tok = trained(290, special_tokens=["<|endoftext|>"])
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "model.json"
            tok.save(path)
            loaded = BPETokenizer.load(path)
        self.assertEqual(loaded.merges, tok.merges)
        self.assertEqual(loaded.special_tokens, tok.special_tokens)
        text = "the fox<|endoftext|>"
        self.assertEqual(loaded.encode(text), tok.encode(text))

    def test_save_overwrites_existing_file(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "model.json"
            path.write_text("stale", encoding="utf-8")
            trained(280).save(path)
            self.assertEqual(BPETokenizer.load(path).vocab_size, 280)

    def test_load_rejects_wrong_format(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "model.json"
            path.write_text(json.dumps({"format": "other", "version": 1}))
            with self.assertRaises(ModelError):
                BPETokenizer.load(path)

    def test_load_rejects_bad_hex(self):
        data = trained(280).to_dict()
        data["merges"][0] = ["zz", "61"]
        with self.assertRaises(ModelError):
            BPETokenizer.from_dict(data)

    def test_load_rejects_non_json(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "model.json"
            path.write_text("not json", encoding="utf-8")
            with self.assertRaises(ModelError):
                BPETokenizer.load(path)


class StatsTests(unittest.TestCase):
    def test_stats_fields(self):
        tok = trained(290, special_tokens=["<|endoftext|>"])
        stats = tok.stats("the fox<|endoftext|>")
        self.assertEqual(stats["special_tokens"], 1)
        self.assertEqual(stats["bytes"], len("the fox<|endoftext|>".encode()))
        self.assertGreater(stats["bytes_per_token"], 1)

    def test_stats_empty_text(self):
        stats = trained().stats("")
        self.assertEqual(stats["tokens"], 0)
        self.assertEqual(stats["bytes_per_token"], 0.0)


if __name__ == "__main__":
    unittest.main()
