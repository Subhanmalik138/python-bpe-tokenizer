# BytePair — BPE Tokenizer Trainer & Codec

A zero-dependency, byte-level Byte Pair Encoding (BPE) tokenizer in pure
Python: train a vocabulary on your own corpus, encode text to token ids,
decode ids back to text, and inspect how well the model compresses.

BPE is the tokenization algorithm behind GPT-style language models. It
starts from individual bytes and repeatedly merges the most frequent
adjacent pair of symbols, so common words become single tokens, rare
words split into familiar pieces, and nothing is ever "unknown".

## Why byte-level?

Character- or word-level vocabularies need an `<unk>` fallback for
anything unseen. BytePair's vocabulary starts with all 256 possible
bytes, so any Unicode text — emoji, mixed scripts, control characters —
round-trips exactly, with no unknown tokens ever.

## Design decisions

- **Pre-tokenization boundaries.** Merges are learned and applied only
  inside words, whitespace runs, and punctuation runs, never across
  them. Tokens therefore stay word-shaped instead of gluing the end of
  one word to the start of the next.
- **Frequency-weighted training.** The corpus is first reduced to a
  pre-token frequency table; pair counts are weighted by those
  frequencies. Training cost scales with distinct words, not corpus
  size, and ties are broken lexicographically so the same corpus always
  produces the same model.
- **Special tokens are atomic.** Tokens like `<|endoftext|>` are matched
  longest-first before pre-tokenization, occupy the ids right after the
  256 byte tokens, are excluded from training counts, and can never be
  produced by a merge. Encoding can also be told to treat them as
  ordinary text (`--no-special`), which matters when the text is
  untrusted.
- **Honest early stopping.** If no pair reaches `--min-frequency`,
  training stops and reports the vocabulary it actually built rather
  than inventing merges from one-off pairs.
- **Readable model files.** Models are JSON with merges stored as hex
  byte pairs, written atomically (temp file + rename). Loading
  validates the format, version, and that every merge builds only on
  byte tokens or earlier merges.

## Usage

Train on a corpus (files, or stdin when no file is given):

```bash
PYTHONPATH=src python3 -m bpe_tokenizer train examples/corpus.txt \
    --vocab-size 512 --special '<|endoftext|>' --out model.json
```

Encode and decode:

```bash
PYTHONPATH=src python3 -m bpe_tokenizer encode --model model.json \
    --show-tokens "Tokenizers learn the words that matter."
PYTHONPATH=src python3 -m bpe_tokenizer encode --model model.json --json \
    "hello<|endoftext|>"
PYTHONPATH=src python3 -m bpe_tokenizer decode --model model.json 320 32 108
```

Inspect a model and measure compression on a sample file:

```bash
PYTHONPATH=src python3 -m bpe_tokenizer inspect --model model.json \
    --sample-file examples/corpus.txt
```

Or see a self-contained round-trip with no files at all:

```bash
PYTHONPATH=src python3 -m bpe_tokenizer demo
```

As a library:

```python
from bpe_tokenizer import BPETokenizer

tokenizer = BPETokenizer.train(
    [open("corpus.txt", encoding="utf-8").read()],
    vocab_size=1024,
    special_tokens=["<|endoftext|>"],
)
ids = tokenizer.encode("hello world<|endoftext|>")
assert tokenizer.decode(ids) == "hello world<|endoftext|>"
tokenizer.save("model.json")
tokenizer = BPETokenizer.load("model.json")
print(tokenizer.stats("hello world"))  # bytes/token, unique tokens, ...
```

Exit codes: `0` on success, `2` for usage, file, or model errors
(message on stderr). Every command that prints a report supports
`--json`.

## Tests

```bash
PYTHONPATH=src python3 -m unittest discover -s tests -v
```

42 tests cover deterministic training and tie-breaking, pre-token
boundaries, Unicode/emoji round-trips, byte fallback for unseen
characters, special-token matching (including longest-match and
opt-out), model validation, atomic save/load, compression stats, and
the full CLI train → encode → decode flow.

## Tech stack

- Python 3.10+, standard library only — no runtime dependencies.
- `unittest` for tests; `pyproject.toml` declares a `bpe-tokenizer`
  console script for installed use.
