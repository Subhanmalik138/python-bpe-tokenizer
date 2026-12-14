"""Command-line interface: train, encode, decode, inspect, demo."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

from .model import BPETokenizer, ModelError

DEMO_CORPUS = """\
Tokenizers turn text into numbers. A byte pair encoding tokenizer learns
which pairs of symbols appear together most often, merges them, and then
merges the next most frequent pair, again and again. Common words become
single tokens, rare words split into familiar pieces, and any text at all
can still be represented because the vocabulary starts with every byte.
Training a tokenizer on your own corpus teaches it the words, names, and
phrases that matter in your domain, so the same text costs fewer tokens.
""" * 6


def _read_inputs(paths: list[str]) -> str:
    if not paths:
        return sys.stdin.read()
    chunks = []
    for path in paths:
        if path == "-":
            chunks.append(sys.stdin.read())
        else:
            chunks.append(Path(path).read_text(encoding="utf-8"))
    return "".join(chunks)


def _cmd_train(args: argparse.Namespace) -> int:
    text = _read_inputs(args.files)
    tokenizer = BPETokenizer.train(
        [text],
        vocab_size=args.vocab_size,
        special_tokens=args.special or (),
        min_frequency=args.min_frequency,
    )
    tokenizer.save(args.out)
    summary = {
        "model": args.out,
        "vocab_size": tokenizer.vocab_size,
        "merges": len(tokenizer.merges),
        "special_tokens": list(tokenizer.special_tokens),
        "training": tokenizer.stats(text),
    }
    if args.json:
        print(json.dumps(summary, indent=2))
    else:
        print(f"model written to {args.out}")
        print(f"vocabulary: {summary['vocab_size']} tokens "
              f"({summary['merges']} merges, "
              f"{len(summary['special_tokens'])} special)")
        training = summary["training"]
        print(f"training corpus: {training['bytes']} bytes -> "
              f"{training['tokens']} tokens "
              f"({training['bytes_per_token']} bytes/token)")
    return 0


def _cmd_encode(args: argparse.Namespace) -> int:
    tokenizer = BPETokenizer.load(args.model)
    if args.file:
        text = Path(args.file).read_text(encoding="utf-8")
    elif args.text is not None:
        text = args.text
    else:
        text = sys.stdin.read()
    tokens = tokenizer.encode_to_tokens(
        text, allow_special_tokens=not args.no_special
    )
    ids = tokenizer.encode(text, allow_special_tokens=not args.no_special)
    if args.json:
        print(json.dumps({
            "ids": ids,
            "tokens": [t.decode("utf-8", errors="replace") for t in tokens],
            "count": len(ids),
        }, indent=2, ensure_ascii=False))
    else:
        print(" ".join(str(i) for i in ids))
        if args.show_tokens:
            print(" | ".join(t.decode("utf-8", errors="replace") for t in tokens))
    return 0


def _cmd_decode(args: argparse.Namespace) -> int:
    tokenizer = BPETokenizer.load(args.model)
    raw = " ".join(args.ids) if args.ids else sys.stdin.read()
    fields = raw.replace(",", " ").split()
    try:
        ids = [int(field) for field in fields]
    except ValueError as exc:
        raise ModelError(f"token ids must be integers: {exc}") from exc
    sys.stdout.write(tokenizer.decode(ids, errors=args.errors))
    return 0


def _cmd_inspect(args: argparse.Namespace) -> int:
    tokenizer = BPETokenizer.load(args.model)
    longest = sorted(
        (tokenizer.token_bytes(i) for i in range(tokenizer.vocab_size)),
        key=len,
        reverse=True,
    )[:10]
    report: dict = {
        "vocab_size": tokenizer.vocab_size,
        "merges": len(tokenizer.merges),
        "special_tokens": list(tokenizer.special_tokens),
        "longest_tokens": [t.decode("utf-8", errors="replace") for t in longest],
    }
    if args.sample_file:
        sample = Path(args.sample_file).read_text(encoding="utf-8")
        report["sample"] = tokenizer.stats(sample)
    if args.json:
        print(json.dumps(report, indent=2, ensure_ascii=False))
    else:
        print(f"vocabulary: {report['vocab_size']} tokens "
              f"({report['merges']} merges)")
        print(f"special tokens: {report['special_tokens'] or 'none'}")
        print("longest tokens: " + ", ".join(repr(t) for t in report["longest_tokens"]))
        if "sample" in report:
            sample = report["sample"]
            print(f"sample: {sample['bytes']} bytes -> {sample['tokens']} tokens "
                  f"({sample['bytes_per_token']} bytes/token)")
    return 0


def _cmd_demo(_args: argparse.Namespace) -> int:
    tokenizer = BPETokenizer.train(
        [DEMO_CORPUS], vocab_size=384, special_tokens=["<|endoftext|>"]
    )
    sentence = "Tokenizers learn the words that matter.<|endoftext|>"
    ids = tokenizer.encode(sentence)
    tokens = tokenizer.encode_to_tokens(sentence)
    print(f"trained vocabulary: {tokenizer.vocab_size} tokens "
          f"({len(tokenizer.merges)} merges)")
    print(f"text:   {sentence}")
    print("tokens: " + " | ".join(t.decode("utf-8", errors="replace") for t in tokens))
    print(f"ids:    {' '.join(str(i) for i in ids)}")
    print(f"round-trip ok: {tokenizer.decode(ids) == sentence}")
    return 0


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="bpe-tokenizer",
        description="Train and use a byte-level BPE tokenizer.",
    )
    sub = parser.add_subparsers(dest="command", required=True)

    train = sub.add_parser("train", help="train a model on text files or stdin")
    train.add_argument("files", nargs="*", help="UTF-8 text files (default: stdin)")
    train.add_argument("--vocab-size", type=int, default=512)
    train.add_argument("--min-frequency", type=int, default=2)
    train.add_argument("--special", action="append", metavar="TOKEN",
                       help="special token to reserve (repeatable)")
    train.add_argument("--out", default="model.json", help="model output path")
    train.add_argument("--json", action="store_true")
    train.set_defaults(func=_cmd_train)

    encode = sub.add_parser("encode", help="encode text to token ids")
    encode.add_argument("--model", required=True)
    encode.add_argument("text", nargs="?", help="text to encode (default: stdin)")
    encode.add_argument("--file", help="read text from this file instead")
    encode.add_argument("--show-tokens", action="store_true")
    encode.add_argument("--no-special", action="store_true",
                        help="treat special-token text as ordinary characters")
    encode.add_argument("--json", action="store_true")
    encode.set_defaults(func=_cmd_encode)

    decode = sub.add_parser("decode", help="decode token ids back to text")
    decode.add_argument("--model", required=True)
    decode.add_argument("ids", nargs="*", help="token ids (default: stdin)")
    decode.add_argument("--errors", choices=["strict", "replace"], default="strict")
    decode.set_defaults(func=_cmd_decode)

    inspect = sub.add_parser("inspect", help="summarize a trained model")
    inspect.add_argument("--model", required=True)
    inspect.add_argument("--sample-file", help="also report compression on this file")
    inspect.add_argument("--json", action="store_true")
    inspect.set_defaults(func=_cmd_inspect)

    demo = sub.add_parser("demo", help="train a tiny model and show a round-trip")
    demo.set_defaults(func=_cmd_demo)
    return parser


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    try:
        return args.func(args)
    except (ModelError, OSError, UnicodeDecodeError) as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 2


if __name__ == "__main__":
    raise SystemExit(main())
