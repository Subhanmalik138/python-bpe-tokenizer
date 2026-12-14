"""Byte-level Byte Pair Encoding (BPE) tokenizer.

The vocabulary starts as the 256 possible single bytes, so any Unicode
text can be encoded with no unknown-token fallback.  Training repeatedly
merges the most frequent adjacent pair of symbols inside pre-tokens
(words, whitespace runs, and punctuation runs) until the requested
vocabulary size is reached.  Encoding replays those merges in rank
order; decoding concatenates token bytes and decodes UTF-8.

Special tokens (for example ``<|endoftext|>``) are matched atomically
before pre-tokenization, are never produced by a merge, and occupy the
ids immediately after the 256 byte tokens.
"""

from __future__ import annotations

import json
import os
import re
import tempfile
from collections import Counter
from pathlib import Path
from typing import Iterable, Sequence

MODEL_FORMAT = "bytepair-bpe"
MODEL_VERSION = 1
BASE_VOCAB_SIZE = 256

# Words, whitespace runs, and punctuation/symbol runs.  Merges never
# cross these boundaries, which keeps tokens from gluing unrelated
# words together while still learning common subwords and spacing.
_PRETOKEN_RE = re.compile(r"\s+|\w+|[^\w\s]+", re.UNICODE)

Pair = tuple[bytes, bytes]


class ModelError(ValueError):
    """Raised when a tokenizer model or its serialized form is invalid."""


def _merge_symbols(symbols: Sequence[bytes], pair: Pair) -> tuple[bytes, ...]:
    """Return ``symbols`` with every non-overlapping ``pair`` merged."""
    merged: list[bytes] = []
    i = 0
    first, second = pair
    while i < len(symbols):
        if i + 1 < len(symbols) and symbols[i] == first and symbols[i + 1] == second:
            merged.append(first + second)
            i += 2
        else:
            merged.append(symbols[i])
            i += 1
    return tuple(merged)


class BPETokenizer:
    """An immutable trained BPE model: merges plus special tokens."""

    def __init__(
        self,
        merges: Sequence[Pair] = (),
        special_tokens: Sequence[str] = (),
    ) -> None:
        specials = tuple(special_tokens)
        if len(set(specials)) != len(specials):
            raise ModelError("special tokens must be unique")
        special_bytes: list[bytes] = []
        for token in specials:
            if not isinstance(token, str) or not token:
                raise ModelError("special tokens must be non-empty strings")
            raw = token.encode("utf-8")
            if len(raw) == 1:
                raise ModelError(
                    f"special token {token!r} collides with a single-byte token"
                )
            special_bytes.append(raw)
        if len(set(special_bytes)) != len(special_bytes):
            raise ModelError("special tokens must be unique")

        known: set[bytes] = {bytes([b]) for b in range(BASE_VOCAB_SIZE)}
        checked_merges: list[Pair] = []
        for pair in merges:
            if (
                not isinstance(pair, tuple)
                or len(pair) != 2
                or not all(isinstance(part, bytes) and part for part in pair)
            ):
                raise ModelError(f"invalid merge pair: {pair!r}")
            first, second = pair
            for part in pair:
                if part not in known:
                    raise ModelError(
                        "merge component is not a byte token or an earlier "
                        f"merge result: {part!r}"
                    )
            combined = first + second
            if combined in known:
                raise ModelError(f"merge result already in vocabulary: {combined!r}")
            if combined in special_bytes:
                raise ModelError(
                    f"merge result collides with a special token: {combined!r}"
                )
            known.add(combined)
            checked_merges.append(pair)

        self._merges = tuple(checked_merges)
        self._special_tokens = specials
        self._special_bytes = tuple(special_bytes)
        self._ranks: dict[Pair, int] = {pair: i for i, pair in enumerate(self._merges)}

        vocab: list[bytes] = [bytes([b]) for b in range(BASE_VOCAB_SIZE)]
        vocab.extend(special_bytes)
        vocab.extend(first + second for first, second in self._merges)
        self._vocab = tuple(vocab)
        self._token_to_id = {token: i for i, token in enumerate(self._vocab)}

        if specials:
            # Longest first so overlapping specials match greedily.
            ordered = sorted(specials, key=len, reverse=True)
            self._special_re: re.Pattern[str] | None = re.compile(
                "(" + "|".join(re.escape(t) for t in ordered) + ")"
            )
        else:
            self._special_re = None
        self._encode_cache: dict[bytes, tuple[bytes, ...]] = {}

    # -- introspection ----------------------------------------------------

    @property
    def merges(self) -> tuple[Pair, ...]:
        return self._merges

    @property
    def special_tokens(self) -> tuple[str, ...]:
        return self._special_tokens

    @property
    def vocab_size(self) -> int:
        return len(self._vocab)

    def token_bytes(self, token_id: int) -> bytes:
        if isinstance(token_id, bool) or not isinstance(token_id, int):
            raise ModelError(f"token id must be an int, got {token_id!r}")
        if not 0 <= token_id < len(self._vocab):
            raise ModelError(
                f"token id {token_id} out of range 0..{len(self._vocab) - 1}"
            )
        return self._vocab[token_id]

    def is_special_id(self, token_id: int) -> bool:
        return BASE_VOCAB_SIZE <= token_id < BASE_VOCAB_SIZE + len(self._special_tokens)

    # -- training -----------------------------------------------------------

    @classmethod
    def train(
        cls,
        texts: Iterable[str],
        vocab_size: int,
        special_tokens: Sequence[str] = (),
        min_frequency: int = 2,
    ) -> "BPETokenizer":
        """Train merges on ``texts`` up to ``vocab_size`` total tokens.

        Pair counts are weighted by pre-token frequency, so the corpus
        is reduced to a word-frequency table before the merge loop.
        Ties are broken by choosing the lexicographically smallest pair,
        which makes training fully deterministic for a given corpus.
        Training stops early when no pair reaches ``min_frequency``.
        """
        specials = tuple(special_tokens)
        # Validate specials/vocab size up front via a throwaway model.
        cls((), specials)
        minimum = BASE_VOCAB_SIZE + len(specials)
        if isinstance(vocab_size, bool) or not isinstance(vocab_size, int):
            raise ModelError("vocab_size must be an int")
        if vocab_size < minimum:
            raise ModelError(
                f"vocab_size must be at least {minimum} "
                f"(256 bytes + {len(specials)} special tokens)"
            )
        if min_frequency < 1:
            raise ModelError("min_frequency must be at least 1")

        special_re = None
        if specials:
            ordered = sorted(specials, key=len, reverse=True)
            special_re = re.compile("(" + "|".join(re.escape(t) for t in ordered) + ")")

        frequencies: Counter[bytes] = Counter()
        for text in texts:
            if not isinstance(text, str):
                raise ModelError("training texts must be strings")
            segments = [text]
            if special_re is not None:
                segments = [
                    part for part in special_re.split(text) if part not in specials
                ]
            for segment in segments:
                for match in _PRETOKEN_RE.finditer(segment):
                    frequencies[match.group().encode("utf-8")] += 1

        # Each distinct pre-token as a tuple of byte symbols, with weight.
        words: dict[tuple[bytes, ...], int] = {
            tuple(bytes([b]) for b in raw): count
            for raw, count in frequencies.items()
        }
        special_byte_set = {t.encode("utf-8") for t in specials}
        merges: list[Pair] = []
        banned: set[Pair] = set()

        while minimum + len(merges) < vocab_size:
            pair_counts: Counter[Pair] = Counter()
            for symbols, count in words.items():
                for pair in zip(symbols, symbols[1:]):
                    if pair not in banned:
                        pair_counts[pair] += count
            if not pair_counts:
                break
            best_pair, best_count = min(
                pair_counts.items(), key=lambda item: (-item[1], item[0])
            )
            if best_count < min_frequency:
                break
            if best_pair[0] + best_pair[1] in special_byte_set:
                banned.add(best_pair)
                continue
            merges.append(best_pair)
            words = {
                _merge_symbols(symbols, best_pair): count
                for symbols, count in words.items()
            }

        return cls(merges, specials)

    # -- encoding / decoding ------------------------------------------------

    def _encode_pretoken(self, raw: bytes) -> tuple[bytes, ...]:
        cached = self._encode_cache.get(raw)
        if cached is not None:
            return cached
        symbols: tuple[bytes, ...] = tuple(bytes([b]) for b in raw)
        while len(symbols) > 1:
            best_pair: Pair | None = None
            best_rank: int | None = None
            for pair in zip(symbols, symbols[1:]):
                rank = self._ranks.get(pair)
                if rank is not None and (best_rank is None or rank < best_rank):
                    best_pair, best_rank = pair, rank
            if best_pair is None:
                break
            symbols = _merge_symbols(symbols, best_pair)
        self._encode_cache[raw] = symbols
        return symbols

    def encode_to_tokens(
        self, text: str, *, allow_special_tokens: bool = True
    ) -> list[bytes]:
        """Encode ``text`` to a list of token byte strings."""
        if not isinstance(text, str):
            raise ModelError("text to encode must be a string")
        if allow_special_tokens and self._special_re is not None:
            segments = self._special_re.split(text)
        else:
            segments = [text]
        tokens: list[bytes] = []
        for segment in segments:
            if not segment:
                continue
            if allow_special_tokens and segment in self._special_tokens:
                tokens.append(segment.encode("utf-8"))
                continue
            for match in _PRETOKEN_RE.finditer(segment):
                tokens.extend(self._encode_pretoken(match.group().encode("utf-8")))
        return tokens

    def encode(self, text: str, *, allow_special_tokens: bool = True) -> list[int]:
        """Encode ``text`` to token ids."""
        return [
            self._token_to_id[token]
            for token in self.encode_to_tokens(
                text, allow_special_tokens=allow_special_tokens
            )
        ]

    def decode(self, token_ids: Iterable[int], *, errors: str = "strict") -> str:
        """Decode token ids back to text.

        ``errors`` is passed to the UTF-8 decoder; the default
        ``"strict"`` raises on id sequences that split a multi-byte
        character, ``"replace"`` substitutes U+FFFD instead.
        """
        raw = b"".join(self.token_bytes(token_id) for token_id in token_ids)
        return raw.decode("utf-8", errors=errors)

    def stats(self, text: str) -> dict[str, float | int]:
        """Compression statistics for encoding ``text`` with this model."""
        ids = self.encode(text)
        byte_count = len(text.encode("utf-8"))
        token_count = len(ids)
        return {
            "chars": len(text),
            "bytes": byte_count,
            "tokens": token_count,
            "unique_tokens": len(set(ids)),
            "special_tokens": sum(1 for i in ids if self.is_special_id(i)),
            "bytes_per_token": round(byte_count / token_count, 4) if token_count else 0.0,
            "chars_per_token": round(len(text) / token_count, 4) if token_count else 0.0,
        }

    # -- persistence ----------------------------------------------------------

    def to_dict(self) -> dict:
        return {
            "format": MODEL_FORMAT,
            "version": MODEL_VERSION,
            "special_tokens": list(self._special_tokens),
            # Hex keeps arbitrary byte merges readable and JSON-safe.
            "merges": [[first.hex(), second.hex()] for first, second in self._merges],
        }

    @classmethod
    def from_dict(cls, data: object) -> "BPETokenizer":
        if not isinstance(data, dict):
            raise ModelError("model file must contain a JSON object")
        if data.get("format") != MODEL_FORMAT:
            raise ModelError(f"unrecognized model format: {data.get('format')!r}")
        if data.get("version") != MODEL_VERSION:
            raise ModelError(f"unsupported model version: {data.get('version')!r}")
        specials = data.get("special_tokens")
        raw_merges = data.get("merges")
        if not isinstance(specials, list) or not all(
            isinstance(t, str) for t in specials
        ):
            raise ModelError("special_tokens must be a list of strings")
        if not isinstance(raw_merges, list):
            raise ModelError("merges must be a list of [hex, hex] pairs")
        merges: list[Pair] = []
        for entry in raw_merges:
            if (
                not isinstance(entry, list)
                or len(entry) != 2
                or not all(isinstance(part, str) for part in entry)
            ):
                raise ModelError(f"invalid merge entry: {entry!r}")
            try:
                merges.append((bytes.fromhex(entry[0]), bytes.fromhex(entry[1])))
            except ValueError as exc:
                raise ModelError(f"invalid hex in merge entry: {entry!r}") from exc
        return cls(merges, specials)

    def save(self, path: str | Path) -> None:
        """Write the model as JSON, atomically replacing any existing file."""
        target = Path(path)
        payload = json.dumps(self.to_dict(), indent=2, ensure_ascii=False) + "\n"
        fd, tmp_name = tempfile.mkstemp(
            dir=str(target.parent), prefix=target.name + ".", suffix=".tmp"
        )
        try:
            with os.fdopen(fd, "w", encoding="utf-8") as handle:
                handle.write(payload)
            os.replace(tmp_name, target)
        except BaseException:
            try:
                os.unlink(tmp_name)
            except OSError:
                pass
            raise

    @classmethod
    def load(cls, path: str | Path) -> "BPETokenizer":
        with open(path, encoding="utf-8") as handle:
            try:
                data = json.load(handle)
            except json.JSONDecodeError as exc:
                raise ModelError(f"model file is not valid JSON: {exc}") from exc
        return cls.from_dict(data)
