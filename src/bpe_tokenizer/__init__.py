"""BytePair: a byte-level BPE tokenizer trainer and codec."""

from .model import BPETokenizer, ModelError

__all__ = ["BPETokenizer", "ModelError"]
__version__ = "1.0.0"
