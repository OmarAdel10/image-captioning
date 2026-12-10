"""Vocabulary construction and caption tokenization."""

from __future__ import annotations

import json
import re
from collections import Counter
from pathlib import Path

PAD_TOKEN = "<pad>"
START_TOKEN = "<start>"
END_TOKEN = "<end>"
UNK_TOKEN = "<unk>"
SPECIAL_TOKENS = [PAD_TOKEN, START_TOKEN, END_TOKEN, UNK_TOKEN]
SPECIAL_INDICES = {token: index for index, token in enumerate(SPECIAL_TOKENS)}

_CLEAN_PATTERN = re.compile(r"[^a-z']+")


def clean_caption(caption: str) -> str:
    """Lowercase, drop punctuation/digits, and collapse whitespace."""
    text = caption.lower().replace("-", " ")
    text = _CLEAN_PATTERN.sub(" ", text)
    return " ".join(text.split())


class Tokenizer:
    """Maps words to indices with fixed special tokens."""

    def __init__(self, word2idx: dict[str, int]) -> None:
        self.word2idx = dict(word2idx)
        self.idx2word = {index: word for word, index in self.word2idx.items()}

    @property
    def pad_idx(self) -> int:
        return SPECIAL_INDICES[PAD_TOKEN]

    @property
    def start_idx(self) -> int:
        return SPECIAL_INDICES[START_TOKEN]

    @property
    def end_idx(self) -> int:
        return SPECIAL_INDICES[END_TOKEN]

    @property
    def unk_idx(self) -> int:
        return SPECIAL_INDICES[UNK_TOKEN]

    @property
    def vocab_size(self) -> int:
        return len(self.word2idx)

    @classmethod
    def build(cls, captions: list[str], min_freq: int = 5) -> Tokenizer:
        counter: Counter[str] = Counter()
        for caption in captions:
            counter.update(clean_caption(caption).split())

        word2idx = {token: index for index, token in enumerate(SPECIAL_TOKENS)}
        for word, freq in counter.most_common():
            if freq >= min_freq:
                word2idx[word] = len(word2idx)
        return cls(word2idx)

    def encode(self, caption: str, max_len: int = 20) -> list[int]:
        words = clean_caption(caption).split()[:max_len]
        ids = [self.start_idx]
        ids.extend(self.word2idx.get(word, self.unk_idx) for word in words)
        ids.append(self.end_idx)
        return ids

    def decode(self, ids: list[int], skip_special: bool = True) -> str:
        words: list[str] = []
        for index in ids:
            word = self.idx2word.get(int(index), UNK_TOKEN)
            if word == END_TOKEN:
                break
            if skip_special and word in SPECIAL_TOKENS:
                continue
            words.append(word)
        return " ".join(words)

    def save(self, path: Path) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(self.word2idx, indent=2), encoding="utf-8")

    @classmethod
    def load(cls, path: Path) -> Tokenizer:
        return cls(json.loads(path.read_text(encoding="utf-8")))
