"""GPT-2's BPE tokenizer, implemented from its published vocab and merges.

Loads OpenAI's vocab.json + merges.txt directly; the only nonobvious part is
the reversible byte-to-unicode table GPT-2 uses so every byte is a printable
character in the merge alphabet.
"""

import json
from functools import lru_cache
from pathlib import Path

import regex

PAT = regex.compile(
    r"""'(?:[sdmt]|ll|ve|re)| ?\p{L}+| ?\p{N}+| ?[^\s\p{L}\p{N}]+|\s+(?!\S)|\s+"""
)


@lru_cache()
def bytes_to_unicode():
    bs = (list(range(ord("!"), ord("~") + 1)) + list(range(ord("¡"), ord("¬") + 1))
          + list(range(ord("®"), ord("ÿ") + 1)))
    cs = bs[:]
    n = 0
    for b in range(256):
        if b not in bs:
            bs.append(b)
            cs.append(256 + n)
            n += 1
    return dict(zip(bs, map(chr, cs)))


class GPT2Tokenizer:
    def __init__(self, data_dir):
        data_dir = Path(data_dir)
        self.encoder = json.loads((data_dir / "vocab.json").read_text())
        self.decoder = {v: k for k, v in self.encoder.items()}
        merges = (data_dir / "merges.txt").read_text().split("\n")[1:]
        self.ranks = {tuple(m.split()): i for i, m in enumerate(merges) if m}
        self.byte_enc = bytes_to_unicode()
        self.byte_dec = {v: k for k, v in self.byte_enc.items()}
        self.cache = {}
        self.eot = self.encoder["<|endoftext|>"]

    def _bpe(self, token):
        if token in self.cache:
            return self.cache[token]
        parts = list(token)
        while len(parts) > 1:
            pairs = [(self.ranks.get(p, 1 << 60), i)
                     for i, p in enumerate(zip(parts, parts[1:]))]
            rank, i = min(pairs)
            if rank == 1 << 60:
                break
            parts[i : i + 2] = [parts[i] + parts[i + 1]]
        self.cache[token] = parts
        return parts

    def encode(self, text):
        ids = []
        for m in PAT.finditer(text):
            token = "".join(self.byte_enc[b] for b in m.group().encode("utf-8"))
            ids.extend(self.encoder[p] for p in self._bpe(token))
        return ids

    def decode(self, ids):
        text = "".join(self.decoder[i] for i in ids)
        return bytes(self.byte_dec[c] for c in text).decode("utf-8", errors="replace")
