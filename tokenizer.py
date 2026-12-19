"""Two ways to cut a text into tokens:

    characters      one token per character
    word pieces     byte-pair encoding (BPE), written from scratch: start from the characters and
                    merge the most frequent pair of neighbours, again and again. Frequent words end
                    up as one token, rare words as a few pieces (prefix, root, ending).

A token is simply a piece of text, so decoding is joining them.
"""
import hashlib
import heapq
import json
import os
import re
import socket
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np
import torch

# merges never cross a word: a word keeps the space before it, a line break stays alone
WORDS = re.compile(r" ?[^\s]+|\s")


class Tokenizer:

    def __init__(self, tokens, merges=()):
        self.tokens = list(tokens)                              # token number -> text
        self.merges = [tuple(m) for m in merges]                # pairs of token numbers, in the order learned
        self.index = {t: i for i, t in enumerate(self.tokens)}
        first = len(self.tokens) - len(self.merges)             # the characters come first, then one token per merge
        self.rank = {pair: first + i for i, pair in enumerate(self.merges)}
        self.characters = set(self.tokens[:first])
        self.cache = {}

    def __len__(self):
        return len(self.tokens)

    @classmethod
    def for_characters(cls, text):
        return cls(sorted(set(text)))

    @classmethod
    def train(cls, text, vocab_size, verbose=True):
        """Learn the merges. Only the distinct words matter, each weighted by its number of occurrences"""
        tokens = sorted(set(text))
        index = {c: i for i, c in enumerate(tokens)}
        counts = Counter(WORDS.findall(text))
        words = [[index[c] for c in w] for w in counts]
        freq = list(counts.values())

        pairs, where = Counter(), defaultdict(set)              # frequency of each pair, and the words it is in
        for n, w in enumerate(words):
            for pair in zip(w, w[1:]):
                pairs[pair] += freq[n]
                where[pair].add(n)
        heap = [(-c, pair) for pair, c in pairs.items()]
        heapq.heapify(heap)

        merges = []
        while len(tokens) < vocab_size and heap:
            count, pair = heapq.heappop(heap)
            if -count != pairs.get(pair, 0):                    # outdated entry, its count has changed since
                continue
            if -count < 2:
                break
            new = len(tokens)
            tokens.append(tokens[pair[0]] + tokens[pair[1]])
            merges.append(pair)
            changed = set()
            for n in where.pop(pair):
                old = words[n]
                for p in zip(old, old[1:]):
                    pairs[p] -= freq[n]
                    changed.add(p)
                words[n] = w = merge(old, pair, new)
                for p in zip(w, w[1:]):
                    pairs[p] += freq[n]
                    where[p].add(n)
                    changed.add(p)
            del pairs[pair]
            for p in changed:
                if pairs.get(p, 0) > 0:
                    heapq.heappush(heap, (-pairs[p], p))
            if verbose and len(merges) % 1000 == 0:
                print(f"  {len(merges)} merges, last: {tokens[-1]!r} ({-count} times)", flush=True)
        return cls(tokens, merges)

    @classmethod
    def train_cached(cls, text, vocab_size, path):
        """Same, but reuse the file if it was learned from the same text"""
        path, digest = Path(path), hashlib.sha256(text.encode("utf-8")).hexdigest()
        if path.exists():
            saved = json.loads(path.read_text(encoding="utf-8"))
            if saved["text"] == digest and saved["vocab_size"] == vocab_size:
                return cls(saved["tokens"], saved["merges"])
        print(f"learning {vocab_size} word pieces...")
        tok = cls.train(text, vocab_size)
        # two trainings may do this at the same time: write apart, then move in one go
        tmp = path.with_name(f"{path.name}.{socket.gethostname()}.{os.getpid()}")
        tmp.write_text(json.dumps({"text": digest, "vocab_size": vocab_size, "tokens": tok.tokens,
                                   "merges": tok.merges}, ensure_ascii=False), encoding="utf-8")
        os.replace(tmp, path)
        return tok

    def encode_word(self, word):
        if word not in self.cache:
            ids = [self.index[c] for c in word]
            while len(ids) > 1:
                # apply the merge that was learned first
                best = min(zip(ids, ids[1:]), key=lambda p: self.rank.get(p, float("inf")))
                if best not in self.rank:
                    break
                ids = merge(ids, best, self.rank[best])
            self.cache[word] = ids
        return self.cache[word]

    def encode(self, text):
        """Text -> tensor of token numbers"""
        unknown = sorted(set(text) - self.characters)
        if unknown:
            raise SystemExit(f"the model has never seen these characters: {unknown}")
        if not self.merges:                                     # characters: a simple table, much faster
            codes = np.frombuffer(text.encode("utf-32-le"), dtype=np.uint32)
            table = np.zeros(max(map(ord, self.tokens)) + 1, dtype=np.int32)
            table[[ord(c) for c in self.tokens]] = np.arange(len(self.tokens))
            return torch.from_numpy(table[codes])
        ids = np.fromiter((i for w in WORDS.findall(text) for i in self.encode_word(w)), dtype=np.int32)
        return torch.from_numpy(ids)

    def decode(self, ids):
        return "".join(self.tokens[i] for i in ids)


def merge(ids, pair, new):
    """Replace every occurrence of the pair by the new token"""
    out, i = [], 0
    while i < len(ids):
        if i + 1 < len(ids) and (ids[i], ids[i + 1]) == pair:
            out.append(new)
            i += 2
        else:
            out.append(ids[i])
            i += 1
    return out
