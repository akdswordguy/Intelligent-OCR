"""Word trigram language model (interpolated modified Kneser-Ney), numpy only.

Built by ``scripts/build_ngram_lm.py`` from allowed text only (IAM train
transcripts, WikiText-103 train); never from LOB or IAM validation/test text.
The same model serves Phase 3 n-best rescoring (``log_prob``) and B2
autocorrect suggestions (``in_vocab``, ``unigram_log_prob``, ``window_log_prob``).

Storage is ARPA-like: every kept n-gram has its interpolated log-probability,
and every kept context has its backoff weight, so a query is
``log P(w|u v) = tri(u v w)`` if kept, else ``bow(u v) + log P(w|v)``, and
``log P(w|v) = bi(v w)`` if kept, else ``bow(v) + log P1(w)``. Arrays are
sorted int64 keys (21 bits per word id) searched with ``np.searchsorted`` and
saved as ``.npy`` files, so the app can memory-map them. All log-probabilities
are natural logs.

Words below the build's minimum count map to ``<unk>``. An out-of-vocabulary
word scores ``log P(<unk>|context) - log(unk_types)``: the ``<unk>`` mass is
shared among the rare words it stands for, so an unknown misreading never
looks likelier than a real rare word.
"""

from __future__ import annotations

import html
import json
import re
import tempfile
from collections.abc import Iterable, Sequence
from pathlib import Path

import numpy as np

UNK = "<unk>"
BITS = 21
MASK = (1 << BITS) - 1
MAX_VOCAB = 1 << BITS
SEPARATOR = np.uint32(0xFFFFFFFF)
ARRAYS = ("log_p1", "log_bow1", "bi_keys", "bi_logp", "ctx_keys", "ctx_logbow", "tri_keys", "tri_logp")

_WIKITEXT_MARKERS = re.compile(r" @([-,.])@ ")
_NOT = re.compile(r"(\w)n't\b")
_TOKEN = re.compile(r"n't|'(?:s|re|ve|ll|d|m)\b|\w+|[^\w\s]")


def tokenize(text: str) -> list[str]:
    """Lowercased word tokens shared by IAM text, WikiText and OCR output.

    Punctuation marks are separate tokens and clitics split the way WikiText
    does (``don't`` -> ``do n't``, ``it's`` -> ``it 's``; a quote mark stays
    separate: ``'To`` -> ``' to``), so both corpora and
    OCR hypotheses tokenize alike. WikiText's ``@-@``, ``@,@`` and ``@.@``
    markers become plain ``-``, ``,`` and ``.``.
    """
    text = _WIKITEXT_MARKERS.sub(r"\1", html.unescape(str(text)).lower())
    return _TOKEN.findall(_NOT.sub(r"\1 n't", text))


def _key2(first: np.ndarray, second: np.ndarray) -> np.ndarray:
    return (first.astype(np.int64) << BITS) | second.astype(np.int64)


def _key3(first: np.ndarray, second: np.ndarray, third: np.ndarray) -> np.ndarray:
    return (first.astype(np.int64) << (2 * BITS)) | (second.astype(np.int64) << BITS) | third.astype(np.int64)


def _lookup(keys: np.ndarray, values: np.ndarray, query: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Values for ``query`` keys found in sorted ``keys``, and a found mask."""
    if len(keys) == 0:
        return np.zeros(len(query), dtype=np.float32), np.zeros(len(query), dtype=bool)
    index = np.minimum(np.searchsorted(keys, query), len(keys) - 1)
    found = keys[index] == query
    return np.where(found, values[index], 0.0), found


def _discounts(count_of_counts: np.ndarray) -> np.ndarray:
    """Modified Kneser-Ney discounts D1, D2, D3+ (Chen and Goodman) from n1..n4."""
    n1, n2, n3, n4 = (max(1, int(count_of_counts[i])) for i in range(1, 5))
    y = n1 / (n1 + 2 * n2)
    return np.clip(np.array([0.0, 1 - 2 * y * n2 / n1, 2 - 3 * y * n3 / n2, 3 - 4 * y * n4 / n3]), 0.05, None)


def _group_stats(group_keys: np.ndarray, counts: np.ndarray, discounts: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """For sorted ``group_keys``: unique groups, start index per item's group, totals and interpolation weight gamma."""
    groups, starts, inverse = np.unique(group_keys, return_index=True, return_inverse=True)
    totals = np.add.reduceat(counts, starts).astype(np.float64)
    mass = sum(discounts[k] * np.add.reduceat((np.minimum(counts, 3) == k).astype(np.float64), starts) for k in (1, 2, 3))
    return groups, inverse, totals, mass / totals


class NGramLM:
    """A trigram model loaded from a directory written by ``build``."""

    def __init__(self, directory: str | Path, *, mmap: bool = True):
        self.directory = Path(directory)
        self.meta = json.loads((self.directory / "meta.json").read_text(encoding="utf-8"))
        words = json.loads((self.directory / "vocab.json").read_text(encoding="utf-8"))
        self.words = words
        self.index = {word: i for i, word in enumerate(words)}
        self.unk_id = self.index[UNK]
        self.oov_penalty = float(np.log(max(1, int(self.meta["unk_types"]))))
        mode = "r" if mmap else None
        for name in ARRAYS:
            setattr(self, name, np.load(self.directory / f"{name}.npy", mmap_mode=mode))

    # --- queries -----------------------------------------------------------
    def ids(self, tokens: Sequence[str]) -> np.ndarray:
        return np.array([self.index.get(token, self.unk_id) for token in tokens], dtype=np.int64)

    def token_log_probs(self, tokens: Sequence[str]) -> np.ndarray:
        """Natural-log probability of each token given the (up to two) tokens before it in ``tokens``."""
        ids = self.ids(tokens)
        n = len(ids)
        if n == 0:
            return np.zeros(0)
        result = self.log_p1[ids].astype(np.float64)
        if n > 1:
            v, w = ids[:-1], ids[1:]
            bigram, found = _lookup(self.bi_keys, self.bi_logp, _key2(v, w))
            result[1:] = np.where(found, bigram, self.log_bow1[v] + result[1:])
        if n > 2:
            u, v, w = ids[:-2], ids[1:-1], ids[2:]
            trigram, found3 = _lookup(self.tri_keys, self.tri_logp, _key3(u, v, w))
            backoff, _ = _lookup(self.ctx_keys, self.ctx_logbow, _key2(u, v))
            result[2:] = np.where(found3, trigram, backoff + result[2:])
        return result - np.where(ids == self.unk_id, self.oov_penalty, 0.0)

    def log_prob(self, text: str) -> float:
        """Total natural-log probability of one line (no sentence-boundary tokens: IAM lines are fragments)."""
        return float(self.token_log_probs(tokenize(text)).sum())

    # --- B2 autocorrect helpers ---------------------------------------------
    def in_vocab(self, word: str) -> bool:
        return word.lower() in self.index and word.lower() != UNK

    def unigram_log_prob(self, word: str) -> float:
        return float(self.token_log_probs([word.lower()])[0])

    def unigram_log_probs(self, words: Sequence[str]) -> np.ndarray:
        """Every word's unigram log-probability in one pass (ranking the whole vocabulary is 300k calls otherwise)."""
        ids = self.ids([word.lower() for word in words])
        return self.log_p1[ids].astype(np.float64) - np.where(ids == self.unk_id, self.oov_penalty, 0.0)

    def window_log_prob(self, left: Sequence[str], middle: Sequence[str], right: Sequence[str] = ()) -> float:
        """Score of ``middle`` in context: its tokens plus the next two ``right`` tokens, given two ``left`` tokens.

        Compare candidate corrections for one word with the same ``left`` and ``right``.
        """
        left, right = list(left)[-2:], list(right)[:2]
        return float(self.token_log_probs(left + list(middle) + right)[len(left):].sum())


class MixtureLM:
    """Token-level linear interpolation of component models: P = sum_k weight_k P_k."""

    def __init__(self, models: Sequence[NGramLM], weights: Sequence[float]):
        if len(models) != len(weights) or not np.isclose(sum(weights), 1.0):
            raise ValueError("Need one weight per model, summing to 1.")
        self.models, self.weights = list(models), np.asarray(weights, dtype=np.float64)

    def token_log_probs(self, tokens: Sequence[str]) -> np.ndarray:
        stacked = np.stack([model.token_log_probs(tokens) for model in self.models])
        with np.errstate(divide="ignore"):
            return np.logaddexp.reduce(stacked + np.log(self.weights)[:, None], axis=0)

    def log_prob(self, text: str) -> float:
        return float(self.token_log_probs(tokenize(text)).sum())

    def in_vocab(self, word: str) -> bool:
        return any(model.in_vocab(word) for model in self.models)

    def unigram_log_prob(self, word: str) -> float:
        return float(self.token_log_probs([word.lower()])[0])

    def unigram_log_probs(self, words: Sequence[str]) -> np.ndarray:
        stacked = np.stack([model.unigram_log_probs(words) for model in self.models])
        with np.errstate(divide="ignore"):
            return np.logaddexp.reduce(stacked + np.log(self.weights)[:, None], axis=0)

    def window_log_prob(self, left: Sequence[str], middle: Sequence[str], right: Sequence[str] = ()) -> float:
        left, right = list(left)[-2:], list(right)[:2]
        return float(self.token_log_probs(left + list(middle) + right)[len(left):].sum())


# --- building --------------------------------------------------------------------
def build(
    segments: Iterable[str],
    output_dir: str | Path,
    *,
    min_word_count: int = 2,
    min_trigram_count: int = 2,
    min_bigram_count: int = 1,
    buckets: int = 16,
    chunk_tokens: int = 8_000_000,
    meta: dict[str, object] | None = None,
    progress: bool = False,
) -> dict[str, object]:
    """Count trigrams over ``segments`` (running text; n-grams never cross segments) and save the model.

    Memory stays bounded: trigram keys are spilled to ``buckets`` temporary
    files by middle word, and each bucket holds every context and continuation
    count that its own trigrams need. ``min_trigram_count`` / ``min_bigram_count``
    prune stored n-grams (the bigram threshold applies to continuation counts);
    pruned ones are scored through backoff.
    """
    output_dir = Path(output_dir)
    if output_dir.exists():
        raise FileExistsError(f"Refusing to overwrite: {output_dir}")
    output_dir.parent.mkdir(parents=True, exist_ok=True)

    # Pass 1: tokenize once into a uint32 id stream (provisional ids, separators between segments).
    from array import array

    provisional: dict[str, int] = {}
    stream = array("I")
    segment_count = 0
    for segment in segments:
        tokens = tokenize(segment)
        if not tokens:
            continue
        stream.extend(provisional.setdefault(token, len(provisional)) for token in tokens)
        stream.append(int(SEPARATOR))
        segment_count += 1
        if progress and segment_count % 200_000 == 0:
            print(f"tokenized {segment_count} segments, {len(stream)} tokens", flush=True)
    ids = np.frombuffer(stream, dtype=np.uint32)
    is_token = ids != SEPARATOR
    counts = np.bincount(ids[is_token], minlength=len(provisional))

    # Final vocabulary by frequency; rare words become <unk> (the last id).
    order = np.argsort(-counts, kind="stable")
    kept = order[counts[order] >= min_word_count]
    if len(kept) + 1 >= MAX_VOCAB:
        raise ValueError("Vocabulary too large for 21-bit ids; raise min_word_count.")
    words_by_id = list(provisional)
    vocab = [words_by_id[i] for i in kept] + [UNK]
    unk_id = len(vocab) - 1
    remap = np.full(len(provisional), unk_id, dtype=np.uint32)
    remap[kept] = np.arange(len(kept), dtype=np.uint32)
    unk_types = int(len(provisional) - len(kept))
    final = np.empty_like(ids)
    for start in range(0, len(ids), chunk_tokens):
        part = ids[start:start + chunk_tokens]
        final[start:start + chunk_tokens] = np.where(part != SEPARATOR, remap[np.where(part != SEPARATOR, part, 0)], SEPARATOR)
    del ids, stream, is_token, remap
    vocab_size = len(vocab)
    total_tokens = int(counts.sum())

    with tempfile.TemporaryDirectory(dir=output_dir.parent) as scratch:
        scratch = Path(scratch)
        # Pass 2: spill trigram keys to buckets by middle word.
        for start in range(0, len(final) - 2, chunk_tokens):
            window = final[start:min(len(final), start + chunk_tokens + 2)]
            u, v, w = window[:-2], window[1:-1], window[2:]
            valid = (u != SEPARATOR) & (v != SEPARATOR) & (w != SEPARATOR)
            u, v, w = u[valid], v[valid], w[valid]
            keys = _key3(u, v, w)
            bucket_of = (v % buckets).astype(np.int64)
            for b in range(buckets):
                with (scratch / f"tri_{b}.bin").open("ab") as handle:
                    keys[bucket_of == b].tofile(handle)
        del final

        # Pass 3: unique trigrams per bucket; count-of-counts; continuation counts.
        tri_coc = np.zeros(6, dtype=np.int64)
        bi_coc = np.zeros(6, dtype=np.int64)
        continuation1 = np.zeros(vocab_size, dtype=np.int64)  # N1+(. w)
        for b in range(buckets):
            path = scratch / f"tri_{b}.bin"
            keys = np.fromfile(path, dtype=np.int64) if path.exists() else np.zeros(0, dtype=np.int64)
            types, tri_counts = np.unique(keys, return_counts=True)
            del keys
            suffix_types, suffix_counts = np.unique(types & ((1 << 2 * BITS) - 1), return_counts=True)
            np.save(scratch / f"types_{b}.npy", types)
            np.save(scratch / f"counts_{b}.npy", tri_counts.astype(np.int64))
            np.save(scratch / f"sfx_{b}.npy", suffix_types)
            np.save(scratch / f"sfxc_{b}.npy", suffix_counts.astype(np.int64))
            tri_coc += np.bincount(np.minimum(tri_counts, 5), minlength=6)[:6]
            bi_coc += np.bincount(np.minimum(suffix_counts, 5), minlength=6)[:6]
            continuation1 += np.bincount(suffix_types & MASK, minlength=vocab_size)
            if progress:
                print(f"bucket {b}: {len(types)} trigram types, {len(suffix_types)} bigram types", flush=True)
        d3, d2 = _discounts(tri_coc), _discounts(bi_coc)

        # Unigrams: continuation counts with one discount, interpolated with uniform.
        uni_coc = np.bincount(np.minimum(continuation1, 5), minlength=6)
        d1 = float(_discounts(uni_coc)[1])
        total1 = float(continuation1.sum())
        p1 = np.maximum(continuation1 - d1, 0) / total1 + d1 * np.count_nonzero(continuation1) / total1 / vocab_size
        log_p1 = np.log(p1).astype(np.float32)
        log_bow1 = np.zeros(vocab_size, dtype=np.float32)

        # Pass 4: probabilities per bucket.
        bi_parts, ctx_parts, tri_parts = [], [], []
        for b in range(buckets):
            types = np.load(scratch / f"types_{b}.npy")
            if len(types) == 0:
                continue
            tri_counts = np.load(scratch / f"counts_{b}.npy")
            suffix_types, suffix_counts = np.load(scratch / f"sfx_{b}.npy"), np.load(scratch / f"sfxc_{b}.npy")
            # Bigram level from continuation counts, contexts v.
            v_groups, v_index, v_totals, v_gamma = _group_stats(suffix_types >> BITS, suffix_counts, d2)
            p2 = (np.maximum(suffix_counts - d2[np.minimum(suffix_counts, 3)], 0) / v_totals[v_index]
                  + v_gamma[v_index] * p1[suffix_types & MASK])
            log_bow1[v_groups] = np.log(v_gamma)
            keep2 = suffix_counts >= min_bigram_count
            bi_parts.append((suffix_types[keep2], np.log(p2[keep2]).astype(np.float32)))
            # Trigram level from raw counts, contexts (u, v).
            ctx_keys, ctx_index, ctx_totals, ctx_gamma = _group_stats(types >> BITS, tri_counts, d3)
            lower = p2[np.searchsorted(suffix_types, types & ((1 << 2 * BITS) - 1))]
            p3 = np.maximum(tri_counts - d3[np.minimum(tri_counts, 3)], 0) / ctx_totals[ctx_index] + ctx_gamma[ctx_index] * lower
            keep3 = tri_counts >= min_trigram_count
            tri_parts.append((types[keep3], np.log(p3[keep3]).astype(np.float32)))
            keep_ctx = ctx_totals >= min_trigram_count
            ctx_parts.append((ctx_keys[keep_ctx], np.log(ctx_gamma[keep_ctx]).astype(np.float32)))

    def merged(parts: list[tuple[np.ndarray, np.ndarray]]) -> tuple[np.ndarray, np.ndarray]:
        keys = np.concatenate([p[0] for p in parts]) if parts else np.zeros(0, dtype=np.int64)
        values = np.concatenate([p[1] for p in parts]) if parts else np.zeros(0, dtype=np.float32)
        order = np.argsort(keys, kind="stable")
        return keys[order], values[order]

    arrays = {"log_p1": log_p1, "log_bow1": log_bow1}
    arrays["bi_keys"], arrays["bi_logp"] = merged(bi_parts)
    arrays["ctx_keys"], arrays["ctx_logbow"] = merged(ctx_parts)
    arrays["tri_keys"], arrays["tri_logp"] = merged(tri_parts)
    output_dir.mkdir(parents=True)
    for name in ARRAYS:
        np.save(output_dir / f"{name}.npy", arrays[name])
    (output_dir / "vocab.json").write_text(json.dumps(vocab, ensure_ascii=False), encoding="utf-8")
    info = {
        **(meta or {}),
        "order": 3, "smoothing": "interpolated modified Kneser-Ney",
        "segments": segment_count, "tokens": total_tokens, "vocab_size": vocab_size, "unk_types": unk_types,
        "min_word_count": min_word_count, "min_trigram_count": min_trigram_count, "min_bigram_count": min_bigram_count,
        "discounts": {"unigram": d1, "bigram": d2[1:].tolist(), "trigram": d3[1:].tolist()},
        "stored": {"bigrams": int(len(arrays["bi_keys"])), "contexts": int(len(arrays["ctx_keys"])), "trigrams": int(len(arrays["tri_keys"]))},
    }
    (output_dir / "meta.json").write_text(json.dumps(info, indent=2) + "\n", encoding="utf-8")
    return info
