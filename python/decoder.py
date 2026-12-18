"""Fixed-slot Chinese lattice decoder.  No external inference or runtime training.

lex/zh.gz and lex/pos.gz derive from jieba 0.42.1 dict.txt and
posseg/prob_{trans,emit}.py (Sun Junyi, MIT, see lex/JIEBA-LICENSE.txt).
pos.gz stores a UTF-8 JSON header, a quantized transition table and one
log-count per single symbol, then one part-of-speech ID per dictionary
line. The digest binds it to zh.gz.
"""
from functools import lru_cache
from collections import Counter
from math import log1p
from unicodedata import numeric
from pathlib import Path
import gzip
import hashlib
import json
import numpy as np

LEX = Path(__file__).resolve().parent / 'lex'
_END = '，。！？、：；'
_OPEN = '（《「【“‘'
_CLOSE = '）》」】”’'


@lru_cache(maxsize=2)
def _language(chars):
    # Use the original index order even when some glyphs are missing.
    data = gzip.decompress((LEX / 'zh.gz').read_bytes())
    header, body = gzip.decompress((LEX / 'pos.gz').read_bytes()).split(b'\n', 1)
    meta = json.loads(header)
    if hashlib.sha256(data).hexdigest() != meta['hash']:
        raise ValueError('中文词表和词性表版本不一致')
    tags = meta['tags']
    m = len(tags)
    n = 2 * m
    transition = np.frombuffer(body, 'i1', n*n).reshape(n, n) / 32
    # Lift over the stationary class frequency, not a raw syntactic probability.
    # Reserve a neutral state for damaged cells and sentence boundaries.
    transition = np.pad(transition, ((0, 1), (0, 1)))
    single = np.frombuffer(body, 'u1', meta['single'], offset=n*n)
    tags_by_word = np.frombuffer(body, 'u1', offset=n*n+len(single))
    lines = data.decode().splitlines()
    if len(lines) != len(tags_by_word):
        raise ValueError('中文词性表长度错误')
    grouped = [[] for _ in range(7)]
    for j, line in enumerate(lines):
        w, count = line.split()
        grouped[len(w)].append((w, int(count), j))
    # Grouped rectangular arrays avoid Python loops over every word at each slot.
    lookup = np.full(65536, -1, dtype=np.int32)
    for i, c in enumerate(chars):
        if ord(c) < len(lookup):
            lookup[ord(c)] = i
    tags1 = np.full(len(chars), n, dtype=np.int32)
    freq = np.zeros(len(chars))
    inside = np.zeros_like(freq)
    words = []
    for width, group in enumerate(grouped):
        if not group:
            continue
        strings, counts, rows = zip(*group)
        code = np.frombuffer(''.join(strings).encode('utf-32-le'), '<u4').reshape(-1, width)
        ids = lookup[np.minimum(code, 65535)]
        used = np.all(ids >= 0, axis=1)
        ids = ids[used]
        counts = np.asarray(counts)[used]
        pos = tags_by_word[np.asarray(rows)[used]].astype(np.int32)
        if width == 1:
            freq[ids[:, 0]] = .4 * counts + .6 * np.expm1(single[used]/16.)
            tags1[ids[:, 0]] = pos
        elif len(ids):
            for j in range(width):
                inside += np.bincount(ids[:, j], weights=counts, minlength=len(chars))
            words.append((ids, counts, pos + m))
    # Non-word characters retain a smoothed backoff from their use inside words.
    freq += 0.09 * inside + 9
    for i, c in enumerate(chars):
        if c in _END + _OPEN + _CLOSE + '—…':
            freq[i] = 2200000 if c == '，' else 700000 if c == '。' else 90000
            tags1[i] = n
        elif c.isascii():
            freq[i] = 25000 if c.isdecimal() else 350
            tags1[i] = tags.index('m') if c.isdecimal() else n
    unary = np.log(60000000. / freq).clip(3., 14.)
    lattice = []
    for ids, counts, pos in words:
        width = ids.shape[1]
        base = unary[ids].sum(axis=1)
        # Cap the compression benefit of rare idioms and long proper nouns.
        bonus = base - np.log(60000000. / counts)
        cap = (width-1) * (2.4 + .65 * np.log(counts).clip(0, 8))
        lattice.append((np.ascontiguousarray(ids.T), pos, np.minimum(bonus, cap)))
    number = {tags.index('m'), tags.index('m')+m}
    measure = {tags.index('q'), tags.index('q')+m}
    numerals = Counter(''.join(chars[t] for t in cols[-2:]) for ids, pos, _ in lattice
                       if len(ids) > 2 for cols in ids[:, pos == tags.index('m')+m].T
                       if chars[cols[-2]].isnumeric() and not chars[cols[-1]].isnumeric())
    # Approximate quantities often start with a magnitude followed by a
    # suffix. Learn which suffixes require this context from dictionary
    # counts, rather than enumerating units or time expressions.
    magnitudes = Counter()
    totals = Counter()
    for (a, b), ngrams in numerals.items():
        totals[b] += ngrams
        if numeric(a, 0.) >= 10:
            magnitudes[b] += ngrams
    suffix = {c for c,t in totals.items() if t >= 8 and magnitudes[c] > .9*t}
    return unary, tags1, transition.tolist(), lattice, number, measure, numerals, suffix


def _best(cost, limit):
    ids = np.flatnonzero(np.isfinite(cost))
    if len(ids) <= limit:
        return ids
    return ids[np.argpartition(cost[ids], limit-1)[:limit]]


def decode(bank, costs, k=4):
    """Return up to k (text, excess cost) candidates with exactly one symbol per row.

    Pass whole paragraphs, including fixed visible glyphs. Values >= 1e5 and
    non-finite entries are blocked. A completely unobserved slot becomes □.
    Scores rank competing readings under *one* layout, not accuracy percentages.
    """
    chars = bank.chars
    obs = np.asarray(costs, dtype=float)
    if obs.size == 0:
        return [('', 0.)] if k > 0 else []
    if obs.ndim != 2 or obs.shape[1] != len(chars):
        raise ValueError('字位代价矩阵与字库不匹配')
    k = min(32, int(k))
    if k < 1:
        return []
    unary, tags, trans, lexicon, number, measure, numerals, suffix = _language(chars)
    end = len(trans)-1
    size = len(obs)
    valid = np.isfinite(obs) & (obs < 1e5)
    low = np.where(valid, obs, np.inf).min(1)
    high = np.where(valid, obs, -np.inf).max(1)
    # Flat eligible costs carry no information even if the caller
    # disallows part of the alphabet. Keep single explicit locks intact.
    unknown = ~valid.any(1) | ((high == low) & (valid.sum(1) > 1))
    low[unknown] = 0.
    delta = np.where(valid, obs, np.inf) - low[:, None]
    # Reject implausible glyphs even if a dictionary match would be attractive.
    delta[(delta > 12.) | unknown[:, None]] = np.inf
    loss = .81 * delta + .76 * unary
    # Beam states are distinguished by the word class at the last boundary.
    paths = [[] for _ in range(size + 1)]
    paths[0] = [(0., '', end)]
    beam = max(64, 4*k)
    for i in range(size):
        seen = set()
        prefixes = []
        for cost, text, state in sorted(paths[i]):
            key = (text, state)
            if key in seen:
                continue
            seen.add(key)
            prefixes.append((cost, text, state))
            if len(prefixes) == beam:
                break
        paths[i].clear()
        edges = []
        if unknown[i]:
            edges.append((0., '□', end))
        else:
            for j in _best(loss[i], max(32, k)):
                ch = chars[j]
                penalty = 0.
                if ch in _END:
                    if i == 0:
                        penalty += 5.
                    if i+1 == size and ch in '，、：；':
                        penalty += 2.2
                    if i+1 < size and ch == '。':
                        penalty += .9
                if ch in _CLOSE and i == 0 or ch in _OPEN and i+1 == size:
                    penalty += 5.
                edges.append((float(loss[i, j]+penalty), ch, int(tags[j])))
            for ids, pos, bonus in lexicon:
                width = len(ids)
                if i+width > size:
                    continue
                active = np.flatnonzero(np.isfinite(loss[i, ids[0]]))
                if not len(active):
                    continue
                weights = -.76 * bonus[active]
                for t in range(width):
                    weights += loss[i+t, ids[t, active]]
                for j in _best(weights, max(24, k)):
                    z = active[j]
                    word = ''.join(chars[s] for s in ids[:, z])
                    edges.append((float(weights[j]), word, int(pos[z])))
        for before, prefix, prev in prefixes:
            for val, word, state in edges:
                penalty = 0.
                if prefix:
                    if word[0] in _END and prefix[-1] in _END + _OPEN:
                        penalty += 6.
                    if word[0] == prefix[-1] and word[0] not in '！？…—':
                        penalty += 1.
                    # The same phrase is often repeated. Count earlier text
                    # only when the new span independently fits the image.
                    if len(word) >= 2 and word in prefix:
                        penalty -= min(1.8, .55 * len(word))
                    if state in number and len(word) >= 2 and word[0] in suffix:
                        penalty += 2.1 - min(4.5, 2.*log1p(numerals[prefix[-1]+word[0]]))
                    if state in measure:
                        # Recognized numeral expressions can be far rarer in
                        # the dictionary than the same characters in isolation.
                        if prev in number:
                            if prefix[-1].isnumeric():
                                penalty -= .75
                            else:
                                if prefix[-1] in suffix and prefix[-2:] not in numerals:
                                    penalty += 1.5
                                penalty += .7 - min(3.6, 1.45*log1p(numerals[prefix[-2:]]))
                        elif len(word) > 1:
                            penalty += 1.
                cost = before + val - .58 * trans[prev][state] + penalty
                paths[i+len(word)].append((cost, prefix+word, state))
    results = {}
    for score, text, _ in sorted(paths[-1]):
        results.setdefault(text, score)
        if len(results) >= k:
            break
    best = min(results.values(), default=0.)
    return [(text, round(score-best, 4)) for text, score in results.items()]
