"""Flag possible proportional text. Shape-only paths are clues, not a transcription.

All x positions, including estimated word boundaries, are relative to the
first sample centre. No dictionaries or sample strings are stored here.
"""
import io
import gzip
import string
from functools import lru_cache
from pathlib import Path

import freetype as ft
import numpy as np

from engine import Bank, features


@lru_cache(maxsize=4)
def _font(path, stamp, size, weight):
    bank = Bank(path, size, weight, string.printable[:95], '')
    face = ft.Face(io.BytesIO(Path(path).read_bytes()))
    if face.has_multiple_masters:
        face.set_var_design_coords([min(a.maximum, max(a.minimum, weight))
                                    if a.tag == 'wght' else a.default
                                    for a in face.get_variation_info().axes])
    face.set_char_size(round(size * 64))
    widths = []
    for c in bank.chars:
        face.load_char(c, ft.FT_LOAD_NO_HINTING)
        widths.append(max(1., face.glyph.linearHoriAdvance / 65536))
    return bank, np.asarray(widths)


def _read(grid, params, row):
    step, size = params['step'], params['size']
    q, c = features(grid)
    base = round(params['baseline'] + (row['line'] - 1) * params['line_height'])
    y = np.arange(len(q)) * step - base
    i = np.flatnonzero((y >= -.9 * size) & (y <= .17 * size))
    rgb = np.asarray(grid['rgb'], dtype='f')[i]
    # Link-coloured ink in a light green bubble is only half as dark as text.
    blue = ((rgb[..., 2] > rgb[..., 1] - 43) &
            (rgb[..., 2] > rgb[..., 0] + 3) & (rgb[..., 2] > 88))
    if c is None:
        blue[:] = False
    elif blue.any():
        lum = rgb @ np.array([.299,.587,.114], 'f')
        cb = .564 * (rgb[...,2] - lum) + 49
        cr = .713 * (rgb[...,0] - lum) + 33
        blue |= (cb>8) & (cb>2.15*cr+3)
        c[i] = np.where(blue, cb/73., c[i])
    return (np.arange(q.shape[1]) * step, i, y[i], q[i],
            None if c is None or not params.get('chroma') else c[i], blue)


class _Costs:
    """Precompute residuals for each origin and glyph with variable advance."""
    def __init__(self, obs, params, font, left, right, blue, dy=0):
        x, rows, y, q, chroma, mask = obs
        size, step = params['size'], params['step']
        self.size, self.span = size, (int(left), int(right))
        bank, self.width = _font(str(font), Path(font).stat().st_mtime_ns, size, params['weight'])
        self.chars = bank.chars
        self.scale = max(size / 53, .4)
        pad = max(3, round(size * .17))
        self.lo, self.hi = int(left) - pad, int(right) + pad
        loc = np.arange(self.lo, self.hi + 1)
        self.origins = loc
        cols = np.flatnonzero((x >= left) & (x < right))
        self.n = len(rows) * len(cols)
        self.edge = np.searchsorted(x[cols], loc)
        a = q[:, cols]
        if blue:
            # Keep black punctuation unscaled when the link covers part of the span.
            a = np.clip(a * np.where(mask[:, cols], 1.98, 1.), 0, 1)
        # Only samples reachable by a single glyph are evaluated.
        self.maxcols = int(np.ceil((self.width.max() + 5 * self.scale) / step)) + 1
        rx = np.arange(self.maxcols)
        take = self.edge[:, None] + rx
        starts, offsets = np.where(take < len(cols))
        j = take[starts, offsets]
        xx = (x[cols[j]] - loc[starts])[:, None]
        yy = y[None, :] + bank.base - dy
        p = bank.at(xx, yy)
        loss = np.log1p(((p - a[:, j].T[..., None]) / .095) ** 2)
        if chroma is not None:
            px, py = params.get('parity', (0, 0))
            sx = np.where((cols[j] + px) % 2, 1, -1)[:, None]
            sy = np.where((rows + py) % 2, -1, 1)[None, :]
            halo = np.zeros_like(p)
            for u, cu in enumerate((1, 1, 3, 3)):
                for v, cv in enumerate((1, 1, 3, 3)):
                    halo += (cu * cv / 64) * bank.at(xx + (u-2)*sx, yy + (v-2)*sy)
            loss += .55 * np.log1p(((halo - chroma[:, cols[j]].T[..., None]) / .095) ** 2)
        self.table = np.zeros((len(loc), self.maxcols + 1, len(self.chars)), dtype='f')
        self.table[starts, offsets + 1] = loss.sum(axis=1)
        np.cumsum(self.table, axis=1, out=self.table)
        self.blank = np.r_[0., np.log1p((a / .095) ** 2).sum(0).cumsum()]

    def path(self, alphabet, tracking=0.):
        """Minimum-cost segmentation over pixel positions, jointly choosing glyphs."""
        indices = np.array([k for k,c in enumerate(self.chars) if c in alphabet], int)
        if not len(indices):
            return ''
        left, right = self.span
        advance = self.width[indices] + tracking * self.scale
        dx = np.rint(advance).astype(int)[:, None] + np.arange(-1, 2)
        step = dx.ravel().clip(1)
        glyph = np.repeat(indices, 3)
        prior = np.array([.65 if self.chars[k].islower() else
                          1.05 if self.chars[k].isalnum() else 1.65 for k in glyph])
        penalty = prior + .24 * ((step - np.repeat(advance, 3))/self.scale)**2
        end = self.origins[:, None] - self.lo
        before = end - step[None, :]
        valid = before >= 0
        prev = np.maximum(before, 0)
        ns = (self.edge[end] - self.edge[prev]).clip(max=self.maxcols)
        cost = self.table[prev, ns, glyph] + penalty
        cost[~valid] = np.inf
        val = self.blank[self.edge] + .08*((self.origins - left)/self.scale)**2
        val[self.origins > left + .14 * self.size] = np.inf
        trace = {}
        for end_i in range(1, len(val)):
            opts = val[prev[end_i]] + cost[end_i]
            k = int(opts.argmin())
            if opts[k] < val[end_i]:
                val[end_i] = opts[k]
                trace[end_i] = (int(prev[end_i, k]), self.chars[glyph[k]])
        final = val + (self.blank[-1] - self.blank[self.edge]) + .08*((self.origins-right)/self.scale)**2
        j = int(final.argmin())
        seq = []
        while j in trace:
            j, ch = trace[j]
            seq.append(ch)
        return ''.join(reversed(seq))

    def rank(self, words):
        """Screen candidates over nearby baselines/advances without a language prior."""
        lookup = {c:i for i,c in enumerate(self.chars)}
        groups = {}
        left, right = self.span
        for w in dict.fromkeys(words):
            if not 1 <= len(w) <= 64 or any(ch not in lookup for ch in w):
                continue
            groups.setdefault(len(w), []).append(w)
        out = []
        shifts = np.rint(np.arange(-6, 7, 2)*self.scale).astype(int)
        for length, vals in groups.items():
            for start in range(0, len(vals), 512):
                subset = vals[start:start+512]
                codes = np.asarray([[lookup[ch] for ch in w] for w in subset])
                widths = self.width[codes]
                gap = (right-left-widths.sum(1))/length
                good = np.flatnonzero(abs(gap) <= self.scale * (3.1 + 14/length))
                if not len(good):
                    continue
                base = np.pad(widths[good].cumsum(1), ((0,0),(1,0)))
                trial = np.clip(gap[good]/self.scale, -2.5, 2.5)
                pitch = np.stack([trial, trial-.5, trial+.5, np.zeros_like(trial)], axis=1)
                pos = np.rint(base[:,None,:] + pitch[:,:,None]*np.arange(length+1)*self.scale).astype(int)
                loc = pos[:,:,None,:] + left - self.lo + shifts[:,None]
                loc = loc.clip(0, len(self.edge)-1)
                edge = self.edge[loc]
                loss = self.table[loc[..., :-1], np.diff(edge).clip(max=self.maxcols),
                                  codes[good,None,None,:]].sum(-1)
                loss += self.blank[edge[...,0]] + self.blank[-1] - self.blank[edge[...,-1]]
                loss += .08 * length * pitch[:,:,None]**2
                loss += .025*((pos[:,:,-1,None]+shifts+left-right)/self.scale)**2
                loss += .025*(shifts/self.scale)**2
                best = loss.min((1,2))/self.n
                out.extend((subset[k], round(float(score), 5)) for k,score in zip(good,best))
        return sorted(out,key=lambda it:(it[1],it[0]))[:96]

    def refine(self, words):
        """Viterbi rescoring allows a little kerning; keep the measured region fixed."""
        left, right = self.span
        lookup = {c:i for i,c in enumerate(self.chars)}
        groups = {}
        for w in words:
            groups.setdefault(len(w), []).append(w)
        scores = []
        offsets = np.arange(-6,7)
        for n,batch in groups.items():
            for start in range(0,len(batch),256):
                subset = batch[start:start+256]
                codes = np.asarray([[lookup[c] for c in w] for w in subset])
                widths = self.width[codes]
                gap = np.clip((right-left-widths.sum(1))/n,-2*self.scale,2*self.scale)
                steps = widths + gap[:,None]
                target = np.pad(steps.cumsum(1),((0,0),(1,0))) + left
                loc = np.rint(target[:,:,None]).astype(int) + offsets - self.lo
                loc = loc.clip(0,len(self.edge)-1)
                edge = self.edge[loc]
                cost = self.blank[edge[:,0]] + .07 * (offsets/self.scale)**2
                for j in range(n):
                    dx = loc[:,j+1,None,:]-loc[:,j,:,None]
                    nc = edge[:,j+1,None,:]-edge[:,j,:,None]
                    loss = self.table[loc[:,j,:,None], nc.clip(0,self.maxcols),codes[:,j,None,None]]
                    trial = cost[:,:,None] + loss + .36*((dx-steps[:,j,None,None])/self.scale)**2
                    trial[dx<=0] = np.inf
                    cost = trial.min(1)
                cost += self.blank[-1] - self.blank[edge[:,-1]]
                cost += .04*((loc[:,-1]+self.lo-right)/self.scale)**2
                best = (cost.min(1)+.045*n*(gap/self.scale)**2)/self.n
                scores.extend((w,round(float(score),5)) for w,score in zip(subset,best) if np.isfinite(score))
        return sorted(scores,key=lambda v:(v[1],v[0]))


def rank_words(grid, params, row, font, left, right, words, blue=False):
    """Return (word, score) pairs for caller-supplied ASCII words, lower is better."""
    obs = _read(grid, params, row)
    x, _, _, q, _, _ = obs
    if right <= left or right-left > 40*params['size'] or not np.any(q[:, (x>=left)&(x<right)] > .1):
        return []
    ranked = {}
    words = list(words)
    for dy in (0,-1):
        costs = _Costs(obs, params, font, left, right, blue, dy)
        coarse = dict(costs.rank(words))
        for w,score in costs.refine(coarse):
            # The simpler linear fit is often more reliable when sampling is sparse.
            fit = round(.65*coarse[w] + .35*score + .025*abs(dy),5)
            ranked[w] = min(fit, ranked.get(w,float('inf')))
    return sorted(ranked.items(),key=lambda item:item[1])[:12]


@lru_cache(maxsize=1)
def _vocabulary():
    folder = Path(__file__).resolve().parent/'lex'
    vocab = []
    for filename in ('en.gz','tech.gz'):
        if (folder/filename).is_file():
            with gzip.open(folder/filename,'rt',encoding='utf8') as f:
                for i, line in enumerate(f):
                    if i >= 10000 and filename == 'en.gz':
                        break
                    word = line.strip()
                    if word.isascii() and word.isalnum() and 2 <= len(word) <= 28:
                        vocab.append(word)
    return list(dict.fromkeys(vocab))


@lru_cache(maxsize=1)
def _roots():
    folder = Path(__file__).resolve().parent/'lex'
    if not all((folder/n).exists() for n in ('en.gz','tech.gz')):
        return {}
    with gzip.open(folder/'tech.gz','rt',encoding='utf8') as f:
        tech = set(f.read().splitlines())
    with gzip.open(folder/'en.gz','rt',encoding='utf8') as f:
        return {w:k+1 for k,w in enumerate(f.read().splitlines()[:10000]) if w in tech}


def _source_names(costs,wrapped):
    """Independent prior for source files. Never treat generated names as URLs."""
    roots = _roots()
    if not roots:
        return []
    # A source-code stem can be a common word also attested in technical vocabulary.
    # Suppress very frequent English function words when forming package names.
    stop = set('the a an and or if this that have from into over there then them with for about of to is are'.split())
    out = []
    for suffix in 'py js ts css rs go sh c cpp java md html json jsx lua php sql rb'.split():
        words = {('('+w+'.'+suffix+')' if wrapped else w+'.'+suffix):k
                 for w,k in roots.items() if w not in stop}
        rough = dict(costs.rank(words))
        fine = costs.refine(rough)
        trials = sorted((.5*(rough[w]+s)+.08*np.log(words[w]+4),w) for w,s in fine)
        out.extend([w,round(float(s),5)] for s,w in trials[:2])
    return sorted(out,key=lambda item:item[1])[:12]


def _rank_links(costs, obs):
    """Generate generic filename/domain alternatives. No links are ever followed."""
    left, right = costs.span
    x, _, _, q, _, blue = obs
    body = (x>=left) & (x<right)
    # Dark marks outside the blue run can be punctuation surrounding the link.
    colored = x[body & blue.any(0)]
    if not len(colored):
        return {}
    black = x[body & (q>.12).any(0) & ~blue.any(0)]
    wrapped = (black<colored.min()).any() and (black>colored.max()).any()
    vocab = _vocabulary()
    if not vocab:
        return {}
    stems = list(dict.fromkeys(w.lower() for w in vocab))
    ext = 'com org net cn io ai dev app me co cc xyz html js ts md css py go rs zip pdf txt jpg png mp4'.split()
    rough = []
    for suffix in ext:
        words = (v+'.'+suffix for v in stems)
        if wrapped:
            words = ('('+w+')' for w in words)
        rough.extend(costs.rank(words)[:24])
    fine = costs.refine(w for w,_ in rough)
    lookup = dict(rough)
    # Diversify by extension. A plausible suffix can survive a misread stem.
    seen = {}
    for w,score in fine:
        suffix = w.split('.')[-1].rstrip(')')
        val = round(.45*lookup[w]+.55*score,5)
        if suffix not in seen or val < seen[suffix][1]:
            seen[suffix] = [w,val]
    return dict(ranked=sorted(seen.values(),key=lambda item:item[1])[:8],
                code_ranked=_source_names(costs,wrapped))


def _regions(slots, size, step, obs):
    x, _, _, q, _, blue = obs
    n = len(slots)
    bounds = [v['x'] for v in slots] + [int(min(x[-1]+step,slots[-1]['x']+size))]
    # Adjacent high residuals are more useful than one hard-to-read character.
    outliers = [i for i,s in enumerate(slots) if s['best'] >= 9 and
                s['best'] > 1.13*max(1,s['samples'])]
    anchors = [s['near'] == 1 and s['best'] < 1.08*s['samples'] for s in slots]
    runs = []
    for i in outliers:
        if runs and i-runs[-1][-1] <= 3 and not any(anchors[runs[-1][-1]+1:i]):
            runs[-1].append(i)
        else:
            runs.append([i])
    spans = []
    for k, group in enumerate(runs):
        a,b = group[0],group[-1]+1
        if len(group) < 2:
            continue
        if a > 0 and (not anchors[a-1] or (a == 1 and slots[0]['best'] < 1)):
            a -= 1
        # Leave room for a Chinese anchor pair between two distinct Latin runs.
        if (b<n and anchors[b] and b-a>2 and
                ((k+1 < len(runs) and runs[k+1][0] == b+1) or
                 (blue[:,(x>=bounds[a])&(x<bounds[b-1])].any() and
                  not blue[:,(x>=bounds[b-1])&(x<bounds[b])].any()))):
            b -= 1
        elif b == n or not anchors[b]:
            if b >= n-2:
                b = n
            else:
                b += 1
                # A prolonged x-height band without ascenders or descenders can
                # indicate lower-case letters beyond the initial mismatch.
                while b < n and bounds[b] < x[-1]:
                    sub = q[:,(x>=bounds[a+1]) & (x<bounds[b+1])]
                    if not sub.size or sub.max() < .1 or sub.sum(1).max() < .77*sub.sum():
                        break
                    b += 1
        spans.append((a,b,False))
    for i in np.flatnonzero(blue.any(0)):
        k = max(0, min(n-1, int(np.searchsorted(bounds, x[i], side='right')-1)))
        if not any(a<=k<b for a,b,_ in spans):
            spans.append((k,min(n,k+1),False))
    if (slots[-1]['status']=='偏' and slots[-1]['samples']<=4 and n>=2
            and slots[-2]['status']=='空' and not any(b==n for _,b,_ in spans)):
        spans.append((n-2,n,True))
    for a,b,numeric in sorted(spans)[:4]:
        left,right = bounds[a],min(bounds[b],int(x[-1]+step))
        if numeric:
            # A gap between scripts can move a short number by a quarter em.
            left += round(.25*size)
        while b>a+1 and not (q[:, (x>=bounds[b-1])&(x<right)]>.12).any():
            b -= 1
            right = bounds[b]
        in_range = (x>=left)&(x<right)
        if right-left<.4*size or right-left>30*size or not (q[:,in_range]>.12).any():
            continue
        yield left,right,numeric,bool(blue[:,in_range].any())


def detect(grid, params, row, font):
    """Suggest regions for mixed-script verification, without replacing Chinese slots."""
    slots = row['slots']
    if not slots:
        return []
    obs = _read(grid,params,row)
    results = []
    for left,right,numeric,blue in _regions(slots,params['size'],params['step'],obs):
        if not obs[1].size:
            continue
        paths, extra = [], {}
        for dy in ((0,) if numeric else (0,-1,1)):
            costs = _Costs(obs,params,font,left,right,blue,dy)
            if blue and dy == 0 and 1.5*params['size'] < right-left < 16*params['size']:
                extra.update(_rank_links(costs,obs))
            if numeric:
                numbers = [str(v) for v in range(100)] + [f'0{v}' for v in range(10)]
                paths.extend(w for w,score in costs.refine(w for w,_ in costs.rank(numbers))[:4])
            alpha = string.digits if numeric else string.ascii_letters+string.digits+'-_.()/'
            for delta in (0,-1.25):
                seq = costs.path(alpha,delta)
                if seq and seq not in paths:
                    paths.append(seq)
        note = ('可能是行尾数字，采样稀少，保留多解' if numeric else '可能为比例字体、英文或数字')
        if blue:
            note += '，检测到蓝色，留意链接和后缀。文件名与域名示例为通用词库组合，词干可能完全错误'
        note += '。区间为估计值，字形路径仅供推测长度，不能直接照抄。'
        results.append(dict(left=int(left),right=int(right),guesses=paths[:6],note=note,**extra))
    return results
