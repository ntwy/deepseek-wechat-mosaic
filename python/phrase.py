#!/usr/bin/env python3
"""在同一组马赛克格子上比较一行中的几个候选短语。依赖 numpy 和 freetype-py。"""
import argparse
import io
import json
import sys
from functools import lru_cache
from pathlib import Path

try:
    import freetype as ft
    import numpy as np
except ImportError as exc:
    raise SystemExit("缺少依赖，请安装 numpy 和 freetype-py。") from exc


def numbers(value, n):
    try:
        a = np.array(value.split(","), dtype=float)
        if len(a) == n and np.isfinite(a).all():
            return a
    except ValueError:
        pass
    raise argparse.ArgumentTypeError(f"请提供 {n} 个用英文逗号分隔的数字")


def parser():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("grid", type=Path, help="含 step 和 rgb 的 JSON 网格")
    p.add_argument("--font", type=Path, required=True, help="本地 TTF、OTF 或 TTC 字体")
    p.add_argument("--face", type=int, default=0, help="字体集合中的序号，默认 0")
    p.add_argument("--line", type=int, required=True, help="从 1 开始的文字行号")
    p.add_argument("--span", required=True, type=lambda s: numbers(s, 2), metavar="左,右",
                   help="相对首格中心的横向像素区间，左闭右开。负数用 --span=-18,340")
    p.add_argument("--choices", required=True, nargs="+", help="候选短语，含空格时用引号括起")
    p.add_argument("--size", type=float, default=53, help="字体像素大小，默认 53")
    p.add_argument("--weight", type=float, default=387, help="可变字体的 wght，默认 387")
    p.add_argument("--line-height", type=float, default=68, help="行距，默认 68 像素")
    p.add_argument("--baseline", type=float, default=27, help="第一行基线的纵坐标，默认 27")
    p.add_argument("--sample-x", type=float, default=0, help="横向采样偏移，默认 0")
    p.add_argument("--sample-y", type=float, default=0, help="纵向采样偏移，默认 0")
    p.add_argument("--tracking", type=float, default=0, help="每个字宽的额外增量，默认 0")
    p.add_argument("--window", type=int, default=6, help="每个字的横向位置搜索半径，默认 6")
    p.add_argument("--dy", type=int, default=2, help="整段基线上下搜索半径，默认 2，设为 0 固定")
    p.add_argument("--blue", action="store_true", help="按微信蓝色链接文字估计前景色")
    p.add_argument("--foreground", type=lambda s: numbers(s, 3), metavar="R,G,B",
                   help="前景色，优先于蓝色预设和自动估计")
    p.add_argument("--background", type=lambda s: numbers(s, 3), metavar="R,G,B",
                   help="背景色，默认取全网格各通道中位数")
    p.add_argument("--chroma", type=float, default=.5, help="邻域色差权重，灰度或色度不可靠时设为 0")
    p.add_argument("--json", action="store_true", help="以 JSON 输出比较结果")
    return p


def ycc(rgb):
    y = rgb @ np.array([.299, .587, .114])
    return y, np.stack([.564 * (rgb[..., 2] - y), .713 * (rgb[..., 0] - y)], -1)


def observations(a):
    grid = json.loads(a.grid.read_text(encoding="utf-8-sig"))
    step = grid["step"]
    rgb = np.asarray(grid["rgb"], dtype=float)
    if (type(step) is not int or step <= 0 or rgb.ndim != 3 or rgb.shape[-1] != 3
            or not rgb.size or not np.isfinite(rgb).all() or rgb.min() < 0 or rgb.max() > 255):
        raise ValueError("step 应为正整数，rgb 应为非空的行×列×3 数组，分量范围 0 到 255")
    x = np.arange(rgb.shape[1]) * step + a.sample_x
    y = np.arange(rgb.shape[0]) * step + a.sample_y - a.baseline - (a.line - 1) * a.line_height
    cols = np.flatnonzero((a.span[0] <= x) & (x < a.span[1]))
    # 始终固定观测点。所有候选、所有基线微调都使用相同的行列。
    top = min(.90 * a.size, .78 * a.line_height)
    bottom = min(.24 * a.size, .22 * a.line_height)
    rows = np.flatnonzero((-top <= y) & (y < bottom))
    if not len(cols) or not len(rows):
        raise ValueError("范围内没有网格中心，请核对行号、基线、行距和横向范围")
    bg = np.median(rgb, (0, 1)) if a.background is None else a.background
    by, bc = ycc(bg)
    if a.foreground is not None:
        fg = a.foreground
    elif a.blue:
        fg = np.array([87., 107., 149.])
    else:
        # 用亮度尾部估计纯文字的亮度，避免把 JPEG 色偏学成字色。
        ys = ycc(rgb)[0]
        fg = np.full(3, np.percentile(ys, 2 if by >= 128 else 98))
        # 稀疏或全空的网格不一定有足够的深色点形成分位数。保留低对比度
        # 而非把背景压缩噪声放大成字迹，后续按空白或弱证据返回。
        if abs(fg[0] - by) < 8:
            fg = np.full(3, 0. if by >= 128 else 255.)
    fy, fc = ycc(fg)
    if abs(fy - by) < 8:
        raise ValueError("前景和背景亮度太接近，请指定 --foreground 与 --background")
    yy, cc = ycc(rgb[rows[:, None], cols])
    ink = np.clip((yy - by) / (fy - by), 0, 1)
    axis = fc - bc
    chroma = ((cc - bc) @ axis) / max(float(axis @ axis), 1.)
    # 深色字边缘的蓝通道可能截断，红色色差仍保留了部分邻域信息。
    if fy < 40 and abs(axis[1]) > 15:
        chroma = np.where(ink > .91, (cc[..., 1] - bc[1]) / axis[1], chroma)
    strength = min(1., float(axis @ axis) / 400) * a.chroma
    return x[cols], np.rint(y[rows]).astype(int), rows, cols, ink, np.clip(chroma, 0, 1), strength


def renderer(a):
    # 内存字体也支持 Windows 上带有中文的路径。
    face = ft.Face(io.BytesIO(a.font.read_bytes()), index=a.face)
    if face.has_multiple_masters:
        axes = face.get_variation_info().axes
        face.set_var_design_coords([min(v.maximum, max(v.minimum, a.weight))
                                    if v.tag == "wght" else v.default for v in axes])
    face.set_char_size(round(64 * a.size))
    face.set_transform(ft.Matrix(65536, 0, 0, 65536), ft.Vector(15, 2))

    @lru_cache(None)
    def glyph(c):
        if not face.get_char_index(ord(c)):
            raise ValueError(f"字体缺少字符 {c!r}，请换用包含该字符的字体")
        face.load_char(c, ft.FT_LOAD_NO_HINTING | ft.FT_LOAD_RENDER)
        slot = face.glyph
        bitmap = slot.bitmap
        if bitmap.rows and bitmap.width:
            mask = np.array(bitmap.buffer, dtype=np.uint8).reshape(bitmap.rows, abs(bitmap.pitch))
            if bitmap.pitch < 0:
                mask = mask[::-1]
            mask = (mask[:, :bitmap.width].astype(float) / 255) ** 1.2
        else:
            mask = np.zeros((1, 1))
        return (np.pad(mask, 3), slot.bitmap_left, slot.bitmap_top,
                max(1., slot.linearHoriAdvance / 65536 + a.tracking))
    return glyph


def compare(a, obs, glyph, text, dy):
    left, right = a.span
    letters = [glyph(c) for c in text]
    widths = np.array([g[-1] for g in letters])
    # 右界定义取样范围，不能假设最后一个字必须落在右界。除两端对齐外
    # 也试自然字距和小幅紧排或疏排。所有方案都为剩余区域按空白付费。
    fit = np.clip((right - left - widths.sum()) / len(text), -a.size * .065, a.size * .065)
    gaps = [fit]
    for gap in ([0., -.025*a.size, .025*a.size] if len(text) >= 5 else [0.]):
        if min(abs(gap - g) for g in gaps) * len(text) >= .5:
            gaps.append(gap)
    return min((_fit_gap(a, obs, text, dy, letters, widths, gap) for gap in gaps),
               key=lambda r: r['score'])


def _fit_gap(a, obs, text, dy, letters, widths, gap):
    x, y, rows, cols, ink, color, strength = obs
    left, right = a.span
    step = np.maximum(widths + gap, 1.)
    target = left + np.r_[0, np.cumsum(step)]
    pos = np.rint(target).astype(int)[:, None] + np.arange(-a.window, a.window + 1)
    edges = np.searchsorted(x, pos)
    rx = np.arange(len(pos[0]))
    offsets = np.arange(-2, 3)
    wx = np.where((cols % 2)[:, None], [1, 1, 3, 3, 0], [0, 3, 3, 1, 1]) / 8
    wy = np.where((rows % 2)[:, None], [0, 3, 3, 1, 1], [1, 1, 3, 3, 0]) / 8

    def loss(p, q):
        # 压低异常格的影响，同时保留抗锯齿产生的半深半浅样本。
        d2 = (p - ink) ** 2
        cost = np.log1p(d2 / .0144) + strength * np.log1p(((q - color) / .12) ** 2)
        return np.stack([cost.sum(-2), d2.sum(-2)], -1)

    blank = loss(0., 0.)
    empty = np.r_[0., blank[:, 0].cumsum()]
    score = empty[edges[0]] + .065 * (pos[0] - left) ** 2
    history = []
    for j, (mask, bearing, top, _) in enumerate(letters):
        xx = np.rint(x - pos[j, :, None]).astype(int) - bearing + 3
        yy = y - dy + top + 3
        # 第一个、最后一个像素均已补零，因此裁剪越界索引不会复制笔画。
        u = np.clip(xx[..., None] + offsets, 0, mask.shape[1] - 1)
        v = np.clip(yy[..., None] + offsets, 0, mask.shape[0] - 1)
        patch = mask[v[None, :, None, :, None], u[:, None, :, None, :]]
        p = patch[..., 2, 2]
        # 近似 JPEG 4:2:0 的邻域色度，奇偶行列使用镜像权重。
        q = np.einsum("nrcij,ri,cj->nrc", patch, wy, wx)
        costs = loss(p, q)
        prefix = np.pad(costs.cumsum(1), ((0, 0), (1, 0), (0, 0)))
        # 每条路径都只计算 [起点, 下一起点) 中的格子，首尾空白另计。
        part = prefix[:, edges[j + 1]] - prefix[rx, edges[j]][:, None]
        delta = pos[j + 1, None, :] - pos[j, :, None]
        trial = score[:, None] + part[..., 0] + .32 * (delta - step[j]) ** 2
        trial[delta <= 0] = np.inf
        prev = trial.argmin(0)
        score = trial[prev, rx]
        history.append((prev, part[prev, rx, 1]))
    score += empty[-1] - empty[edges[-1]] + .04 * np.maximum(pos[-1] - right, 0.) ** 2
    k = int(score.argmin())
    total = score[k] + .18 * dy ** 2 + .045 * len(text) * gap ** 2
    err = blank[edges[-1, k]:, 1].sum()
    starts = [int(pos[-1, k])]
    for j in reversed(range(len(text))):
        prev, sq = history[j]
        err += sq[k]
        k = prev[k]
        starts.append(int(pos[j, k]))
    err += blank[:edges[0, k], 1].sum()
    return dict(text=text, score=round(float(total / ink.size), 6),
                rmse=round(float(np.sqrt(max(0., err) / ink.size)), 6),
                dy=dy, positions=starts[::-1])


def diagnose(a, obs, ranked):
    """保留空白假设。只作相对判断，阈值不表示字符识别概率。"""
    x, _, _, _, ink, color, strength = obs
    blank = float(np.mean(np.log1p((ink / .12)**2) + strength * np.log1p((color / .12)**2)))
    active = ink >= .12
    count = int(active.sum())
    n = ink.size
    best = ranked[0]
    notes = []
    verdict = "仅在已给候选中相对较优，仍可能全部猜错。"
    leader = best['text']
    if not count:
        verdict = "没有明显笔画，保留空白或未知。禁止据分数补字。"
        leader = None
    elif n < 5 or count < 2 or blank < .08:
        verdict = "有效采样不足，无法选择。"
        leader = None
    elif best['score'] >= .9 * blank or best['score'] > 1.1:
        verdict = "候选与采样吻合较弱，允许全部不选。请核对边界、字距和混排。"
        leader = None
    elif len(ranked) < 2:
        verdict = "只有一个不同的候选，无法择优。"
        leader = None
    elif ranked[1]['score'] - best['score'] < max(.035, best['score'] * .10, .6 / n):
        verdict = "前两项近分，请保留歧义，不要凭排名定稿。"
        leader = None
    if count:
        # 亮度未击中笔画时，JPEG 色度仍可能留下相邻笔画的痕迹。
        # 用它防止误剪尾字，不能仅凭邻域色度认定存在某个字。
        traces = active | ((strength > 0) & (color >= .14))
        last = float(x[np.where(traces.any(axis=0))[0][-1]])
        for row in ranked:
            # 仅将明显超出最后一个有笔画样本的连续字符标记为可疑。
            # 单个句末标点可能刚好没有被采到，不能当成不存在。
            tail = ''.join(c for c, p in zip(row['text'], row['positions'])
                           if p > last + .65 * a.size)
            if tail.strip() and any(c.isalnum() for c in tail):
                row['unsupported_tail'] = tail
        if any('unsupported_tail' in row for row in ranked):
            notes.append(f"最右前景痕迹 x={last:g}，右侧可能留白。请复核较短候选，不要按行宽补齐。")
        if 'unsupported_tail' in best:
            leader = None
            verdict = "领先候选尾部缺少笔画支持，不能整段采纳。"
    if a.span[1] - a.span[0] > 5 * a.size:
        notes.append("整段得分不能证明其中某个词。关键片段需按其字位单独复验。")
    if len({len(row['text']) for row in ranked}) > 1 or leader is None:
        notes.append("复核左右界及标点，尤其检查括号与短语两侧。")
    return dict(verdict=verdict, preferred=leader, ink_samples=count,
                blank_score=round(blank, 6), warnings=notes)


def main():
    p = parser()
    args = sys.argv[1:]
    # argparse 会把以减号开头的区间误认成选项，同时支持两种负坐标写法。
    if "--span" in args:
        i = args.index("--span")
        if i + 1 < len(args) and args[i + 1].startswith("-") and "," in args[i + 1]:
            args[i:i + 2] = ["--span=" + args[i + 1]]
    a = p.parse_args(args)
    scalars = [a.size, a.line_height, a.baseline, a.weight, a.tracking,
               a.sample_x, a.sample_y, a.chroma]
    if (a.line < 1 or a.span[0] >= a.span[1] or a.size <= 0 or a.line_height <= 0
            or a.window < 0 or a.dy < 0 or a.chroma < 0 or not all(a.choices)
            or not np.isfinite(scalars).all()):
        p.error("请核对行号、范围、字号、行距、搜索半径和候选文字")
    for v in (a.foreground, a.background):
        if v is not None and (v.min() < 0 or v.max() > 255):
            p.error("颜色分量须在 0 到 255 之间")
    try:
        obs = observations(a)
        glyph = renderer(a)
        ranked = []
        for t in dict.fromkeys(a.choices):
            trials = (compare(a, obs, glyph, t, dy) for dy in range(-a.dy, a.dy + 1))
            ranked.append(min(trials, key=lambda z: z["score"]))
        ranked.sort(key=lambda z: z["score"])
    except (OSError, TypeError, KeyError, ValueError, ft.FT_Exception) as exc:
        p.error(str(exc))
    n = obs[4].size
    diagnosis = diagnose(a, obs, ranked)
    if a.json:
        print(json.dumps(dict(line=a.line, samples=n, candidates=ranked, **diagnosis), ensure_ascii=False))
    else:
        print(f"第 {a.line} 行，共 {n} 个固定采样点，其中 {diagnosis['ink_samples']} 个有明显笔画。"
              f"空白假设 {diagnosis['blank_score']:.4f}。分数越低越吻合，不能当作概率。")
        print("判断　" + diagnosis['verdict'])
        for note in diagnosis['warnings']:
            print("注意　" + note)
        for r in ranked:
            tail = f"  尾部缺证 {r['unsupported_tail']!r}" if 'unsupported_tail' in r else ""
            print(f"{r['score']:.4f}  亮度误差 {r['rmse']:.4f}  基线偏移 {r['dy']:+d}  "
                  f"{r['text']!r}  各字起点和末尾 {r['positions']}{tail}")


if __name__ == "__main__":
    main()
