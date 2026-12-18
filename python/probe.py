#!/usr/bin/env python3
"""测量等宽方格马赛克。坐标以按 EXIF 方向展开后的原图左上角为原点。"""

import argparse
import json
import sys
from pathlib import Path

import numpy as np
from PIL import Image, ImageOps


def parse_box(value):
    try:
        left, top, right, bottom = map(int, value.split(","))
    except ValueError as exc:
        raise argparse.ArgumentTypeError("请按 左,上,右,下 输入四个整数") from exc
    if left < 0 or top < 0 or right <= left or bottom <= top:
        raise argparse.ArgumentTypeError("框选坐标须为非负数，且宽高均大于零")
    return left, top, right, bottom


def runs(mask):
    """布尔序列中连续为真的半开区间。"""
    edges = np.flatnonzero(np.diff(np.r_[False, mask, False]))
    for a, b in edges.reshape(-1, 2):
        yield int(a), int(b)


def find_bubble(rgb):
    """按行列的绿色像素密度寻找最大聊天气泡，避免把小图标当作气泡。"""
    height, width = rgb.shape[:2]
    r, g, b = (rgb[:, :, i].astype(np.int16) for i in range(3))
    green = ((g >= 85) & (g - r > 23) & (g - b > 27)
             & (r * 3 > g) & (b * 5 > g))
    best, best_count = None, 0
    for top, bottom in runs(green.sum(axis=1) >= max(12, width * 0.12)):
        h = bottom - top
        if h < 24:
            continue
        band = green[top:bottom]
        for left, right in runs(band.sum(axis=0) >= h * 0.25):
            w = right - left
            if w < max(32, width * 0.2) or w * h < width * height * 0.025:
                continue
            mask = band[:, left:right]
            count = int(mask.sum())
            if count <= best_count or count < 0.38 * w * h:
                continue
            # 气泡有大面积近似纯色背景。排除照片中不同绿色斑块的偶然组合。
            stride = max(1, int(np.sqrt(w * h / 40000)))
            colors = rgb[top:bottom:stride, left:right:stride][mask[::stride, ::stride]]
            if not colors.size:
                continue
            close = np.max(np.abs(colors - np.median(colors, axis=0)), axis=1) <= 20
            if close.mean() >= 0.7:
                best, best_count = (left, top, right, bottom), count
    return best


def edge_profile(rgb, axis):
    # 相邻像素之差的下标 i 对应两像素间的边界 i+1。压低 JPEG 的微弱噪声。
    delta = np.abs(np.diff(rgb, axis=axis)).max(axis=2)
    return np.maximum(delta - 7, 0).sum(axis=1 - axis, dtype=np.float64)


def phase(profile, origin, step):
    indices = (np.arange(len(profile)) + origin + 1) % step
    hist = np.bincount(indices, weights=profile, minlength=step)
    total = hist.sum()
    if not total:
        return origin % step, 0.0
    # 相邻列给少量权重，兼容轻度模糊。扣除均匀分布的预期值以排除小周期谐波。
    weight = 0.25
    peak = hist + weight * (np.roll(hist, -1) + np.roll(hist, 1))
    i = int(np.argmax(peak))
    return i, float(peak[i] / total - (1 + 2 * weight) / step)


def measure_grid(rgb, box, step):
    left, top, right, bottom = box
    crop = rgb[top:bottom, left:right].astype(np.int16)
    xp, yp = edge_profile(crop, 1), edge_profile(crop, 0)
    if step is None:
        # 长边至少要有四个周期。短边可以只包含一行字。
        limit = min(256, min(crop.shape[:2]), max(crop.shape[:2]) // 4)
        steps = range(2, limit + 1)
    else:
        steps = [step]
    ranked = []
    for size in steps:
        px, sx = phase(xp, left, size)
        py, sy = phase(yp, top, size)
        score = (sx + sy) / 2
        ranked.append(dict(step=size, phase_x=px, phase_y=py,
                           score=round(score, 5), score_x=round(sx, 5), score_y=round(sy, 5)))
    ranked.sort(key=lambda r: r["score"], reverse=True)
    if not ranked:
        raise ValueError("区域过小，无法推算网格。请指定 --box 和 --step")
    return ranked[:5]


def sample(rgb, x, y, right, bottom, step):
    """逐行取每格中心约一半边长区域的 RGB 中位数，避开块边界。"""
    rows, cols = (bottom - y) // step, (right - x) // step
    if rows < 1 or cols < 1:
        raise ValueError("给定区域内没有完整格子。请检查 --box 和 --step")
    pad = step // 4
    end = step - pad
    grid = np.empty((rows, cols, 3), dtype=np.uint8)
    for i in range(rows):
        yy = y + i * step
        band = rgb[yy + pad:yy + end, x:x + cols * step]
        tiles = band.reshape(end - pad, cols, step, 3)[:, :, pad:end, :]
        grid[i] = np.rint(np.median(tiles, axis=(0, 2)))
    return grid


def probe(rgb, box=None, step=None):
    h, w = rgb.shape[:2]
    warnings = []
    manual = box is not None
    mode = "manual"
    if not manual:
        box = find_bubble(rgb)
        mode = "bubble" if box else "full"
        if not box:
            warnings.append("未找到明显的大绿色气泡，已测量全图。建议使用 --box 指定文字区域")
            box = (0, 0, w, h)
    left, top, right, bottom = box
    if right > w or bottom > h:
        raise ValueError(f"框选超出图像范围，按 EXIF 校正后图像宽 {w}、高 {h}")
    if step is not None and not 2 <= step <= min(right - left, bottom - top):
        raise ValueError("--step 必须至少为 2 且不超过框选区域的短边")
    candidates = measure_grid(rgb, box, step)
    best = candidates[0]
    anchored = manual and step is not None
    size = best["step"]
    x, y = left, top
    if not anchored:
        if step is None and best["score"] < 0.07:
            raise ValueError("未发现清晰的周期性方格，请手动提供 --box 和 --step")
        x += (best["phase_x"] - left) % size
        y += (best["phase_y"] - top) % size
        if min(best["score_x"], best["score_y"]) < 0.12:
            warnings.append("至少一个方向的边缘周期较弱，请检查网格起点及格宽")
    grid = sample(rgb, x, y, right, bottom, size)
    if mode == "bubble":
        # 只在自动气泡内收掉外圈纯底色，用户指定的首格和空白格均保留。
        bg = np.median(grid, axis=(0, 1))
        fg = np.max(np.abs(grid - bg), axis=2) > max(18, bg.max() * 0.12)
        rows, cols = np.nonzero(fg)
        if rows.size:
            i, j = int(rows.min()), int(cols.min())
            grid = grid[i:int(rows.max()) + 1, j:int(cols.max()) + 1]
            x += j * size
            y += i * size
    rows, cols = grid.shape[:2]
    bounds = [x, y, x + cols * size, y + rows * size]
    diag = dict(image_size=[w, h], region_mode=mode, search_box=list(box),
                manual_origin=anchored, rows=rows, cols=cols, candidates=candidates,
                warnings=warnings)
    return dict(x=x, y=y, step=size, rgb=grid.tolist(), box=bounds, diagnostics=diag)


def main():
    parser = argparse.ArgumentParser(description="测量聊天截图的马赛克网格和每格 RGB 中位数")
    parser.add_argument("image", type=Path, help="输入图片")
    parser.add_argument("--box", type=parse_box, metavar="L,T,R,B",
                        help="左、上、右、下像素坐标，右下不含。与 --step 同用时固定首格左上角")
    parser.add_argument("--step", type=int, help="固定正方形格子的像素边长")
    parser.add_argument("--out", type=Path, default=Path("grid.json"), help="输出文件，默认 grid.json")
    args = parser.parse_args()
    try:
        with Image.open(args.image) as image:
            rgb = np.asarray(ImageOps.exif_transpose(image).convert("RGB"))
        result = probe(rgb, args.box, args.step)
        if args.out.resolve() == args.image.resolve():
            raise ValueError("输出文件不能覆盖原图")
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text(json.dumps(result, ensure_ascii=False, indent=None), encoding="utf-8")
    except (OSError, ValueError, Image.DecompressionBombError) as exc:
        parser.error(str(exc))
    diag = result["diagnostics"]
    for message in diag["warnings"]:
        print(f"警告：{message}", file=sys.stderr)
    label = {"bubble": "自动识别绿色气泡", "manual": "手动框选", "full": "全图"}[diag["region_mode"]]
    print(f"{label}，首格左上角 ({result['x']}, {result['y']})，格宽 {result['step']} 像素，"
          f"{diag['rows']} 行 × {diag['cols']} 列。测量数据已写入 {args.out}")


if __name__ == "__main__":
    main()
