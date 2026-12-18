#!/usr/bin/env python3
"""用最小编辑距离比对原文和推测稿。仅使用 Python 3.10+ 标准库。"""

import argparse
import json
import sys
from pathlib import Path


MAX_CHARS = 50_000
MAX_CELLS = 8_000_000
DISPLAY_LIMIT = 24
MODES = (
    ("no_whitespace", "去空白，保留标点", lambda c: not c.isspace()),
    ("alnum", "只留汉字、字母和数字（str.isalnum）", str.isalnum),
    ("exact", "保留空格、制表符和换行", lambda c: True),
)
RULES = (
    "按 Unicode 码点计数。去掉文件开头的 UTF-8 BOM，将 CRLF 和单独的 CR 统一为 LF。"
    "精确模式保留所有末尾换行。区分大小写、全角和半角，不进行其他字符规范化。",
    "位置从 1 起算，指向统一换行后、排除提示前的完整文本。插入标在原文对应字符之前，"
    "文末插入标在原文长度加 1 的位置。删除在推测稿中的位置同理。",
    "以原文转换为推测稿。每次替换、插入或删除的代价均为 1。"
    "CER 等于编辑距离除以本模式的原文长度。原文为空时两个比率均无定义。"
    "1−CER 可以为负值，不代表识别置信度。",
)


def normalize(text):
    return text.replace("\r\n", "\n").replace("\r", "\n")


def read_text(path):
    # 限制实际读取量，避免先将超大文件读入内存。
    limit = 4 * MAX_CHARS + 3
    with path.open("rb") as f:
        data = f.read(limit + 1)
    if len(data) <= limit:
        text = normalize(data.decode("utf-8-sig"))
        if len(text) <= MAX_CHARS:
            return text
    raise ValueError(f"{path} 过长。每个文件最多 {MAX_CHARS:,} 个字符。")


def edits(a, b):
    """返回一条最短编辑路径。每项为操作及其在两个字符串中的零基起点。"""
    start = 0
    end_a, end_b = len(a), len(b)
    while start < min(end_a, end_b) and a[start] == b[start]:
        start += 1
    while start < min(end_a, end_b) and a[end_a - 1] == b[end_b - 1]:
        end_a -= 1
        end_b -= 1
    a, b = a[start:end_a], b[start:end_b]
    n, m = len(a), len(b)
    if not n:
        return [("insert", start, start + j) for j in range(m)]
    if not m:
        return [("delete", start + i, start) for i in range(n)]
    if n * m > MAX_CELLS:
        raise ValueError(
            f"去掉相同首尾后仍需比较 {n:,} × {m:,} 个位置，超过 "
            f"{MAX_CELLS:,} 的计算上限。请按双方已对齐的段落分批核对。"
        )

    # Wagner–Fischer。仅保留两行距离，每个内部格用一个字节记录回溯方向。
    # 最优路径可能不止一条。同分时优先对角线，再删除，最后插入。
    trace = bytearray(n * m)
    prev = list(range(m + 1))
    for i, x in enumerate(a, 1):
        row = [i]
        base = (i - 1) * m
        for j, y in enumerate(b, 1):
            cost = prev[j - 1] + (x != y)
            if prev[j] + 1 < cost:
                cost = prev[j] + 1
                trace[base + j - 1] = 1
            if row[-1] + 1 < cost:
                cost = row[-1] + 1
                trace[base + j - 1] = 2
            row.append(cost)
        prev = row

    path = []
    i, j = n, m
    while i or j:
        direction = 2 if not i else 1 if not j else trace[(i - 1) * m + j - 1]
        if direction == 1:
            i -= 1
            op = "delete"
        elif direction == 2:
            j -= 1
            op = "insert"
        else:
            i -= 1
            j -= 1
            if a[i] == b[j]:
                continue
            op = "replace"
        path.append((op, start + i, start + j))
    path.reverse()
    return path


def select(text, skip, keep):
    indexes = [i for i in range(skip, len(text)) if keep(text[i])]
    filtered = "".join(text[i] for i in indexes)
    indexes.append(len(text))
    return filtered, indexes


def compare(original, guess, skip, keep):
    a, ia = select(original, skip, keep)
    b, ib = select(guess, skip, keep)
    path = edits(a, b)
    counts = {"replace": 0, "insert": 0, "delete": 0}
    changes = []
    for op, i, j in path:
        counts[op] += 1
        changes.append({
            "op": op,
            "original_pos": ia[i] + 1,
            "guess_pos": ib[j] + 1,
            "original_char": "" if op == "insert" else a[i],
            "guess_char": "" if op == "delete" else b[j],
        })
    return {
        "original_length": len(a),
        "guess_length": len(b),
        "identical": a == b,
        "distance": len(path),
        "counts": counts,
        "cer": len(path) / len(a) if a else None,
        "one_minus_cer": 1 - len(path) / len(a) if a else None,
        "changes": changes,
    }


def report(original, guess, known_prefix=None):
    skip = 0
    if known_prefix is not None:
        prefix = normalize(known_prefix)
        if not prefix or not (original.startswith(prefix) and guess.startswith(prefix)):
            raise ValueError("已知前缀不能为空，且必须与双方开头逐字相同（包括空白和标点）。")
        skip = len(prefix)
    return {
        "rules": list(RULES),
        "excluded_prefix_length": skip,
        "modes": {
            name: compare(original, guess, skip, keep) for name, _, keep in MODES
        },
    }


def display(data):
    print(*data["rules"], sep="\n")
    print(f"两份文本各排除 {data['excluded_prefix_length']} 个已知前缀字符。")
    for name, title, _ in MODES:
        r = data["modes"][name]
        c = r["counts"]
        print(f"\n【{title}】原文 {r['original_length']} 字，推测稿 {r['guess_length']} 字")
        print(f"编辑距离 {r['distance']}，替换 {c['replace']}，插入 {c['insert']}，删除 {c['delete']}")
        if r["cer"] is None:
            print("CER 和 1−CER 无定义。")
        else:
            print(f"CER {r['cer']:.4%}，1−CER {r['one_minus_cer']:.4%}")
        for diff in r["changes"][:DISPLAY_LIMIT]:
            pos = diff["original_pos"]
            old, new = diff["original_char"], diff["guess_char"]
            if diff["op"] == "insert":
                print(f"  原文位置 {pos} 前插入 {new!r}")
            elif diff["op"] == "delete":
                print(f"  删除原文位置 {pos} 的 {old!r}")
            else:
                print(f"  原文位置 {pos} 的 {old!r} 替换为 {new!r}")
        if len(r["changes"]) > DISPLAY_LIMIT:
            print(f"  终端只列前 {DISPLAY_LIMIT} 处。使用 --out 可保存全部差异。")


def main():
    parser = argparse.ArgumentParser(description="逐字符比对两份 UTF-8 文本，输出三种口径的编辑距离。")
    parser.add_argument("original", type=Path, metavar="ORIGINAL.txt", help="原文")
    parser.add_argument("guess", type=Path, metavar="GUESS.txt", help="推测稿")
    parser.add_argument("--out", type=Path, metavar="REPORT.json", help="将完整结果保存为 UTF-8 JSON")
    parser.add_argument("--known-prefix", metavar="TEXT", help="校验并排除双方完全相同的已知前缀")
    args = parser.parse_args()
    try:
        if args.out and args.out.exists() and any(
            args.out.samefile(path) for path in (args.original, args.guess)
        ):
            parser.error("报告路径不能指向任一输入文件。")
        data = report(read_text(args.original), read_text(args.guess), args.known_prefix)
        if args.out:
            with args.out.open("w", encoding="utf-8", newline="\n") as f:
                json.dump(data, f, ensure_ascii=False, indent=2)
                f.write("\n")
        display(data)
    except UnicodeDecodeError:
        parser.error("输入文件无法按 UTF-8 解码，请将原文和推测稿保存为 UTF-8。")
    except (OSError, ValueError) as exc:
        parser.error(str(exc))


if __name__ == "__main__":
    for stream in (sys.stdout, sys.stderr):
        if hasattr(stream, "reconfigure"):
            stream.reconfigure(errors="backslashreplace")
    main()
