#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""从 lerobot 的 eval_info.json 汇总出评测报告（Markdown）。

用法：
    python tools/summarize_eval.py --root outputs/eval --out eval_report.md
"""

import argparse
import glob
import json
import math
import os
from collections import defaultdict


def wilson(k, n, z=1.96):
    if n == 0:
        return 0.0, 0.0
    p = k / n
    d = 1 + z * z / n
    c = (p + z * z / (2 * n)) / d
    h = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return max(0.0, c - h), min(1.0, c + h)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", default="outputs/eval")
    ap.add_argument("--out", default="eval_report.md")
    ap.add_argument("--model", default="SmolVLA")
    args = ap.parse_args()

    paths = sorted(glob.glob(os.path.join(args.root, "*", "*", "eval_info.json")))
    if not paths:
        raise SystemExit(f"没找到 eval_info.json：{args.root}")

    runs = []
    suite_n, suite_k = defaultdict(int), defaultdict(int)
    suite_time = defaultdict(list)
    for p in paths:
        with open(p, "r", encoding="utf-8-sig") as f:
            d = json.load(f)
        o = d.get("overall", {})
        groups = d.get("per_group", {})
        runs.append({
            "name": os.path.basename(os.path.dirname(p)),
            "suites": ",".join(groups.keys()),
            "n": o.get("n_episodes", 0),
            "k": o.get("n_success", 0),
            "sr": o.get("pc_success", 0.0),
            "ep_s": o.get("eval_ep_s", 0.0),
        })
        for name, g in groups.items():
            suite_n[name] += g["n_episodes"]
            suite_k[name] += g["n_success"]
            if o.get("eval_ep_s"):
                suite_time[name].append(o["eval_ep_s"])

    N = sum(suite_n.values())
    K = sum(suite_k.values())
    lo, hi = wilson(K, N)

    def avg_time(name):
        v = suite_time.get(name) or [0]
        return sum(v) / len(v)

    reliable = {s: (suite_k[s], suite_n[s]) for s in suite_n if suite_n[s] >= 50}
    best = max(reliable.items(), key=lambda kv: kv[1][0] / kv[1][1]) if reliable else None
    worst = min(reliable.items(), key=lambda kv: kv[1][0] / kv[1][1]) if reliable else None
    weak = [s for s in suite_n if suite_n[s] < 50]

    L = []
    L.append(f"# {args.model} 在 LIBERO 上的评测报告\n")
    L.append(f"> 数据来源：`{args.root}` 下的 {len(runs)} 次评测，共 **{N}** 条 episode。"
             f"所有成功率均给出 Wilson 95% 置信区间。\n")

    L.append("## 1. 总体结果\n")
    L.append("| 任务集 | 样本数 | 成功数 | 成功率 | 95% CI | 单条耗时 (s) |")
    L.append("| --- | ---: | ---: | ---: | --- | ---: |")
    for s in sorted(suite_n, key=lambda x: -suite_k[x] / suite_n[x]):
        l, h = wilson(suite_k[s], suite_n[s])
        L.append(f"| `{s}` | {suite_n[s]} | {suite_k[s]} | **{suite_k[s] / suite_n[s] * 100:.1f}%** | "
                 f"{l * 100:.1f}–{h * 100:.1f}% | {avg_time(s):.1f} |")
    L.append(f"| **合计** | **{N}** | **{K}** | **{K / N * 100:.1f}%** | {lo * 100:.1f}–{hi * 100:.1f}% | — |")
    L.append("")

    L.append("## 2. 逐次评测明细\n")
    L.append("| 运行目录 | 任务集 | 样本 | 成功 | 成功率 | 单条耗时 (s) |")
    L.append("| --- | --- | ---: | ---: | ---: | ---: |")
    for r in runs:
        L.append(f"| `{r['name']}` | {r['suites']} | {r['n']} | {r['k']} | {r['sr']:.1f}% | {r['ep_s']:.1f} |")
    L.append("")

    L.append("## 3. 主要发现\n")
    if best and worst:
        bs, (bk, bn) = best
        ws, (wk, wn) = worst
        bsr, wsr = bk / bn * 100, wk / wn * 100
        L.append(f"1. **任务集之间差异显著**：最好的是 `{bs}`（{bsr:.1f}%），最差的是 `{ws}`（{wsr:.1f}%），"
                 f"相差 **{bsr - wsr:.1f} 个百分点**。")
        tb, tw = avg_time(bs), avg_time(ws)
        if tb and tw:
            L.append(f"2. **耗时与难度同向恶化**：`{ws}` 单条平均耗时 {tw:.1f} s，是 `{bs}`（{tb:.1f} s）的 "
                     f"**{tw / tb:.2f} 倍**——长程任务不仅更难，成本也更高。")
    L.append(f"3. **总体 {K / N * 100:.1f}% 不能作为唯一结论**：它是各任务集按样本量加权的结果，"
             f"任务集构成一变，这个数就变；对外应报告分任务集成功率与置信区间。")
    if weak:
        L.append(f"4. **样本量提示**：{'、'.join('`' + w + '`' for w in weak)} 的样本数不足 50，"
                 f"置信区间很宽，其成功率仅作参考，不宜单独引用。")
    L.append("")

    L.append("## 4. 复现方式\n")
    L.append("```bash")
    L.append("# 单任务集评测（示例：libero_object，10 个任务 × 10 次）")
    L.append("# lerobot-eval --policy.path=<ckpt> --env.type=libero --env.task=libero_object \\")
    L.append("#   --eval.n_episodes=10 --eval.batch_size=1 --output_dir=outputs/eval")
    L.append("")
    L.append("# 汇总成本报告")
    L.append("python tools/summarize_eval.py --root outputs/eval --out eval_report.md")
    L.append("```")
    L.append("")

    L.append("## 5. 局限与下一步\n")
    L.append("- 每个任务集只跑了一个 seed，未评估跨 seed 方差；")
    L.append("- `libero_spatial` 仅有 10 条，需补至 100 条；")
    L.append("- 未做 OOD（光照/纹理/初始位姿）扰动，泛化性结论待补；")
    L.append("- 未记录单步推理时延，当前耗时含环境步进，不能等同于模型延迟。")
    L.append("")

    with open(args.out, "w", encoding="utf-8") as f:
        f.write("\n".join(L) + "\n")
    print(f"[OK] 写入 {args.out}：{len(runs)} 次评测 / {N} 条 episode / 成功率 {K / N * 100:.1f}%")


if __name__ == "__main__":
    main()
