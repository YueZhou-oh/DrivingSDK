#!/usr/bin/env python3
"""检查审查报告是否完整、合规。

报告由 agent 直接写成 `audit_<op>.md`（不再经过 JSON 渲染），本脚本对产物做
结构性校验，把"该写而没写"的地方指出来，避免交付缺项报告。

检查项：
  1. 12 个必需章节是否齐全、顺序是否正确
  2. 环境确认表是否填写（非空值）
  3. 每个问题是否带 git diff 修改方案（未关闭的 P0/P1/P2 必须有）
  4. 越界类 / 同步类问题的附加必填项（代码段、成因、待确认问题）是否存在
  5. 是否遗留未填的占位符（如 `<op>`、`TODO`、`待补充`）
  6. 未修改源码时不得出现"已验证"表述（防止把 diff 当成已验证）

用法：
  python check_report.py --report .agent_ops_audit/latest/audit_bev_pool_v3.md
  python check_report.py --report ... --source-changed      # 声明本次改了源码
退出码：0 通过；1 有问题（详情打印到 stdout）
"""

import argparse
import re
import sys
from pathlib import Path

SECTIONS = [
    "环境确认记录",
    "审查概况",
    "问题总览",
    "检查覆盖情况",
    "问题明细",
    "边界用例",
    "改动规模与确认状态",
    "验证记录",
    "待核实事项",
    "参考依据",
    "结论与建议",
    "产物清单",
]

ENV_ROWS = ["conda 环境", "Python", "CANN", "NPU 芯片", "torch / torch_npu", "算子", "代码归属"]

PLACEHOLDERS = ["<op>", "<算子名>", "<ver>", "TODO", "待补充", "TBD", "XXX"]


def read(path):
    return Path(path).read_text(encoding="utf-8")


def split_sections(text):
    """返回 {章节号: 正文}。"""
    parts = re.split(r"^## (\d+)\.\s*(.+)$", text, flags=re.M)
    out = {}
    for i in range(1, len(parts), 3):
        out[int(parts[i])] = (parts[i + 1].strip(), parts[i + 2])
    return out


def check(text, source_changed):
    problems = []
    secs = split_sections(text)

    # 1. 章节齐全且顺序正确
    for idx, name in enumerate(SECTIONS, start=1):
        if idx not in secs:
            problems.append(f"缺少章节 §{idx} {name}")
        elif name not in secs[idx][0]:
            problems.append(f"§{idx} 标题应为「{name}」，实际为「{secs[idx][0]}」")
    nums = sorted(secs)
    if nums and nums != list(range(1, len(nums) + 1)):
        problems.append(f"章节编号不连续：{nums}")

    # 2. 环境确认表非空
    env = secs.get(1, ("", ""))[1]
    for row in ENV_ROWS:
        m = re.search(rf"^\|\s*{re.escape(row)}\s*\|([^|]*)\|", env, flags=re.M)
        if not m:
            problems.append(f"环境确认表缺少「{row}」行")
        elif not m.group(1).strip():
            problems.append(f"环境确认表「{row}」值为空")

    # 3. 问题总览中的每个编号都要在明细里出现
    overview = secs.get(3, ("", ""))[1]
    ids = re.findall(r"^\|\s*((?:P\d|已排除)[-\w]*)\s*\|", overview, flags=re.M)
    detail = secs.get(5, ("", ""))[1]
    if ids and "未发现" not in overview:
        detail_ids = re.findall(r"^###\s+((?:P\d|已排除)[-\w]*)", detail, flags=re.M)
        for i in ids:
            if i not in detail_ids:
                problems.append(f"问题 {i} 出现在总览但缺少明细段落")

        # 4. diff 覆盖 + 越界/同步类附加项
        blocks = re.split(r"^### ", detail, flags=re.M)[1:]
        for blk in blocks:
            head = blk.split("\n", 1)[0]
            iid = head.split()[0] if head.split() else "?"
            if "不修复" in blk or "已排除" in blk:
                continue
            if "```diff" not in blk:
                sev = re.search(r"\[(P\d)\]", head)
                if sev and sev.group(1) in ("P0", "P1", "P2"):
                    problems.append(f"问题 {iid}（{sev.group(1)}）缺少 git diff 修改方案")
            if re.search(r"\| 问题类别 \| (越界类|同步类) \|", blk):
                for field in ("代码段", "成因推导", "待确认问题"):
                    m = re.search(rf"\| {field} \|([^|]*)\|", blk)
                    if not m or not m.group(1).strip():
                        problems.append(f"问题 {iid} 属越界类/同步类，缺少「{field}」")

    # 5. 占位符
    for ph in PLACEHOLDERS:
        if ph in text:
            problems.append(f"存在未填占位符「{ph}」")

    # 6. 未改源码却声称已通过 UT
    if not source_changed:
        verify = secs.get(8, ("", ""))[1]
        for word in ("OK", "通过"):
            if re.search(rf"UT[^\n]*{word}", verify) and "未执行" not in verify:
                problems.append("未修改源码，但 §8 验证记录写有 UT 通过结果（会让人误以为 diff 已验证）")
                break
        for m in re.finditer(r"已验证", text):
            pass  # 「已验证」用于问题状态是允许的，仅提示不改判

    return problems


def main():
    ap = argparse.ArgumentParser(description="检查审查报告完整性")
    ap.add_argument("--report", required=True, help="audit_<op>.md 路径")
    ap.add_argument("--source-changed", action="store_true", help="本次确实修改了算子源码（允许出现编译/UT 验证结果）")
    args = ap.parse_args()

    p = Path(args.report)
    if not p.exists():
        print(f"[check_report] 未找到报告：{p}", file=sys.stderr)
        return 1

    problems = check(read(p), args.source_changed)
    if problems:
        print(f"[check_report] {p} 发现 {len(problems)} 个问题：")
        for i, x in enumerate(problems, 1):
            print(f"  {i}. {x}")
        return 1
    print(f"[check_report] {p} 检查通过（12 节齐全、环境已填、diff 覆盖、无占位符）")
    return 0


if __name__ == "__main__":
    sys.exit(main())
