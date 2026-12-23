#!/usr/bin/env python3
"""算子 UT 运行与结果提取工具（配合仓库自带编译方式使用）。

前置条件：已用仓库官方方式编译并安装 whl，见 verification-ladder.md：
    bash ci/build.sh --python=<ver>
    pip3 install --force-reinstall --no-deps dist/mx_driving-*.whl

功能：
  1. 定位算子对应的 UT 文件（tests/torch/test_<op>.py 等）；
  2. 在 tests/torch/ 目录下运行 UT（与仓库 README 的运行方式一致），保存完整日志；
  3. 从日志中结构化提取 通过/失败/错误 用例，输出便于写入报告的摘要。

用法：
  python run_ut.py --operator add_relu
  python run_ut.py --operator add_relu --case test_npu_add_relu -v
  python run_ut.py --operator add_relu --dry-run     # 仅列出将执行的命令

注意：
  * 本脚本不修改源码；失败信息原样保留在日志中，不改变用例语义。
  * 单个用例要能区分修复前后行为，见 ut-boundary-cases.md。
"""

import argparse
import os
import re
import subprocess
import sys
import time
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[4]

# unittest 风格： "FAIL: test_x (module.Class.test_x)" / "ERROR: test_x (...)"
CASE_RE = re.compile(r"^(FAIL|ERROR):\s+(\S+)\s+\(([^)]+)\)")
# 失败摘要行
SUMMARY_RE = re.compile(r"^(FAILED|OK)\b.*")
RAN_RE = re.compile(r"^Ran (\d+) tests? in ([\d.]+)s")
TRACE_RE = re.compile(
    r"^\s*(RuntimeError|AssertionError|ValueError|TypeError|ImportError|AttributeError|IndexError|KeyError|OSError|torch\.\w*Error)\b.*"
)


def find_repo_root(start: Path) -> Path:
    for candidate in [start, *start.parents]:
        if (candidate / "setup.py").exists() and (candidate / "kernels").is_dir():
            return candidate
    return REPO_ROOT


def candidate_test_files(repo: Path, operator: str):
    """按常见命名推断算子 UT 文件。"""
    names = {operator, operator.replace("-", "_")}
    out = []
    torch_dir = repo / "tests" / "torch"
    for name in sorted(names):
        for pattern in (f"test_{name}.py", f"test_{name}_*.py", f"*_{name}_test.py"):
            for path in sorted(torch_dir.glob(pattern)):
                if path not in out:
                    out.append(path)
    return out


def resolve_output_dir(repo, out_dir=None):
    """UT 日志目录：<run>/logs/。显式指定 > .agent_ops_audit/latest > .agent_ops_audit/。"""
    if out_dir:
        d = Path(out_dir)
        if not d.is_absolute():
            d = repo / d
    else:
        latest = repo / ".agent_ops_audit" / "latest"
        d = latest if latest.exists() else repo / ".agent_ops_audit"
    # 统一收敛到 logs/ 子目录，避免与报告、结构化产物混在一起
    d = d / "logs"
    d.mkdir(parents=True, exist_ok=True)
    return d


def run_ut(repo, test_file, case=None, verbose=False, timeout=1800, extra_env=None, out_dir=None):
    # 与仓库 README 一致：在 tests/torch/ 下运行，按文件名调用脚本
    test_path = Path(test_file)
    tests_dir = repo / "tests" / "torch"
    cwd = tests_dir if test_path.parent == tests_dir else repo
    name = test_path.name

    cmd = [sys.executable, name]
    if case:
        cmd += ["-k", case]
    if verbose:
        cmd.append("-v")

    env = dict(os.environ)
    if extra_env:
        env.update(extra_env)

    # 中间产物统一写入 {project}/.agent_ops_audit/latest/（--out-dir 可覆盖）
    log_dir = resolve_output_dir(repo, out_dir)
    log_file = log_dir / f"ut_{Path(test_file).stem}.log"

    t0 = time.time()
    with open(log_file, "w", encoding="utf-8", errors="replace") as fh:
        proc = subprocess.run(
            cmd, cwd=str(cwd), env=env, stdout=fh, stderr=subprocess.STDOUT, timeout=timeout, check=False
        )
    return {
        "command": " ".join(cmd),
        "cwd": str(cwd),
        "exit_code": proc.returncode,
        "log_file": str(log_file),
        "duration_s": round(time.time() - t0, 2),
    }


def parse_log(log_file):
    """从 UT 日志提取结构化结果。"""
    text = Path(log_file).read_text(encoding="utf-8", errors="replace")
    lines = text.splitlines()

    cases = []
    for idx, line in enumerate(lines):
        m = CASE_RE.match(line.strip())
        if m:
            kind, name, loc = m.group(1), m.group(2), m.group(3)
            detail = ""
            for follow in lines[idx + 1 : idx + 40]:
                tm = TRACE_RE.match(follow)
                if tm:
                    detail = follow.strip()
                    break
            cases.append({"status": kind, "case": name, "location": loc, "detail": detail[:400]})

    total = None
    m = RAN_RE.search(text)
    if m:
        total = int(m.group(1))
    summary = ""
    for line in lines:
        if SUMMARY_RE.match(line.strip()):
            summary = line.strip()
    return {
        "ran": total,
        "summary": summary,
        "failed_cases": cases,
        "log_file": str(log_file),
    }


def main():
    parser = argparse.ArgumentParser(description="算子 UT 运行与结果提取")
    parser.add_argument("--operator", required=True, help="算子名，如 add_relu")
    parser.add_argument("--test-file", default=None, help="显式指定 UT 文件路径")
    parser.add_argument("--case", default=None, help="只运行匹配的用例名")
    parser.add_argument("-v", "--verbose", action="store_true")
    parser.add_argument("--timeout", type=int, default=1800)
    parser.add_argument("--out-dir", default=None, help="中间产物目录，默认 {project}/.agent_ops_audit/latest")
    parser.add_argument("--dry-run", action="store_true", help="只输出将执行的命令")
    args = parser.parse_args()

    repo = find_repo_root(Path.cwd())

    if args.test_file:
        # 相对路径优先按 tests/torch/ 解析（UT 都在该目录），再退回仓库根
        tf = Path(args.test_file)
        if tf.is_absolute():
            test_file = tf
        else:
            in_tests = repo / "tests" / "torch" / tf
            test_file = in_tests if in_tests.exists() else (repo / tf)
        if not test_file.exists():
            print(f"[run_ut] 未找到 UT 文件：{test_file}")
            return 2
    else:
        found = candidate_test_files(repo, args.operator)
        if not found:
            print(f"[run_ut] 未找到 {args.operator} 的 UT 文件（tests/torch/test_{args.operator}*.py）")
            print("[run_ut] 可用 --test-file 显式指定，或在 tests/torch/ 下新建边界用例。")
            return 2
        test_file = found[0]
        if len(found) > 1:
            print(f"[run_ut] 匹配到多个 UT，使用第一个：{test_file.relative_to(repo)}")
            for extra in found[1:]:
                print(f"[run_ut]   其他候选：{extra.relative_to(repo)}")

    print(f"[run_ut] UT 文件：{test_file}")

    if args.dry_run:
        tests_dir = repo / "tests" / "torch"
        cwd = tests_dir if test_file.parent == tests_dir else repo
        cmd = [sys.executable, test_file.name]
        if args.case:
            cmd += ["-k", args.case]
        if args.verbose:
            cmd.append("-v")
        print(f"[run_ut] 将执行（工作目录：{cwd}）：{' '.join(cmd)}")
        return 0

    result = run_ut(repo, test_file, case=args.case, verbose=args.verbose, timeout=args.timeout, out_dir=args.out_dir)
    print(f"[run_ut] 退出码 {result['exit_code']}，耗时 {result['duration_s']}s")
    print(f"[run_ut] 日志：{result['log_file']}")

    parsed = parse_log(result["log_file"])
    if parsed["ran"] is not None:
        print(f"[run_ut] 用例总数：{parsed['ran']}")
    if parsed["summary"]:
        print(f"[run_ut] 摘要：{parsed['summary']}")
    if parsed["failed_cases"]:
        print(f"[run_ut] 失败/错误用例 {len(parsed['failed_cases'])} 个：")
        for c in parsed["failed_cases"]:
            print(f"  - [{c['status']}] {c['case']} @ {c['location']}")
            if c["detail"]:
                print(f"      {c['detail']}")
    else:
        print("[run_ut] 未从日志解析到失败用例。")

    return 0 if result["exit_code"] == 0 else 1


if __name__ == "__main__":
    sys.exit(main())
