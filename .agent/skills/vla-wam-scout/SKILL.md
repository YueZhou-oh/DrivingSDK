---
name: vla-wam-scout
description: >-
  This skill should be used when the user asks about the VLA/WAM (Vision-Language-Action
  / World Action Model) daily intelligence scout pipeline: generating or inspecting the
  daily Chinese report, collecting new arXiv papers / GitHub repositories / HuggingFace
  models, configuring local cron scheduling or the GitHub Actions automation, switching
  LLM endpoints (ModelScope public vs Huawei lingshu internal), or troubleshooting failed
  runs such as cron environment problems, missing proxy variables, wrong python
  interpreter, or empty reports.
version: 1.1.0
domain: vla-model
function: common
tags:
  - vla
  - wam
  - daily-report
  - automation
  - arxiv
author: ht030406
user-invocable: true
---

# VLA/WAM 每日情报采集器（vla-wam-scout）

## 功能概述

本仓库是一个自动搜寻 **VLA** 与 **WAM** 最新技术动态、产出每日中文情报日报的工具。
三个数据源：arXiv 新论文、GitHub 开源仓库、HuggingFace 新模型；LLM 批量提炼中文核心
亮点与"今日要点"。全部源码在 `src/`，产物在 `src/reports/`。

两种运行模式（同一套代码，共用 `src/reports/state.json` 去重记忆）：

- **本地模式**：`python src/run_daily.py` 手动跑，或 cron 定时跑（`src/run_daily_local.sh`）；
- **云端模式**：GitHub Actions 每日自动跑（LLM 端点必须公网可达，默认 ModelScope）。

支持两种 LLM 端点：ModelScope 公网 OpenAI 兼容接口（默认，GitHub runner 可用），
与华为内网灵枢（只能在能访问内网的机器上用，GitHub runner 永远连不上）。

> 本文件是给 agent 使用的"说明书"（skill）；人阅读的详细文档见仓库根 `README.md`。

## 目录结构

```
vla-wam-scout/
├── SKILL.md              <- 本文件：agent 入口
├── README.md             <- 人读文档（详细参数、双模式指南、FAQ）
└── src/                  <- 全部源码与配置
    ├── run_daily.py         主程序
    ├── run_daily_local.sh   本地 cron 包装脚本
    ├── config.py / state.py / report.py / summarize.py
    ├── sources/             （arxiv/github/hf 三个数据源）
    ├── requirements.txt
    ├── .env.example / .env  （本地配置）
    ├── reports/             （生成产物，已 gitignore）
    └── logs/                （运行日志，已 gitignore）
```

## 使用方式

- 用户要"今天的 VLA/WAM 情报 / 日报"时：先读 `<REPO_ROOT>/src/reports/latest.md`
  直接汇报报告要点；若文件缺失或为空，按步骤 1 手动运行一次；
- 用户要"采集/维护/排障/改配置"时：按下方操作步骤执行，排障先对照速查表；
- 用户直接要求使用本 skill 时：从步骤 1 开始。

`<REPO_ROOT>` 为 vla-wam-scout 仓库根目录（克隆所在位置），下文所有路径均相对仓库根。

## 输入

- `src/.env` 关键配置（由 `src/.env.example` 复制而来），支持两种配法：

**配法 A：ModelScope 公网（默认，推荐）**

```ini
LLM_API_KEY=sk-你的ModelScope令牌
LLM_BASE_URL=https://api-inference.modelscope.cn/v1/
LLM_MODEL=deepseek-ai/DeepSeek-V4.1-Flash
LLM_FALLBACK_MODELS=ZhipuAI/GLM-5.3-Flash,moonshotai/Kimi-K3
CA_CERT_FILE=
```

**配法 B：华为内网灵枢（仅内网机器）**

```ini
LLM_API_KEY=你的灵枢key
LLM_BASE_URL=https://computing.huawei.com/lingshu/api/v1
LLM_MODEL=DeepSeek-V4-Flash-0731
LLM_FALLBACK_MODELS=
CA_CERT_FILE=/root/.certs/lingshu_chain.pem
```

> 兼容旧配置名 `LINGSHU_API_KEY` / `LINGSHU_BASE_URL` / `LINGSHU_MODEL`（`LLM_*` 优先）。
> 其余可调参数（`LOOKBACK_DAYS`、`ARXIV_MAX_RESULTS`、`GITHUB_MAX_REPOS`、
> `HF_MAX_MODELS`、去重窗口等）见 `README.md` 环境变量全集。

- 去重状态：`src/reports/state.json`（**跨日去重记忆，切勿删除**；论文 14 天/仓库 7 天/
  模型 30 天不重复报道，star 飙升可重报）。运行依赖：只需要 `requests`。

## 操作步骤

### 1. 手动运行一次

```bash
cd <REPO_ROOT>
pip install -r src/requirements.txt
cp -n src/.env.example src/.env        # 首次；填 LLM_API_KEY 等
python src/run_daily.py
```

耗时 3~10 分钟（各数据源带礼貌性延时）。成功标准：`[5/5] … LLM 总结…` 后出现
`== 完成：…src/reports/daily-vla-wam-YYYY-MM-DD.md`，且报告顶部有「📌 今日要点」、
论文/仓库条目带中文 AI 亮点，**没有** `⚠️ AI 摘要异常` 行。

### 2. 查看与确认

- `src/reports/daily-vla-wam-YYYY-MM-DD.md`：当日完整日报；
- `src/reports/latest.md`：当日日报固定名拷贝（程序取用）；
- `src/reports/repos.md`：开源仓库数据表（可并入 daily-arxiv-vla 网站）；
- `src/logs/daily.log`（定时运行时）：全部运行日志。

### 3. 定时运行（本地 cron）

crontab 两个时段（双时段容错：今日报告已存在且非空则跳过，`FORCE_RUN=1` 可强制重跑）：

```
0 4 * * * <REPO_ROOT>/src/run_daily_local.sh    # 主时段：北京 12:00（UTC 04:00）
30 7 * * * <REPO_ROOT>/src/run_daily_local.sh   # 增补：北京 15:30，主时段失败自动补
```

`src/run_daily_local.sh` 自带三层健壮性：自动选择带 `requests` 的 python3（cron 最小
PATH 下 `/usr/bin/python3` 可能没有依赖）；无代理变量时从 `/etc/environment` 兜底
加载代理与 CA（有代理出口的机器需要）；空报告自动等 2 分钟重跑最多 2 次。
可选推送：仓库根建空文件 `.push_enabled` 且配好 git 凭据后，跑完自动 commit+push。
另：cron 环境不读 `.bashrc`（其有非交互防护），代理/CA 等环境变量需写入
`/etc/environment`。

### 4. GitHub Actions 云端（推荐主力）

- 仓库 Secrets 加 `MODELSCOPE_ACCESS_TOKEN`（必填）；Variables 可选
  `LLM_BASE_URL` / `LLM_MODEL` / `LLM_FALLBACK_MODELS` / `LOOKBACK_DAYS`；
- 工作流 `.github/workflows/daily-vla-wam.yml` 内置 `schedule: cron '0 4 * * *'`
  （北京 12:00，GitHub 可能延迟数小时）与 `workflow_dispatch` 手动触发；
- 提交日报为开关式：仓库 Variable `COMMIT_REPORTS=true` 时 bot 才把报告提交回仓库
  （默认不提交，公开仓库保持干净）；
- 报告内联排障：失败原因直接写进日报顶部 `⚠️ AI 摘要异常：<原因>`。

### 5. LLM 端点切换

- **ModelScope（公网默认）**：`LLM_BASE_URL=https://api-inference.modelscope.cn/v1/`，
  `CA_CERT_FILE` 留空；
- **灵枢（华为内网，仅内网机）**：`LLM_BASE_URL=https://computing.huawei.com/lingshu/api/v1`，
  `CA_CERT_FILE` 指向内网证书（自备，不在仓库内）；
- 灵枢**无公网 DNS**（公网查询 NXDOMAIN），GitHub runner 永远连不上——这是结构性限制。

### 6. 排障（按出现频率排序，对照日志与报告顶部）

| 现象 | 原因 | 处理 |
|---|---|---|
| 定时跑失败、手动跑成功 | cron 环境缺代理/CA 变量（代理配置在 `/root/.bashrc`，有非交互防护不加载；或选错 python） | `run_daily_local.sh` 已自动兜底（加载 `/etc/environment`、自动选解释器）；可 `env -i … bash` 复现对比 |
| 报告空（数据源全 0） | 网络瞬断 / 出口故障 | 已自动重试；手动重跑一次 |
| `⚠️ 401 … 服务端: Please bind your Alibaba Cloud account` | ModelScope 账号没绑定阿里云（token 有效但推理被拒） | modelscope.cn → 个人中心 → 绑定阿里云账号 |
| `⚠️ 401`（其他） | 令牌无效/过期 | 换新令牌 |
| `⚠️ NameResolutionError computing.huawei.com` | 公网不可解析灵枢 | 换 ModelScope 端点 |
| `⚠️ 429 限流` | 该模型限流 | 已自动换备用模型；仍频繁则调 `LLM_FALLBACK_MODELS` |
| `ModuleNotFoundError: requests`（cron） | 选错 python | 已自动选；确认日志 `使用 Python:` 行 |
| 报告条目骤减 | 去重生效（state.json 有过往标记） | 正常；仅报新增 |
| `src/reports/` 被误删 | 误以为生成文件可清理 | **不要整目录删除**；`state.json` 是去重记忆，删后全量重报几天；误删后直接重跑即可重建 |

## 输出

- `src/reports/daily-vla-wam-YYYY-MM-DD.md`（当日日报）、`latest.md`/`repos.md`（程序与
  网站取用）、`state.json`（去重记忆，应保留）；
- `src/logs/daily.log`（定时运行日志，含每次运行的 Python、代理加载与结果统计）；
- 云端模式额外产出 GitHub 提交（`COMMIT_REPORTS=true` 时）与 Actions 运行日志。

## 自检

1. 手动跑一次后：报告有「今日要点」、条目带 AI 摘要、无 `⚠️` 行；
2. 定时模式下：`tail src/logs/daily.log` 有 `使用 Python: …` 与 `===== 完成`；
   连续两天看报告日期正确、无重复报道（state.json 生效）；
3. 改配置（端点/模型/时段）后跑一次确认再离开。
