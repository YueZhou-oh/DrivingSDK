#!/usr/bin/env bash
# vla-wam-scout 本地每日定时运行（配合 crontab 使用）
# 用法：crontab 加入  ->  0 4 * * * /workspace/vla-wam-scout/src/run_daily_local.sh
# 说明：
#   - 本地走 .env 配置的 LLM 端点（默认仍是灵枢，内网可达）
#   - 结果写入 reports/（daily-vla-wam-YYYY-MM-DD.md / latest.md / repos.md / state.json）
#   - 若存在仓库根的 .push_enabled 文件且已配置 GitHub 凭据，则自动 commit + push 到仓库
# 日志：logs/daily.log
set -u
cd "$(dirname "$0")"
mkdir -p logs
LOG=logs/daily.log
LOCK=/tmp/vla_wam_scout.lock

echo "===== $(date -u '+%Y-%m-%d %H:%M:%S') UTC 开始 =====" >> "$LOG"

# cron 不读 /root/.bashrc（有非交互防护），而本机出口必须走代理（80.253.1.254:3128）。
# 若当前环境没有代理变量，则从 /etc/environment 加载（cron 通常经 pam_env 已加载，这里兜底）。
if [ -z "${http_proxy:-}" ] && [ -f /etc/environment ]; then
    set -a
    . /etc/environment
    set +a
    echo "  已从 /etc/environment 加载代理/CA 环境（cron 环境兜底）" >> "$LOG"
fi

# 双时段容错：今日报告已存在且非空（说明主时段已跑成功）则跳过；
# 主时段失败（报告缺失或为空）时，由增补时段自动补跑。FORCE_RUN=1 可强制重跑。
TODAY="$(date -u '+%Y-%m-%d')"
TODAY_REPORT="reports/daily-vla-wam-${TODAY}.md"
if [ "${FORCE_RUN:-0}" != "1" ] && [ -f "$TODAY_REPORT" ] \
   && ! grep -q "arXiv（0 篇）" "$TODAY_REPORT" 2>/dev/null; then
    echo "  今日报告已存在且非空（$TODAY_REPORT），跳过本次" >> "$LOG"
    echo "===== 跳过 $(date -u '+%Y-%m-%d %H:%M:%S') UTC =====" >> "$LOG"
    exit 0
fi

# 自动选择带 requests 的 python3（cron 的 PATH 只有 /usr/bin:/bin，/usr/bin/python3 可能没装依赖，
# 这里按优先级候选：项目 conda 环境 -> 当前 shell 的 python3 -> 常见位置，取第一个能 import requests 的）
PY=""
for cand in \
    "/root/anaconda3/envs/vla-wam-scout/bin/python3" \
    "$(command -v python3)" \
    "/root/anaconda3/envs/opendm/bin/python3" \
    "/usr/local/python3.11.15/bin/python3" \
    "/usr/bin/python3"; do
    if [ -n "$cand" ] && [ -x "$cand" ] && "$cand" -c "import requests" >/dev/null 2>&1; then
        PY="$cand"
        break
    fi
done
if [ -z "$PY" ]; then
    echo "!! 未找到带 requests 的 python3，无法运行（候选列表均 import 失败）" >> "$LOG"
    exit 1
fi
echo "  使用 Python: $PY" >> "$LOG"

# 防止重叠运行：上次未结束则跳过本次
# 网络偶发故障会产出空报告（数据源 0 篇），自动等 2 分钟重跑，最多 2 次
EMPTY_SIGN="数据源：arXiv（0 篇）/ GitHub（0 仓）/ HuggingFace（0 模型）"
attempt=0
while [ "$attempt" -lt 3 ]; do
    flock -n "$LOCK" "$PY" run_daily.py >> "$LOG" 2>&1 \
        || { echo "!! 本次运行失败（见上方日志），已跳过" >> "$LOG"; break; }
    if [ "$attempt" -lt 2 ] && grep -q "$EMPTY_SIGN" reports/latest.md 2>/dev/null; then
        attempt=$((attempt + 1))
        echo "  报告为空（疑似网络故障），${attempt}/2 次后重试…" >> "$LOG"
        sleep 120
        continue
    fi
    break
done

# 可选推送：仓库根目录存在 .push_enabled 才执行（需已配置 git 凭据）
if [ -f ../.push_enabled ] && git status --porcelain | grep -q "^ M reports/\|^?? reports/"; then
    git add reports/ || true
    if git diff --cached --quiet; then
        echo "reports 无变化，无需提交" >> "$LOG"
    else
        git commit -m "每日VLA/WAM情报更新 - $(date -u '+%Y-%m-%d') [local cron]" >> "$LOG" 2>&1 \
            && git push origin main >> "$LOG" 2>&1 \
            && echo "已推送至 GitHub" >> "$LOG" \
            || echo "!! git push 失败（检查凭据）" >> "$LOG"
    fi
fi

echo "===== 完成 $(date -u '+%Y-%m-%d %H:%M:%S') UTC =====" >> "$LOG"
