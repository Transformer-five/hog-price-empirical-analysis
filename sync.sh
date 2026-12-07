#!/usr/bin/env bash
# 一键同步本仓库到 GitHub：提交全部改动并推送
# 用法： ./sync.sh                （自动生成提交信息）
#        ./sync.sh "补充2026年1月数据"   （自定义提交信息）
set -e
cd "$(dirname "$0")"

MSG="${1:-update: $(date '+%Y-%m-%d %H:%M:%S')}"

git add -A
if git diff --cached --quiet; then
  echo "✔ 工作区没有新改动，无需同步"
  exit 0
fi

git commit -m "$MSG"
git push origin HEAD

echo "✔ 已同步到 GitHub"
git --no-pager log --oneline -1
