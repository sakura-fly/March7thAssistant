#!/usr/bin/env bash
# 带清理与现场 dump 启动货币战争。
#
# 跑前自动清理设备内存：停游戏 + 杀后台；可用内存仍不足时再停通讯类常驻进程。
# 每次失败都会把原始帧 + OCR 坐标写到 logs/probe/dump-<时间>/，
# 可用 Frame.from_ocr 离线标定区域，不必重跑。
#
# 用法：./run_cw_debug.sh
set -u
cd "$(dirname "$0")"

STAMP=$(date +%m%d-%H%M)
DUMP="logs/probe/dump-$STAMP"
LOG="logs/cw-debug-$STAMP.log"

free_mb() {
    adb shell "free -m" 2>/dev/null | awk '/Mem:/{print $4}' | tr -d '\r'
}

# —— 跑前清理内存 ——
echo "[清理] 停止游戏与后台应用…"
adb shell "am force-stop com.miHoYo.hkrpg; am kill-all; sync" >/dev/null 2>&1
sleep 2

FREE=$(free_mb)
echo "[清理] 可用内存: ${FREE:-未知} MB"

# 内存仍吃紧时，再停掉通讯/推送类常驻进程（不动投屏与系统服务）
if [ -n "${FREE:-}" ] && [ "$FREE" -lt 700 ] 2>/dev/null; then
    echo "[清理] 不足 700MB，停止微信/TIM/B站推送 等常驻进程"
    adb shell "am force-stop com.tencent.mm; am force-stop com.tencent.tim; am force-stop tv.danmaku.bili" >/dev/null 2>&1
    sleep 2
    echo "[清理] 清理后可用内存: $(free_mb) MB"
fi

# 保持唤醒，避免跑一半锁屏
adb shell "svc power stayon true; input keyevent KEYCODE_WAKEUP; wm dismiss-keyguard" >/dev/null 2>&1

mkdir -p "$DUMP"
echo "dump 目录: $DUMP"
echo "日志文件: $LOG"
echo

M7A_CW_DUMP_DIR="$DUMP" MARCH7TH_NON_INTERACTIVE=1 \
    march7/bin/python -u main.py currencywars 2>&1 | tee "$LOG"

echo
echo "完成。失败帧在 $DUMP"
