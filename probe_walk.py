# coding:utf-8
"""真机探测：按坐标序列导航并逐步截图，用于标定手机端界面。

用法：
    python probe_walk.py [序列号] --seq "0.79,0.05;0.22,0.16" [--settle 90] [--enter 60]

固定步骤：建 720p 虚拟屏 → 启动游戏 → 等待 → 点「点击进入」→ 等待，
然后按 --seq 里的坐标依次点击，每次点击后 3 秒截图到 logs/probe/step-N.png。
"""
import sys
import time
from pathlib import Path
from types import SimpleNamespace

from module.game.adb import AdbGameController
from module.logger import log
from utils.paths import logs_dir

OUT = Path(logs_dir()) / "probe"


def build_config(serial, resolution="720p"):
    return SimpleNamespace(
        control_backend="adb",
        adb_resolution=resolution,
        adb_serial=serial,
        adb_device_type="physical",
        adb_path=None,
        adb_service_jar=None,
        adb_tap_ms=50,
        ui_profile="touch_720",
    )


def arg_value(flag, default):
    if flag in sys.argv:
        return int(sys.argv[sys.argv.index(flag) + 1])
    return default


def arg_text(flag, default=None):
    if flag in sys.argv:
        return sys.argv[sys.argv.index(flag) + 1]
    return default


def shoot(controller, name):
    frame = controller.capture_frame(fresh=True)
    if not frame:
        print(f"  {name}: 无帧", flush=True)
        return False
    path = OUT / f"{name}.png"
    frame[0].save(path)
    print(f"  {name} → {path}", flush=True)
    return True


def tap(controller, x, y, label=""):
    try:
        delivered = controller.send_input("tap", x=x, y=y)
        print(f"  点击 ({x:.3f},{y:.3f}) {label} 送达={delivered}", flush=True)
    except Exception as error:  # noqa: BLE001 - 真机探测要看原始错误
        print(f"  点击 ({x:.3f},{y:.3f}) 失败：{error!r}", flush=True)


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    resolution = arg_text("--res", "720p")
    settle = arg_value("--settle", 90)
    enter = arg_value("--enter", 60)
    seq = arg_text("--seq", "")
    keys = arg_text("--keys", "")
    flags_with_value = {"--settle", "--enter", "--seq", "--res", "--keys"}
    positional, index = [], 1
    while index < len(sys.argv):
        item = sys.argv[index]
        if item in flags_with_value:
            index += 2
            continue
        if not item.startswith("--"):
            positional.append(item)
        index += 1
    serial = positional[0] if positional else None

    steps = []
    for chunk in seq.split(";"):
        chunk = chunk.strip()
        if not chunk:
            continue
        parts = [p.strip() for p in chunk.split(",")]
        if len(parts) < 2:
            continue
        # 支持 "x,y" 和 "x,y,等待秒数"
        wait = int(parts[2]) if len(parts) > 2 else 3
        steps.append((float(parts[0]), float(parts[1]), wait))

    controller = AdbGameController(cfg=build_config(serial, resolution), logger=log)
    try:
        environment = controller.connect()
        print(f"设备 {environment.device.serial} Android {environment.android_version} "
              f"游戏已安装={environment.game_installed}", flush=True)
        display_id = controller.prepare_display()
        print(f"虚拟屏 display_id={display_id}（{resolution}）", flush=True)
        controller.start_game_process()
        print(f"等待游戏启动 {settle}s", flush=True)
        time.sleep(settle)

        shoot(controller, "step-00-login")
        tap(controller, 0.5, 0.93, "点击进入")
        print(f"等待进入游戏 {enter}s", flush=True)
        time.sleep(enter)
        shoot(controller, "step-01-main")

        for key in (k.strip() for k in keys.split(",") if k.strip()):
            try:
                print(f"  按键 {key} 送达={controller.send_key(key)}", flush=True)
            except Exception as error:  # noqa: BLE001
                print(f"  按键 {key} 失败：{error!r}", flush=True)
            time.sleep(2)
            shoot(controller, f"key-{key.lower()}")

        for number, (x, y, wait) in enumerate(steps, start=1):
            tap(controller, x, y, f"第 {number} 步")
            time.sleep(wait)
            shoot(controller, f"step-{number + 1:02d}")
    finally:
        controller.close()
        print("会话已关闭", flush=True)


if __name__ == "__main__":
    main()
