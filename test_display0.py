# coding:utf-8
"""验证 display 0（主屏）模式：不建虚拟屏，直接在物理屏上跑。

前置：手机主屏已设为 1280×720 / 240dpi
    adb shell wm size 1280x720; adb shell wm density 240

用法：
    python test_display0.py [序列号] [--tap 0.79,0.055] [--keys ESCAPE]
"""
import sys
import time
from pathlib import Path
from types import SimpleNamespace

from module.game.adb import AdbGameController
from module.logger import log
from utils.paths import logs_dir


def build_config(serial):
    return SimpleNamespace(
        control_backend="adb",
        adb_resolution="720p",
        adb_serial=serial,
        adb_device_type="emulator",  # 强制走 display 0
        adb_path=None,
        adb_service_jar=None,
        adb_tap_ms=50,
        ui_profile="touch_720",
    )


def arg_text(flag, default=None):
    if flag in sys.argv:
        return sys.argv[sys.argv.index(flag) + 1]
    return default


def main():
    flags = {"--tap", "--keys"}
    positional, index = [], 1
    while index < len(sys.argv):
        item = sys.argv[index]
        if item in flags:
            index += 2
            continue
        if not item.startswith("--"):
            positional.append(item)
        index += 1
    serial = positional[0] if positional else None
    tap_point = arg_text("--tap")
    keys = arg_text("--keys", "")

    controller = AdbGameController(cfg=build_config(serial), logger=log)
    try:
        environment = controller.connect()
        print(f"设备 {environment.device.serial} Android {environment.android_version} "
              f"类型={environment.device_type} 屏幕={environment.display_size}", flush=True)
        display_id = controller.prepare_display()
        print(f"display_id={display_id}（0 表示主屏模式）", flush=True)

        if "--start" in sys.argv:
            controller.start_game_process()
            print("已启动看门狗（游戏在前台时不会重启）", flush=True)
            time.sleep(3)

        frame = controller.capture_frame(fresh=True)
        print(f"首帧：{'无' if not frame else frame[0].size}", flush=True)
        if frame:
            before = str(Path(logs_dir()) / "probe/display0-before.png")
            frame[0].save(before)
            print(f"已保存 {before}", flush=True)

        if keys:
            for key in (k.strip() for k in keys.split(",") if k.strip()):
                print(f"按键 {key} 送达={controller.send_key(key)}", flush=True)
                time.sleep(2)

        if tap_point:
            x_text, y_text = tap_point.split(",")
            delivered = controller.send_input("tap", x=float(x_text), y=float(y_text))
            print(f"点击 ({x_text},{y_text}) 送达={delivered}", flush=True)
            time.sleep(4)

        frame = controller.capture_frame(fresh=True)
        if frame:
            after = str(Path(logs_dir()) / "probe/display0-after.png")
            frame[0].save(after)
            print(f"已保存 {after}", flush=True)

        status = controller.get_runtime_status()
        print(f"状态：连接={status.connected} display={status.display_id} "
              f"游戏运行={status.game_running} 帧率={status.capture_fps:.1f} 错误={status.error_code}", flush=True)
    finally:
        controller.close()
        print("会话已关闭", flush=True)


if __name__ == "__main__":
    main()
