# coding:utf-8
"""真机验证：建虚拟屏、启动游戏，等待加载到位后采样画面、测帧率与按键。

用法：
    python live_1080p.py [序列号] [720p|1080p] [--start] [--settle 秒] [--shots N]

--settle 是启动后固定等待的秒数（默认 90）。等待结束后连续保存 N 张间隔 3 秒的截图，
再统计帧率和按键送达情况。
"""
import sys
import time
from types import SimpleNamespace

import numpy as np

from module.config.platform import get_adb_display, get_ui_profile
from module.game.adb import AdbGameController
from module.logger import log
from utils.paths import error_screenshots_dir


def build_config(serial, resolution):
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


def lit_ratio(image):
    gray = np.asarray(image.convert("L"), dtype=np.uint8)
    return float((gray > 90).mean() * 100)


def measure_fps(controller, count=20):
    frames, begin = 0, time.monotonic()
    for _ in range(count):
        if controller.capture_frame(fresh=True):
            frames += 1
    spent = max(1e-6, time.monotonic() - begin)
    return frames, spent, frames / spent


def arg_value(flag, default):
    if flag in sys.argv:
        return int(sys.argv[sys.argv.index(flag) + 1])
    return default


def arg_text(flag, default=None):
    if flag in sys.argv:
        return sys.argv[sys.argv.index(flag) + 1]
    return default


def main():
    start_game = "--start" in sys.argv
    settle = arg_value("--settle", 90)
    shots = arg_value("--shots", 6)
    after = arg_value("--after", 0)
    tap_point = arg_text("--tap")
    tag = arg_text("--tag") or "live"

    # 逐项解析，遇到带值参数就跳过它的值，避免值被当成位置参数（也避免和分辨率同名时被误删）
    value_flags = {"--settle", "--shots", "--after", "--tap", "--tag", "--wait"}
    positional, index = [], 1
    while index < len(sys.argv):
        item = sys.argv[index]
        if item in value_flags:
            index += 2
            continue
        if not item.startswith("--"):
            positional.append(item)
        index += 1
    serial = positional[0] if positional else None
    resolution = positional[1] if len(positional) > 1 else "1080p"
    cfg = build_config(serial, resolution)
    target, dpi = get_adb_display(cfg)
    print(f"=== 虚拟屏 {target[0]}×{target[1]} dpi={dpi} 形态={get_ui_profile(cfg).name} "
          f"启动游戏={start_game} 等待={settle}s", flush=True)

    controller = AdbGameController(cfg=cfg, logger=log)
    try:
        environment = controller.connect()
        print(f"设备 {environment.device.serial} Android {environment.android_version} "
              f"(SDK {environment.sdk}) 游戏已安装={environment.game_installed}", flush=True)
        display_id = controller.prepare_display()
        print(f"虚拟屏 display_id={display_id}", flush=True)
        if start_game:
            controller.start_game_process()
            print("已请求启动游戏", flush=True)

        begin = time.monotonic()
        while time.monotonic() - begin < settle:
            time.sleep(5)
            elapsed = time.monotonic() - begin
            status = controller.get_runtime_status()
            print(f"  {elapsed:.0f}s：游戏运行={status.game_running} 帧率={status.capture_fps:.1f}", flush=True)

        if tap_point:
            x_text, y_text = tap_point.split(",")
            point = (float(x_text), float(y_text))
            print(f"点击 {point}：送达={controller.send_input('tap', x=point[0], y=point[1])}", flush=True)
            if after:
                print(f"点击后继续等待 {after}s", flush=True)
                deadline = time.monotonic() + after
                while time.monotonic() < deadline:
                    time.sleep(5)

        print("开始采样画面", flush=True)
        for index in range(shots):
            frame = controller.capture_frame(fresh=True)
            if frame:
                image = frame[0]
                path = f"{error_screenshots_dir()}/live-{tag}-{index}.png"
                image.save(path)
                print(f"  第 {index} 张：亮像素 {lit_ratio(image):.1f}% → {path}", flush=True)
            else:
                print(f"  第 {index} 张：无帧", flush=True)
            time.sleep(3)

        frames, spent, fps = measure_fps(controller)
        print(f"取帧 {frames}/20，用时 {spent:.2f}s，约 {fps:.1f} fps", flush=True)

        for keycode in ("ESCAPE", "BACK"):
            try:
                print(f"按键 {keycode} 送达={controller.send_key(keycode)}", flush=True)
            except Exception as error:  # noqa: BLE001 - 真机验证需要看原始错误
                print(f"按键 {keycode} 失败：{error!r}", flush=True)

        status = controller.get_runtime_status()
        print(f"状态：连接={status.connected} 服务={status.service_version} "
              f"display={status.display_id} 帧率={status.capture_fps:.1f} 错误={status.error_code}", flush=True)
    finally:
        controller.close()
        print("会话已关闭", flush=True)


if __name__ == "__main__":
    main()
