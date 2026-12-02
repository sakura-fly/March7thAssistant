# coding:utf-8
"""真机链路验证：走真实 AdbGameController 抓帧，再用货币战争识别逻辑解析。

与 verify_cw_page.py 的区别是这里不读本地图片，而是走完整的 ADB 取帧路径
（含竖缝修补），用来确认线上链路本身的识别结果。

前置：手机主屏已设为 1280×720 / 240dpi
    adb shell wm size 1280x720; adb shell wm density 240

用法：
    python live_cw_check.py [序列号] [--save 文件名]
"""
import sys
from pathlib import Path
from types import SimpleNamespace

from module.game.adb import AdbGameController
from module.logger import log
from utils.paths import logs_dir
from module.ocr import ocr
from tasks.weekly import currency_wars_ui as ui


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


def main():
    value_flags = {"--save"}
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
    save = str(Path(logs_dir()) / "probe/live-cw.png")
    if "--save" in sys.argv:
        save = sys.argv[sys.argv.index("--save") + 1]

    ui.MOBILE_TEMPLATE_SCALES = (1.25,)
    controller = AdbGameController(cfg=build_config(serial), logger=log)
    try:
        environment = controller.connect()
        print(f"设备 {environment.device.serial} Android {environment.android_version}", flush=True)
        print(f"display_id={controller.prepare_display()}", flush=True)

        frame = controller.capture_frame(fresh=True)
        if not frame:
            print("取帧失败", flush=True)
            return 1
        image, pixels, _ = frame
        print(f"取帧 {image.size} 裁剪={pixels}", flush=True)
        image.save(save)
        print(f"已保存 {save}", flush=True)

        raw = ocr.run(image)
        results = [(item["box"], (item["txt"], item["score"])) for item in raw]
        page = ui.Frame.from_ocr(image, results)
        print(f"\npage = {page.page}", flush=True)
        for name in ("stage", "capacity", "gold", "level", "exp", "hp", "season",
                     "shop_open", "board_advance", "preparation_banner"):
            try:
                print(f"  {name} = {getattr(page, name)}", flush=True)
            except Exception as error:  # noqa: BLE001 - 探测脚本要看原始错误
                print(f"  {name} 读取失败：{error!r}", flush=True)
        print("\n文字：" + " | ".join(item["txt"] for item in raw if item["txt"].strip()), flush=True)
        return 0
    finally:
        controller.close()


if __name__ == "__main__":
    sys.exit(main())
