# coding:utf-8
"""用 PC 版识别逻辑解析手机端截图，验证能否直接复用。

用法：
    python verify_cw_page.py 截图.png [--mobile]

--mobile 会启用触屏形态的模板缩放（等同 ADB 720p 下的行为）。
"""
import sys

from PIL import Image

from module.ocr import ocr
from tasks.weekly import currency_wars_ui as ui


def main():
    path = sys.argv[1]
    if "--mobile" in sys.argv:
        ui.MOBILE_TEMPLATE_SCALES = (1.25,)

    image = Image.open(path).convert("RGB")
    print(f"截图 {path} {image.size}，模板缩放={ui.MOBILE_TEMPLATE_SCALES or '原尺寸'}")

    raw = ocr.run(image)
    results = [(item["box"], (item["txt"], item["score"])) for item in raw]
    print(f"OCR 识别 {len(results)} 条")

    frame = ui.Frame.from_ocr(image, results)
    print(f"\n识别结果：page = {frame.page}")
    for name in ("stage", "gold", "capacity", "level", "exp", "hp", "season"):
        try:
            print(f"  {name} = {getattr(frame, name)}")
        except Exception as error:  # noqa: BLE001 - 探测脚本需要看原始错误
            print(f"  {name} 读取失败：{error!r}")

    texts = sorted({label.text for label in frame.labels})
    print(f"\n读到的文字（{len(texts)} 种）：")
    print("  " + " | ".join(texts[:40]))


if __name__ == "__main__":
    main()
