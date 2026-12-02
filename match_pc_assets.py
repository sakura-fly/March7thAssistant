# coding:utf-8
"""把 1080p 真机截图与 PC 端素材做模板匹配，判断能否直接复用。

用法：
    python match_pc_assets.py 截图.png [素材目录] [阈值]

输出匹配分数最高的素材，并保存标注图 logs/screenshots/match-<截图名>.png。
"""
import sys
from pathlib import Path

import cv2
import numpy as np

from utils.paths import error_screenshots_dir


def main():
    shot = sys.argv[1] if len(sys.argv) > 1 else f"{error_screenshots_dir()}/live-enter-0.png"
    root = Path(sys.argv[2] if len(sys.argv) > 2 else "assets/images")
    threshold = float(sys.argv[3]) if len(sys.argv) > 3 else 0.8

    image = cv2.imread(shot, cv2.IMREAD_GRAYSCALE)
    if image is None:
        raise SystemExit(f"读不到截图：{shot}")
    print(f"截图 {shot} 尺寸 {image.shape[1]}×{image.shape[0]}")
    print(f"素材目录 {root} 共 {len(list(root.rglob('*.png')))} 张 PNG")

    results = []
    for path in sorted(root.rglob("*.png")):
        template = cv2.imread(str(path), cv2.IMREAD_GRAYSCALE)
        if template is None or min(template.shape) < 24:
            continue
        if template.shape[0] > image.shape[0] or template.shape[1] > image.shape[1]:
            continue
        scores = cv2.matchTemplate(image, template, cv2.TM_CCOEFF_NORMED)
        _, best, _, loc = cv2.minMaxLoc(scores)
        results.append((float(best), path, loc, template.shape))

    results.sort(reverse=True, key=lambda item: item[0])
    hit = [item for item in results if item[0] >= threshold]
    print(f"命中（≥{threshold}）：{len(hit)} 项")
    for score, path, loc, shape in hit[:20]:
        print(f"  {score:.3f}  {path}  at {loc} size {shape[1]}×{shape[0]}")
    print("分数前 15：")
    for score, path, loc, shape in results[:15]:
        print(f"  {score:.3f}  {path}")

    annotated = cv2.cvtColor(image, cv2.COLOR_GRAY2BGR)
    for score, path, loc, shape in hit[:8]:
        cv2.rectangle(annotated, loc, (loc[0] + shape[1], loc[1] + shape[0]), (0, 0, 255), 3)
        cv2.putText(annotated, f"{score:.2f}", (loc[0], max(20, loc[1] - 8)),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 0, 255), 2)
    out = Path(error_screenshots_dir()) / f"match-{Path(shot).stem}.png"
    cv2.imwrite(str(out), annotated)
    print(f"标注图已保存 {out}")


if __name__ == "__main__":
    main()
