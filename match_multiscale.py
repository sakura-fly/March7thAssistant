# coding:utf-8
"""多尺度模板匹配：判断 PC 素材在真机截图上需要缩放多少才能匹配。

用法：
    python match_multiscale.py 截图.png 模板1.png 模板2.png ...
"""
import sys

import cv2
import numpy as np

SCALES = [round(0.5 + 0.05 * i, 2) for i in range(31)]  # 0.50 ~ 2.00


def main():
    shot = sys.argv[1]
    templates = sys.argv[2:]
    image = cv2.imread(shot, cv2.IMREAD_GRAYSCALE)
    print(f"截图 {shot} {image.shape[1]}×{image.shape[0]}")
    for path in templates:
        template = cv2.imread(path, cv2.IMREAD_GRAYSCALE)
        if template is None:
            print(f"  {path} 读取失败")
            continue
        best = (-1.0, None, None)
        for scale in SCALES:
            w = max(8, int(template.shape[1] * scale))
            h = max(8, int(template.shape[0] * scale))
            if w > image.shape[1] or h > image.shape[0]:
                continue
            resized = cv2.resize(template, (w, h), interpolation=cv2.INTER_AREA)
            scores = cv2.matchTemplate(image, resized, cv2.TM_CCOEFF_NORMED)
            _, score, _, loc = cv2.minMaxLoc(scores)
            if score > best[0]:
                best = (float(score), scale, loc)
        score, scale, loc = best
        print(f"  {path}\n    最佳 {score:.3f} @ scale={scale} 位置={loc} "
              f"原始尺寸 {template.shape[1]}×{template.shape[0]}")


if __name__ == "__main__":
    main()
