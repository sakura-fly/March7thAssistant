# coding:utf-8
"""批量多尺度匹配统计：PC 素材在一张真机截图上的可复用比例。

用法：
    python match_report.py 截图.png [素材目录] [阈值]

对每张模板在 0.6~1.6 倍范围内找最佳缩放与分数，输出命中率与明细。
"""
import sys
from collections import Counter
from pathlib import Path

import cv2

SCALES = [round(0.60 + 0.05 * i, 2) for i in range(21)]  # 0.60 ~ 1.60


def main():
    shot = sys.argv[1]
    root = Path(sys.argv[2] if len(sys.argv) > 2 else "assets/images")
    threshold = float(sys.argv[3]) if len(sys.argv) > 3 else 0.85

    image = cv2.imread(shot, cv2.IMREAD_GRAYSCALE)
    if image is None:
        raise SystemExit(f"读不到截图：{shot}")
    print(f"截图 {shot} {image.shape[1]}×{image.shape[0]}，阈值 {threshold}")

    rows = []
    for path in sorted(root.rglob("*.png")):
        template = cv2.imread(str(path), cv2.IMREAD_GRAYSCALE)
        if template is None or min(template.shape) < 24:
            continue
        best = (-1.0, None)
        for scale in SCALES:
            w = max(8, int(template.shape[1] * scale))
            h = max(8, int(template.shape[0] * scale))
            if w > image.shape[1] or h > image.shape[0]:
                continue
            resized = cv2.resize(template, (w, h), interpolation=cv2.INTER_AREA)
            score = float(cv2.matchTemplate(image, resized, cv2.TM_CCOEFF_NORMED).max())
            if score > best[0]:
                best = (score, scale)
        rows.append((best[0], best[1], path))

    rows.sort(reverse=True, key=lambda r: r[0])
    hit = [r for r in rows if r[0] >= threshold]
    print(f"参与匹配 {len(rows)} 张，命中 {len(hit)} 张（{len(hit) / max(1, len(rows)):.0%}）")
    groups = Counter(r[2].parent.relative_to(root).as_posix() for r in hit)
    print("按目录命中：")
    for name, count in groups.most_common(12):
        print(f"  {count:>3}  {name}")
    print("命中明细（前 25）：")
    for score, scale, path in hit[:25]:
        print(f"  {score:.3f} scale={scale:<5} {path}")
    print("最高分但未命中（前 10）：")
    for score, scale, path in [r for r in rows if r[0] < threshold][:10]:
        print(f"  {score:.3f} scale={scale:<5} {path}")


if __name__ == "__main__":
    main()
