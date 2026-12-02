"""ADB 直连 1080p 时，导航栏素材要按画面比例换算后再匹配。

导航里的页签选中态只在一小条区域里核对，这条区域在触屏素材里是 720p 坐标。
1080p 虚拟屏的画面是它的 1.5 倍，旧实现直接用 720p 坐标裁剪、模板也不放大，
结果「星际和平指南」永远识别不出来，货币战争入口卡在第一步。
"""

import importlib
import logging

import cv2
import numpy as np
from PIL import Image

screen_module = importlib.import_module("module.screen.screen")

TOUCH_WIDTH = 1280
ADB_1080_WIDTH = 1920
NAV_REGION = [90, 84, 1198, 144]  # 与 assets/touch_720/screens.json 中 guide2..guide6 一致


class _Profile:
    def __init__(self, name, resolution):
        self.name = name
        self.resolution = resolution

    def resolve_image_path(self, path):
        return path


def _template(size=(100, 60)):
    """造一张带明显特征的页签模板：白底、深色圆环与角标，方便模板匹配定位。"""
    image = Image.new("RGB", size, (246, 246, 248))
    pixels = np.asarray(image).copy()
    height, width = pixels.shape[:2]
    center = (width // 2, height // 2)
    yy, xx = np.mgrid[:height, :width]
    ring = np.abs(np.hypot(xx - center[0], yy - center[1]) - 18) < 7
    pixels[ring] = (32, 32, 36)
    pixels[:6, :6] = (200, 40, 40)
    pixels[-6:, -6:] = (40, 40, 200)
    return Image.fromarray(pixels)


def _frames(tmp_path):
    """生成 720p 画面和它的 1.5 倍版本（1080p），页签画在导航栏区域里。"""
    template = _template()
    template_path = tmp_path / "guide.png"
    template.save(template_path)

    background = (20, 24, 32)
    touch = Image.new("RGB", (TOUCH_WIDTH, TOUCH_WIDTH * 9 // 16), background)
    left, upper = NAV_REGION[0] + 208, NAV_REGION[1]
    touch.paste(template, (left, upper))

    # 1080p 画面里同一个元素是 1.5 倍大小，位置也同比放大。
    scale = ADB_1080_WIDTH / TOUCH_WIDTH
    bigger = cv2.resize(np.asarray(template)[:, :, ::-1], None, fx=scale, fy=scale, interpolation=cv2.INTER_AREA)
    adb_1080 = Image.new("RGB", (ADB_1080_WIDTH, ADB_1080_WIDTH * 9 // 16), background)
    adb_1080.paste(Image.fromarray(bigger[:, :, ::-1]), (int(left * scale), int(upper * scale)))
    return template_path, touch, adb_1080


def _screen_for(frame, monkeypatch):
    monkeypatch.setattr(screen_module, "get_ui_profile", lambda config=None: _Profile("pc_1080", frame.size))
    monkeypatch.setattr(screen_module, "get_navigation_profile",
                        lambda config=None: _Profile("touch_720", (TOUCH_WIDTH, TOUCH_WIDTH * 9 // 16)))
    monkeypatch.setattr(screen_module.auto, "screenshot", frame)
    view = object.__new__(screen_module.Screen)
    view.logger = logging.getLogger("test_screen_navigation_scale")
    return view


def _definition(template_path):
    return {"name": "星际和平指南-生存索引", "image_path": str(template_path), "image_crop": NAV_REGION}


def test_nav_region_matches_on_1080p(tmp_path, monkeypatch):
    template_path, _, adb_1080 = _frames(tmp_path)
    view = _screen_for(adb_1080, monkeypatch)
    assert view._find_screen_image(_definition(template_path), "image", 0.88, take_screenshot=False)


def test_nav_region_matches_on_touch_720(tmp_path, monkeypatch):
    template_path, touch, _ = _frames(tmp_path)
    view = _screen_for(touch, monkeypatch)
    assert view._find_screen_image(_definition(template_path), "image", 0.88, take_screenshot=False)


def test_without_scaling_the_1080p_frame_misses(tmp_path, monkeypatch):
    """回归保护：不按比例换算时应当匹配失败，否则这条用例失去意义。"""
    template_path, _, adb_1080 = _frames(tmp_path)
    view = _screen_for(adb_1080, monkeypatch)
    monkeypatch.setattr(screen_module.Screen, "_navigation_scale", staticmethod(lambda frame: 1.0))
    assert not view._find_screen_image(_definition(template_path), "image", 0.88, take_screenshot=False)
