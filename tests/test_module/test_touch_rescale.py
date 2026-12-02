"""ADB 1080p 下触屏素材的预缩放基准。

旧的 `_touch_rescale` 拿「当前截图宽度」当基准。整帧截图时正好是 1920，看起来没问题；
但带 crop 的查找截到的只是画面一部分——指南顶部页签栏只有 1662px 宽，除 1280 得到 1.30，
模板比画面里的图标小一圈，相似度卡在 0.8 上，`enter_guide2.png` 因此点不中，
货币战争入口一直停在被识别成「生存索引」的页面里。
"""

import cv2
import numpy as np
import pytest
from PIL import Image

from module.automation import automation as automation_module
from utils.image_utils import ImageUtils

TOUCH_WIDTH = 1280
ADB_1080_WIDTH = 1920
# assets/touch_720/screens.json 里 guide2..guide6 的裁剪区域，按 720p 素材坐标书写
NAV_REGION = (90, 84, 1198, 144)
TOUCH_ASSET = "./assets/touch_720/images/guide/enter_guide2.png"
PC_ASSET = "./assets/images/screen/main.png"


class _Profile:
    def __init__(self, name):
        self.name = name
        self.resolution = (1920, 1080) if name == "pc_1080" else (1280, 720)

    def resolve_image_path(self, path):
        return path


@pytest.fixture
def auto():
    instance = automation_module.Automation()
    instance.screenshot_scale_factor = 1.0
    return instance


@pytest.fixture
def adb_1080(monkeypatch):
    _use_backend(monkeypatch, "adb", "1080p", (1920, 1080))


@pytest.fixture
def adb_720(monkeypatch):
    _use_backend(monkeypatch, "adb", "720p", (1280, 720))


def _use_backend(monkeypatch, backend, resolution, size):
    monkeypatch.setattr(automation_module, "get_control_backend", lambda config=None: backend)
    monkeypatch.setattr(automation_module, "get_adb_display", lambda config=None: (size, 240))


def _touch_template(tmp_path):
    """造一张 36x41 的触屏素材（与 enter_guide2.png 同尺寸），白底 + 深色圆环 + 角标。"""
    pixels = np.full((41, 36, 3), 246, dtype=np.uint8)
    yy, xx = np.mgrid[:41, :36]
    ring = np.abs(np.hypot(xx - 18, yy - 20) - 12) < 5
    pixels[ring] = (30, 30, 34)
    pixels[:4, :4] = (200, 40, 40)
    pixels[-4:, -4:] = (40, 40, 200)
    path = tmp_path / "touch.png"
    Image.fromarray(pixels).save(path)
    return str(path)


def test_cropped_screenshot_still_uses_full_screen_scale(auto, adb_1080, tmp_path):
    """裁剪后的截图（1662 宽）也必须按整屏 1920 换算成 1.5 倍。"""
    template = ImageUtils.read_image(_touch_template(tmp_path))
    scaled, scale_range = auto._touch_rescale(_Profile("pc_1080"), template, None, TOUCH_ASSET)

    assert scaled.shape[:2] == (round(template.shape[0] * 1.5), round(template.shape[1] * 1.5))
    assert scale_range == pytest.approx((1.425, 1.575))


def test_touch_template_matches_inside_cropped_frame(auto, adb_1080, tmp_path):
    """按导航栏实际裁剪后匹配：1.5 倍模板应当能过 0.88 阈值，1.3 倍不能。"""
    template = ImageUtils.read_image(_touch_template(tmp_path))
    scale = ADB_1080_WIDTH / TOUCH_WIDTH

    # 1080p 画面里的图标是触屏素材的 1.5 倍，位置按比例放大后贴在裁剪区域里。
    bigger = cv2.resize(template, None, fx=scale, fy=scale, interpolation=cv2.INTER_AREA)
    region = [int(round(value * scale)) for value in NAV_REGION]
    frame = np.full((region[1 + 2] - region[1], region[2] - region[0], 3), 20, dtype=np.uint8)
    top, left = 15, 115
    frame[top:top + bigger.shape[0], left:left + bigger.shape[1]] = bigger
    auto.screenshot = Image.fromarray(frame)

    scaled, scale_range = auto._touch_rescale(_Profile("pc_1080"), template, None, TOUCH_ASSET)
    score, _ = ImageUtils.scale_and_match_template(frame, scaled, 0.88, scale_range)
    assert score >= 0.88

    # 旧行为（裁剪宽 1662 / 1280 = 1.30）不该通过，否则这条用例挡不住回归。
    wrong = cv2.resize(template, None, fx=frame.shape[1] / TOUCH_WIDTH, fy=frame.shape[1] / TOUCH_WIDTH,
                       interpolation=cv2.INTER_AREA)
    wrong_score, _ = ImageUtils.scale_and_match_template(frame, wrong, None)
    assert wrong_score < 0.88


def test_pc_asset_is_not_scaled(auto, adb_1080, tmp_path):
    """1080p 下流程代码用的是 PC 素材，和画面同比例，再乘 1.5 反而匹配不上。"""
    template = ImageUtils.read_image(_touch_template(tmp_path))
    scaled, scale_range = auto._touch_rescale(_Profile("pc_1080"), template, None, PC_ASSET)

    assert scaled.shape == template.shape
    assert scale_range is None


def test_touch_asset_not_scaled_on_720p(auto, adb_720, tmp_path):
    """720p 虚拟屏本来就是素材的分辨率，不做任何缩放。"""
    template = ImageUtils.read_image(_touch_template(tmp_path))
    scaled, scale_range = auto._touch_rescale(_Profile("touch_720"), template, None, TOUCH_ASSET)

    assert scaled.shape == template.shape
    assert scale_range is None
