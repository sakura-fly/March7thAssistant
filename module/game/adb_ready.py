"""共用的 Android 冷启动检查。素材与区域跟随当前形态：720p 用触屏素材，1080p 用 PC 素材。"""
from pathlib import Path
import time

import cv2
import numpy as np

from module.automation.input_base import limit_input_deadline, observe_input_dispatch
from module.config import cfg
from module.config.platform import get_ui_profile
from module.game.adb_transport import AdbError
from module.localization import tr
from module.logger import log
from utils.image_utils import ImageUtils
from utils.pause import pause_ctl


_TEMPLATES = {
    "main": (10, 40, 65, 95),
    "menu": (1040, 45, 1220, 125),
    "click_enter": (540, 620, 740, 705),
    "monthly_card": (556, 38, 725, 91),
    "monthly_card_claim": (671, 307, 794, 508),
    "monthly_card_reward": (587, 298, 693, 417),
    "monthly_card_prompt": (548, 663, 733, 710),
}
_MONTHLY_CARD_RETRY_DELAY = 4.0
_MONTHLY_CARD_MAX_TAPS = 2
# 手机版的「点击进入」是一条宽按钮，PC 素材对不上（实测只有 0.77），用文字兜底更可靠。
_CLICK_ENTER_TEXTS = ("点击进入", "点击屏幕", "开始游戏")
# 游戏热更下载可能因网络抖动或上次退出留下的缓存残片而失败，弹窗点「确认」即可重试。
_DOWNLOAD_ERROR_TEXTS = ("资源下载失败", "网络连接失败")


def _load_template(name):
    # 启动图标是手机版 UI 的样式，PC 素材对不上（实测 0.3 以下）；
    # 1080p 画面里元素比这些素材大约 1.5 倍，由 _match 的多尺度覆盖。
    path = Path("assets/touch_720/images/screen") / f"{name}.png"
    template = ImageUtils.read_image(path)
    if template is None:
        raise AdbError("template_missing", tr("无法读取 ADB 启动所需的界面素材：{path}").format(path=path))
    return template


def _ocr_lines(image):
    """取一次文字识别结果，并统一成可安全遍历的 (文字, 置信度, 中心点) 行。

    识别器在缺模型、画面未稳定时会返回空值，测试里也可能被替换成不返回具体内容的替身。
    这里只接受能完整拆解的行，其余一律丢弃：启动检查是兜底逻辑，宁可少认一行，
    也不能因为识别结果形状不对就让整次冷启动抛异常。
    """
    from module.ocr import ocr

    try:
        results = ocr.recognize_multi_lines(image)
    except Exception as error:
        log.debug(f"ADB 启动文字识别暂不可用：{error}")
        return []
    if not results or isinstance(results, (str, bytes)):
        return []

    lines = []
    try:
        iterator = iter(results)
    except TypeError:
        return []
    for item in iterator:
        try:
            box, (value, confidence) = item
            center = _center(box)
        except (TypeError, ValueError):
            continue
        if center is None:
            continue
        try:
            score = float(confidence)
        except (TypeError, ValueError):
            continue
        lines.append((str(value), score, center))
    return lines


def _center(box):
    """文本框的中心点；坐标不是可解析的数值序列时返回 None。"""
    try:
        points = [(float(x), float(y)) for x, y in box]
    except (TypeError, ValueError):
        return None
    if not points:
        return None
    return (round(sum(x for x, _ in points) / len(points)),
            round(sum(y for _, y in points) / len(points)))


def _text_point(image, keywords):
    """在整帧里按文字找可点位置，供模板匹配不上的按钮兜底。"""
    for value, confidence, center in _ocr_lines(image):
        if confidence >= 0.6 and any(keyword in value for keyword in keywords):
            return center
    return None


def _download_error_point(image):
    """「资源下载失败」弹窗：识别到错误提示时返回「确认」按钮的位置。"""
    rows = [(value, center) for value, confidence, center in _ocr_lines(image) if confidence >= 0.6]
    if not any(keyword in value for value, _ in rows for keyword in _DOWNLOAD_ERROR_TEXTS):
        return None
    for value, center in rows:
        if "确认" in value:
            return center
    return None


def _template_bounds(name, image):
    """启动模板的区域按实际画面尺寸等比换算，720p 基准 → 1080p 时整体 ×1.5。

    用帧尺寸而不是配置里的形态：画面多大就按多大取区域，两者不一致时不会错位。
    """
    width, height = image.size
    left, top, right, bottom = _TEMPLATES[name]
    return (round(left * width / 1280), round(top * height / 720),
            round(right * width / 1280), round(bottom * height / 720))


def _match(image, name, template):
    bounds = _template_bounds(name, image)
    x, y, right, bottom = bounds
    crop = cv2.cvtColor(np.asarray(image.crop((x, y, right, bottom))), cv2.COLOR_RGB2BGR)
    # 1080p 画面里的元素比 720p 素材大 1.5 倍，需要多尺度才对得上。
    scale_range = None
    if image.width > 1280:
        crop_h, crop_w = crop.shape[:2]
        template_h, template_w = template.shape[:2]
        # 放大后的模板不能超过裁剪区域，否则 matchTemplate 会直接报错。
        limit = min(crop_h / template_h, crop_w / template_w)
        if limit >= 0.8:
            scale_range = (0.8, min(1.8, limit))
    score, (left, top) = ImageUtils.scale_and_match_template(
        crop, template, threshold=0.90 if scale_range else None, scale_range=scale_range)
    log.debug(f"ADB 启动模板 {name} 区域={bounds} 相似度={score:.3f} 阈值=0.90")
    if score < 0.90:
        return None
    height, width = template.shape[:2]
    return x + left + width // 2, y + top + height // 2


class _MonthlyCard:
    def __init__(self):
        self.seen = False
        self.stage = "monthly_card_claim"
        self.taps = 0
        self.retry_at = 0.0

    def _input_sent(self, sent_at):
        self.taps += 1
        self.retry_at = sent_at + _MONTHLY_CARD_RETRY_DELAY

    def handle(self, image, templates, controller, inputs, deadline):
        if not _match(image, "monthly_card", templates["monthly_card"]):
            return False
        self.seen = True

        # 领奖动画和结果页共用底部提示，看到星琼卡片后才关闭。
        if self.stage == "monthly_card_claim" and _match(image, "monthly_card_reward", templates["monthly_card_reward"]):
            self.stage = "monthly_card_reward"
            self.taps = 0
            self.retry_at = 0.0
        elif not _match(image, self.stage, templates[self.stage]):
            return True

        if self.taps < _MONTHLY_CARD_MAX_TAPS and time.monotonic() >= self.retry_at:
            point = _match(image, "monthly_card_prompt", templates["monthly_card_prompt"])
            pause_ctl.check_stop()
            if point and time.monotonic() < deadline:
                with observe_input_dispatch(self._input_sent, deadline=deadline):
                    if inputs.mouse_click(*point):
                        action = "领取" if self.stage == "monthly_card_claim" else "关闭"
                        controller.log_info(f"ADB 已点按{action}列车补给")
        return True


def wait_for_game(controller, timeout, *, recover=None, recover_without_frame=None):
    """点按标题进入，处理列车补给弹窗，等待游戏可操作。"""
    deadline = time.monotonic() + timeout
    cloud = None
    if getattr(getattr(controller, "game_client", None), "cloud", False) is True:
        from module.game.adb_cloud import CloudAppStartup
        cloud = CloudAppStartup(controller.cfg, timeout, deadline)
    templates = {name: _load_template(name) for name in _TEMPLATES}
    inputs = controller.get_input_handler()
    monthly_card = _MonthlyCard()
    next_enter = 0.0
    next_recovery = 0.0
    while time.monotonic() < (cloud.deadline if cloud else deadline):
        if cloud:
            deadline = cloud.deadline
        pause_ctl.checkpoint()
        try:
            frame = controller.capture_frame(fresh=monthly_card.seen, health_deadline=deadline)
        except AdbError as error:
            if not cloud or not error.frame_only:
                raise
            log.debug(f"ADB 云 App 取帧暂时不可用，等待新画面：{error}")
            frame = False
        pause_ctl.check_stop()
        if cloud:
            cloud.check_queue_exit(controller)
            deadline = cloud.deadline
        if time.monotonic() >= deadline:
            break
        if frame:
            image = frame[0]
            if monthly_card.handle(image, templates, controller, inputs, deadline):
                time.sleep(0.35)
                continue
            if (point := _download_error_point(image)) is not None and time.monotonic() >= next_enter:
                with limit_input_deadline(deadline):
                    if time.monotonic() < deadline and inputs.mouse_click(*point):
                        controller.log_info("ADB 已确认重试游戏资源下载")
                        next_enter = time.monotonic() + 6
                time.sleep(0.35)
                continue
            for name in ("main", "menu"):
                if point := _match(image, name, templates[name]):
                    return name, point
            if time.monotonic() >= next_enter and (
                    (point := _match(image, "click_enter", templates["click_enter"]))
                    # 文字兜底只针对原生 App：云客户端用的是固定界面，模板能直接对上，
                    # 多跑一次 OCR 只会和云端的画面确认流程抢节奏。
                    or (cloud is None and (point := _text_point(image, _CLICK_ENTER_TEXTS)))):
                if cloud:
                    cloud.game_frame_seen()
                    deadline = cloud.deadline
                with limit_input_deadline(deadline):
                    if time.monotonic() < deadline and inputs.mouse_click(*point):
                        controller.log_info("ADB 已点按标题进入")
                        next_enter = time.monotonic() + 4
            elif cloud and cloud.handle(image, inputs):
                time.sleep(0.35)
                continue
            elif recover is not None and max(next_enter, next_recovery) <= time.monotonic() < deadline:
                with limit_input_deadline(deadline):
                    recover()
                next_recovery = time.monotonic() + 4
        elif recover_without_frame is not None:
            recover_without_frame(deadline)
        time.sleep(0.35)
    if monthly_card.seen:
        raise AdbError("game_start_timeout", tr("等待列车补给弹窗关闭并返回主界面超时，请在游戏中检查领取状态"))
    if cloud:
        raise cloud.timeout_error()
    raise AdbError("game_start_timeout", tr("ADB 启动超时，请在安卓设备上检查是否需要登录或更新游戏"))
