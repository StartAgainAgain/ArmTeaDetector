"""取水阶段 AI/AR 水流与断流视觉检测器（默认绑定 RM75 腕部 D405 + 三态防抖状态机 + 科幻 AR 叠加）。"""

from __future__ import annotations

from dataclasses import dataclass
from enum import Enum
from typing import List, Optional, Tuple
import threading
import time
import cv2
import numpy as np

from tea_review_robot.config.settings import VisionAIConfig


class WaterFlowState(str, Enum):
    IDLE = "idle"          # 未处于取水监测阶段
    ARMING = "arming"      # 安全保护期内 / 等待确认稳定出水
    FLOWING = "flowing"    # 已确认持续注水中，实时监控断流
    STOPPED = "stopped"    # 连续无水流达确认时长 → 触发断流信号


@dataclass
class WaterFlowSnapshot:
    state: WaterFlowState = WaterFlowState.IDLE
    flow_score: float = 0.0         # 当前平滑水流强度 (0~100)
    threshold: float = 18.0         # 出水判定阈值
    has_seen_flow: bool = False     # 本次取水是否已确认见过稳定水流
    stop_elapsed_s: float = 0.0     # 当前连续无水流已持续秒数
    stop_target_s: float = 3.0      # 确认断流所需连续无水流秒数
    elapsed_s: float = 0.0          # 本次监测总耗时
    guard_s: float = 4.0            # 最小安全保护秒数
    roi_norm: Tuple[float, float, float, float] = (0.28, 0.16, 0.44, 0.66)
    status_text: str = "取水监测待命"
    triggered: bool = False         # 是否已确认断流并触发移杯


class WaterFlowDetector:
    """基于出水口 ROI 运动能量 + 竖直水柱边缘特征（可选 YOLO 融合）的取水断流检测状态机。"""

    def __init__(self, cfg: Optional[VisionAIConfig] = None):
        self.cfg = cfg or VisionAIConfig()
        self._lock = threading.Lock()
        self._active = False
        self._start_t: float = 0.0
        self._last_t: float = 0.0
        self._prev_roi_gray: Optional[np.ndarray] = None
        self._baseline_edge: Optional[float] = None
        self._ema_score: float = 0.0
        self._flow_seen_acc_s: float = 0.0
        self._stop_acc_s: float = 0.0
        self._snapshot = WaterFlowSnapshot()

    def _get_roi_norm(self) -> Tuple[float, float, float, float]:
        roi = self.cfg.water_roi if (self.cfg.water_roi and len(self.cfg.water_roi) == 4) else [0.28, 0.16, 0.44, 0.66]
        x = max(0.0, min(0.9, float(roi[0])))
        y = max(0.0, min(0.9, float(roi[1])))
        w = max(0.08, min(1.0 - x, float(roi[2])))
        h = max(0.08, min(1.0 - y, float(roi[3])))
        return (x, y, w, h)

    def start_session(self, cfg: Optional[VisionAIConfig] = None, now_t: Optional[float] = None) -> None:
        with self._lock:
            if cfg is not None:
                self.cfg = cfg
            t = time.monotonic() if now_t is None else float(now_t)
            self._active = True
            self._start_t = t
            self._last_t = t
            self._prev_roi_gray = None
            self._baseline_edge = None
            self._ema_score = 0.0
            self._flow_seen_acc_s = 0.0
            self._stop_acc_s = 0.0
            self._snapshot = WaterFlowSnapshot(
                state=WaterFlowState.ARMING,
                threshold=float(self.cfg.water_flow_threshold),
                stop_target_s=float(self.cfg.water_stop_confirm_s),
                guard_s=float(self.cfg.water_min_guard_s),
                roi_norm=self._get_roi_norm(),
                status_text="AR 水流监测启动 · 等待稳定出水",
                triggered=False,
            )

    def stop_session(self) -> None:
        with self._lock:
            self._active = False
            self._prev_roi_gray = None
            self._snapshot = WaterFlowSnapshot(
                state=WaterFlowState.IDLE,
                threshold=float(self.cfg.water_flow_threshold),
                stop_target_s=float(self.cfg.water_stop_confirm_s),
                guard_s=float(self.cfg.water_min_guard_s),
                roi_norm=self._get_roi_norm(),
                status_text="取水监测待命",
                triggered=False,
            )

    def is_active(self) -> bool:
        with self._lock:
            return self._active

    def get_snapshot(self) -> WaterFlowSnapshot:
        with self._lock:
            return WaterFlowSnapshot(**self._snapshot.__dict__)

    def update(
        self,
        frame_bgr: np.ndarray,
        now_t: Optional[float] = None,
        yolo_water_detected: Optional[bool] = None,
    ) -> WaterFlowSnapshot:
        """输入一帧画面更新水流强度与三态防抖状态机；支持显式传入 now_t 便于单元测试。"""
        with self._lock:
            if not self._active or frame_bgr is None or frame_bgr.size == 0:
                return WaterFlowSnapshot(**self._snapshot.__dict__)

            t = time.monotonic() if now_t is None else float(now_t)
            dt = max(0.0, min(1.0, t - self._last_t))
            self._last_t = t
            elapsed = max(0.0, t - self._start_t)

            h, w = frame_bgr.shape[:2]
            rx, ry, rw, rh = self._get_roi_norm()
            x1 = int(rx * w)
            y1 = int(ry * h)
            x2 = max(x1 + 12, int((rx + rw) * w))
            y2 = max(y1 + 12, int((ry + rh) * h))
            roi_bgr = frame_bgr[y1:y2, x1:x2]
            if roi_bgr.size == 0:
                return WaterFlowSnapshot(**self._snapshot.__dict__)

            gray = cv2.cvtColor(roi_bgr, cv2.COLOR_BGR2GRAY)
            gray = cv2.GaussianBlur(gray, (5, 5), 0)

            # 1. 帧间运动能量（流动水柱持续存在高频像素扰动）
            if self._prev_roi_gray is not None and self._prev_roi_gray.shape == gray.shape:
                diff = cv2.absdiff(gray, self._prev_roi_gray)
                # 滤除传感器极低微噪声 (< 8)，突出真实动态变化
                active_diff = np.where(diff > 8, diff, 0)
                motion_energy = float(np.mean(active_diff)) * 4.2
                # 额外关注纵向连续流动占比（水流为竖直条带）
                col_activity = np.mean(active_diff > 10, axis=0)
                stream_peak = float(np.max(col_activity)) * 55.0 if col_activity.size > 0 else 0.0
            else:
                motion_energy = 0.0
                stream_peak = 0.0

            # 2. 竖直水柱边缘能量变化（Sobel-X 突出竖直水柱双边缘）
            sobel_x = cv2.Sobel(gray, cv2.CV_32F, 1, 0, ksize=3)
            edge_energy = float(np.mean(np.abs(sobel_x)))
            if self._baseline_edge is None:
                self._baseline_edge = edge_energy
            edge_delta = max(0.0, edge_energy - self._baseline_edge) * 1.4

            self._prev_roi_gray = gray

            raw_score = min(100.0, motion_energy * 0.55 + stream_peak * 0.35 + edge_delta * 0.15)
            if yolo_water_detected is True:
                raw_score = max(raw_score, float(self.cfg.water_flow_threshold) * 1.65)
            elif yolo_water_detected is False:
                raw_score = min(raw_score, float(self.cfg.water_flow_threshold) * 0.35)

            # EMA 平滑消除单帧抖动
            self._ema_score = raw_score if self._ema_score == 0.0 else (0.38 * raw_score + 0.62 * self._ema_score)
            score = round(self._ema_score, 1)

            th = max(3.0, float(self.cfg.water_flow_threshold))
            guard_s = max(0.0, float(self.cfg.water_min_guard_s))
            stop_target = max(0.5, float(self.cfg.water_stop_confirm_s))

            snap = self._snapshot
            snap.flow_score = score
            snap.threshold = th
            snap.elapsed_s = round(elapsed, 2)
            snap.guard_s = guard_s
            snap.stop_target_s = stop_target
            snap.roi_norm = (rx, ry, rw, rh)

            if snap.state == WaterFlowState.STOPPED:
                return WaterFlowSnapshot(**snap.__dict__)

            # 三态防抖状态机
            if snap.state == WaterFlowState.ARMING:
                if score >= th:
                    self._flow_seen_acc_s += dt
                else:
                    self._flow_seen_acc_s = max(0.0, self._flow_seen_acc_s - dt * 0.5)

                if self._flow_seen_acc_s >= 1.0:
                    snap.has_seen_flow = True

                if snap.has_seen_flow and elapsed >= guard_s:
                    snap.state = WaterFlowState.FLOWING
                    self._stop_acc_s = 0.0
                    snap.status_text = f"AR 水流监测中 · 强度 {score:.0f}%"
                elif elapsed < guard_s:
                    snap.status_text = f"安全保护期 {elapsed:.1f}/{guard_s:.0f}s · 强度 {score:.0f}%"
                else:
                    snap.status_text = f"等待确认出水 · 强度 {score:.0f}%"

            elif snap.state == WaterFlowState.FLOWING:
                # 滞回阈值防临界闪烁：低于 0.65*th 计入断流，高于 0.80*th 清零
                if score < th * 0.65:
                    self._stop_acc_s += dt
                    snap.stop_elapsed_s = round(self._stop_acc_s, 2)
                    if self._stop_acc_s >= stop_target:
                        snap.state = WaterFlowState.STOPPED
                        snap.triggered = True
                        snap.status_text = f"✓ 确认取水断流（{stop_target:.1f}s 无水流）· 自动移杯"
                    else:
                        snap.status_text = f"疑似断流确认中 {self._stop_acc_s:.1f}/{stop_target:.1f}s"
                elif score >= th * 0.80:
                    self._stop_acc_s = 0.0
                    snap.stop_elapsed_s = 0.0
                    snap.status_text = f"AR 水流监测中 · 强度 {score:.0f}%"
                else:
                    snap.stop_elapsed_s = round(self._stop_acc_s, 2)
                    snap.status_text = f"水流减弱监测 · 强度 {score:.0f}%"

            return WaterFlowSnapshot(**snap.__dict__)


def draw_water_ar_on_pixmap(pix, snap: WaterFlowSnapshot, scan_phase: float = 0.0):
    """在 RM75 D405 视频 QPixmap 上叠加科幻 AR 出水口 ROI 瞄准框、水流强度条与断流确认进度。"""
    from qtpy.QtCore import QPointF, QRectF, Qt
    from qtpy.QtGui import QColor, QFont, QLinearGradient, QPainter, QPen

    if pix is None or pix.isNull():
        return pix
    pw, ph = pix.width(), pix.height()
    rx, ry, rw, rh = snap.roi_norm
    x1, y1 = rx * pw, ry * ph
    bw, bh = rw * pw, rh * ph
    x2, y2 = x1 + bw, y1 + bh

    out = pix.copy()
    p = QPainter(out)
    p.setRenderHint(QPainter.Antialiasing, True)

    if snap.state == WaterFlowState.STOPPED:
        col = QColor("#00FF9D")
    elif snap.state == WaterFlowState.FLOWING and snap.stop_elapsed_s > 0.0:
        col = QColor("#FFAE00")
    elif snap.state == WaterFlowState.FLOWING:
        col = QColor("#00F0FF")
    else:
        col = QColor("#38BDF8")

    # ROI 半透明高亮与扫描激光线
    p.fillRect(QRectF(x1, y1, bw, bh), QColor(col.red(), col.green(), col.blue(), 22))
    p.setPen(QPen(QColor(col.red(), col.green(), col.blue(), 130), 1.2, Qt.DashLine))
    p.drawRect(QRectF(x1, y1, bw, bh))

    # 扫描光带
    if snap.state != WaterFlowState.STOPPED:
        sy = y1 + (scan_phase % 1.0) * bh
        p.setPen(QPen(col, 1.5))
        p.drawLine(QPointF(x1 + 2, sy), QPointF(x2 - 2, sy))

    # 四角 AR 加强准星
    cl = min(14.0, bw * 0.25, bh * 0.25)
    p.setPen(QPen(col, 2.2))
    p.drawLine(QPointF(x1, y1 + cl), QPointF(x1, y1))
    p.drawLine(QPointF(x1, y1), QPointF(x1 + cl, y1))
    p.drawLine(QPointF(x2 - cl, y1), QPointF(x2, y1))
    p.drawLine(QPointF(x2, y1), QPointF(x2, y1 + cl))
    p.drawLine(QPointF(x1, y2 - cl), QPointF(x1, y2))
    p.drawLine(QPointF(x1, y2), QPointF(x1 + cl, y2))
    p.drawLine(QPointF(x2 - cl, y2), QPointF(x2, y2))
    p.drawLine(QPointF(x2, y2), QPointF(x2, y2 - cl))

    # 底部紧凑水流强度能量条 + 阈值刻度（文字状态由外部监控标题徽章清晰显示）
    bar_bg = QRectF(4.0, ph - 11.0, pw - 8.0, 7.0)
    p.fillRect(bar_bg, QColor(4, 12, 26, 220))
    fill_w = max(3.0, bar_bg.width() * min(1.0, snap.flow_score / 100.0))
    grad = QLinearGradient(bar_bg.left(), 0, bar_bg.right(), 0)
    grad.setColorAt(0.0, QColor("#00FF9D"))
    grad.setColorAt(0.5, QColor("#00F0FF"))
    grad.setColorAt(1.0, QColor("#FFAE00"))
    p.fillRect(QRectF(bar_bg.left(), bar_bg.top(), fill_w, bar_bg.height()), grad)
    th_x = bar_bg.left() + bar_bg.width() * min(0.95, snap.threshold / 100.0)
    p.setPen(QPen(QColor("#ffffff"), 1.5))
    p.drawLine(QPointF(th_x, bar_bg.top() - 2), QPointF(th_x, bar_bg.bottom() + 2))
    p.end()
    return out
