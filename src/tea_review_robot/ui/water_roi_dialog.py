"""交互式出水口检测 ROI 框标定弹窗（鼠标在实时画面上拖框锁定热水器水流区域 · 深空极光青 HUD 风格）。"""

from __future__ import annotations

from typing import List, Optional, Tuple
from qtpy.QtCore import QPoint, QRect, QRectF, Qt, QTimer
from qtpy.QtGui import QColor, QFont, QPainter, QPen
from qtpy.QtWidgets import (
    QDialog,
    QHBoxLayout,
    QLabel,
    QPushButton,
    QVBoxLayout,
)

from tea_review_robot.config.models import CameraRole
from tea_review_robot.ui.styles import bgr_to_qpixmap
from tea_review_robot.vision.camera_manager import CameraManager


class _RoiCanvas(QLabel):
    """支持鼠标拖拽绘制归一化 ROI 框的实时画面画布。"""

    def __init__(self, init_roi: List[float], parent=None):
        super().__init__("等待摄像头画面...", parent)
        self.setFixedSize(640, 480)
        self.setAlignment(Qt.AlignCenter)
        self.setStyleSheet("background:#020612; border:1px solid #00f0ff; border-radius:6px; color:#64748b;")
        self.setCursor(Qt.CrossCursor)
        self._roi = list(init_roi) if (init_roi and len(init_roi) == 4) else [0.28, 0.16, 0.44, 0.66]
        self._dragging = False
        self._p0 = QPoint()
        self._p1 = QPoint()

    @property
    def roi_norm(self) -> List[float]:
        return [round(float(v), 3) for v in self._roi]

    def mousePressEvent(self, event) -> None:
        if event.button() == Qt.LeftButton:
            self._dragging = True
            self._p0 = event.pos()
            self._p1 = event.pos()
            self.update()

    def mouseMoveEvent(self, event) -> None:
        if self._dragging:
            self._p1 = event.pos()
            self._update_roi_from_points()
            self.update()

    def mouseReleaseEvent(self, event) -> None:
        if event.button() == Qt.LeftButton and self._dragging:
            self._dragging = False
            self._p1 = event.pos()
            self._update_roi_from_points()
            self.update()

    def _update_roi_from_points(self) -> None:
        rect = QRect(self._p0, self._p1).normalized()
        w, h = float(self.width()), float(self.height())
        x1 = max(0.0, min(w - 20.0, float(rect.left())))
        y1 = max(0.0, min(h - 20.0, float(rect.top())))
        x2 = max(x1 + 24.0, min(w, float(rect.right())))
        y2 = max(y1 + 24.0, min(h, float(rect.bottom())))
        self._roi = [x1 / w, y1 / h, (x2 - x1) / w, (y2 - y1) / h]

    def paintEvent(self, event) -> None:
        super().paintEvent(event)
        p = QPainter(self)
        p.setRenderHint(QPainter.Antialiasing, True)
        w, h = float(self.width()), float(self.height())
        rx, ry, rw, rh = self._roi
        r = QRectF(rx * w, ry * h, rw * w, rh * h)

        col = QColor("#00F0FF")
        p.fillRect(r, QColor(0, 240, 255, 34))
        p.setPen(QPen(col, 2.0, Qt.DashLine))
        p.drawRect(r)

        cl = 14.0
        p.setPen(QPen(QColor("#00FF9D"), 2.6))
        x1, y1, x2, y2 = r.left(), r.top(), r.right(), r.bottom()
        p.drawLine(int(x1), int(y1 + cl), int(x1), int(y1))
        p.drawLine(int(x1), int(y1), int(x1 + cl), int(y1))
        p.drawLine(int(x2 - cl), int(y1), int(x2), int(y1))
        p.drawLine(int(x2), int(y1), int(x2), int(y1 + cl))
        p.drawLine(int(x1), int(y2 - cl), int(x1), int(y2))
        p.drawLine(int(x1), int(y2), int(x1 + cl), int(y2))
        p.drawLine(int(x2 - cl), int(y2), int(x2), int(y2))
        p.drawLine(int(x2), int(y2), int(x2), int(y2 - cl))

        p.setFont(QFont("Consolas", 9, QFont.Bold))
        p.setPen(QColor("#00FF9D"))
        p.drawText(
            QRectF(x1 + 4, max(4.0, y1 - 20.0), 260, 18),
            Qt.AlignLeft | Qt.AlignVCenter,
            f"WATER ROI [{rx:.2f}, {ry:.2f}, {rw:.2f}, {rh:.2f}]",
        )
        p.end()


class WaterRoiDialog(QDialog):
    """可视化标定热水器出水口水流监测 ROI 区域。"""

    def __init__(
        self,
        cam_mgr: CameraManager,
        role: CameraRole,
        init_roi: List[float],
        parent=None,
    ):
        super().__init__(parent)
        self.cam_mgr = cam_mgr
        self.role = role
        self.setWindowTitle(f"角色 B · 标定取水断流检测区 — {role.display_name}")
        self.setFixedSize(680, 590)
        self.setStyleSheet(
            """
            QDialog {
                background-color: #040b18;
                color: #f1f5f9;
                font-family: "Microsoft YaHei UI", "Microsoft YaHei", sans-serif;
                font-size: 13px;
            }
            QPushButton {
                border-radius: 7px;
                padding: 8px 16px;
                font-weight: 700;
                color: #f8fafc;
                background-color: #13233e;
                border: 1px solid #2b446e;
            }
            QPushButton#btnOk {
                background: qlineargradient(x1:0, y1:0, x2:1, y2:0, stop:0 #059669, stop:1 #00c896);
                color: #03150e;
                border: 1px solid #00ff9d;
                font-weight: 800;
            }
            QPushButton#btnOk:hover { background: #00ff9d; }
            """
        )

        root = QVBoxLayout(self)
        root.setContentsMargins(18, 14, 18, 14)
        root.setSpacing(10)

        tip = QLabel(f"◈ 请按住鼠标左键在「{role.display_name}」实时画面中框选热水器出水口至杯口之间的水柱区域：")
        tip.setStyleSheet("color:#00f0ff; font-weight:700;")
        root.addWidget(tip)

        self.canvas = _RoiCanvas(init_roi)
        root.addWidget(self.canvas, 0, Qt.AlignCenter)

        btn_row = QHBoxLayout()
        btn_reset = QPushButton("重置默认中央框")
        btn_reset.clicked.connect(self._on_reset)
        btn_cancel = QPushButton("取消")
        btn_cancel.clicked.connect(self.reject)
        btn_ok = QPushButton("✓ 确认保存检测框")
        btn_ok.setObjectName("btnOk")
        btn_ok.clicked.connect(self.accept)
        btn_row.addWidget(btn_reset)
        btn_row.addStretch()
        btn_row.addWidget(btn_cancel)
        btn_row.addWidget(btn_ok)
        root.addLayout(btn_row)

        self._timer = QTimer(self)
        self._timer.timeout.connect(self._tick)
        self._timer.start(80)
        self._tick()

    def _on_reset(self) -> None:
        self.canvas._roi = [0.28, 0.16, 0.44, 0.66]
        self.canvas.update()

    def _tick(self) -> None:
        frame = self.cam_mgr.get_frame(self.role)
        if frame is not None:
            pix = bgr_to_qpixmap(frame, self.canvas.width(), self.canvas.height())
            if not pix.isNull():
                self.canvas.setPixmap(pix)

    def get_roi(self) -> List[float]:
        return self.canvas.roi_norm
