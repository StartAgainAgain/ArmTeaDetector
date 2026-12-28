"""控制 UI 与大屏显示 UI 样式表及图像格式转换工具。"""

from __future__ import annotations

from typing import Optional
import cv2
import numpy as np
from qtpy.QtCore import Qt
from qtpy.QtGui import QImage, QPixmap


def bgr_to_qpixmap(frame_bgr: Optional[np.ndarray], max_w: int = 0, max_h: int = 0) -> QPixmap:
    """将 OpenCV BGR 图像安全转换为 QPixmap，可选按比例缩放。"""
    if frame_bgr is None or frame_bgr.size == 0:
        return QPixmap()
    rgb = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2RGB)
    h, w, ch = rgb.shape
    bytes_per_line = ch * w
    qimg = QImage(rgb.data, w, h, bytes_per_line, QImage.Format_RGB888).copy()
    pix = QPixmap.fromImage(qimg)
    if max_w > 0 and max_h > 0:
        pix = pix.scaled(max_w, max_h, Qt.KeepAspectRatio, Qt.SmoothTransformation)
    return pix


def load_image_to_qpixmap(path: str, max_w: int = 0, max_h: int = 0) -> QPixmap:
    if not path:
        return QPixmap()
    pix = QPixmap(path)
    if pix.isNull():
        return pix
    if max_w > 0 and max_h > 0:
        pix = pix.scaled(max_w, max_h, Qt.KeepAspectRatio, Qt.SmoothTransformation)
    return pix


CONTROL_UI_STYLE = """
QMainWindow {
    background-color: #f4f6f8;
    color: #1f2937;
    font-family: "Noto Sans CJK SC", "Microsoft YaHei", "WenQuanYi Micro Hei", sans-serif;
    font-size: 13px;
}
QGroupBox {
    background-color: #ffffff;
    border: 1px solid #d1d5db;
    border-radius: 6px;
    margin-top: 10px;
    padding: 10px;
    font-weight: bold;
    color: #111827;
}
QGroupBox::title {
    subcontrol-origin: margin;
    left: 10px;
    padding: 0 4px;
}
QPushButton {
    background-color: #2563eb;
    color: #ffffff;
    border: none;
    border-radius: 5px;
    padding: 6px 12px;
    font-weight: 600;
}
QPushButton:hover {
    background-color: #1d4ed8;
}
QPushButton:disabled {
    background-color: #9ca3af;
    color: #e5e7eb;
}
QPushButton#btnSuccess {
    background-color: #059669;
}
QPushButton#btnSuccess:hover {
    background-color: #047857;
}
QPushButton#btnWarning {
    background-color: #d97706;
}
QPushButton#btnWarning:hover {
    background-color: #b45309;
}
QPushButton#btnDanger {
    background-color: #dc2626;
    font-size: 14px;
    padding: 8px 16px;
}
QPushButton#btnDanger:hover {
    background-color: #b91c1c;
}
QPushButton#btnSecondary {
    background-color: #4b5563;
}
QPushButton#btnSecondary:hover {
    background-color: #374151;
}
QTabWidget::pane {
    border: 1px solid #d1d5db;
    border-radius: 6px;
    background: #ffffff;
}
QTabBar::tab {
    background: #e5e7eb;
    color: #374151;
    padding: 8px 16px;
    border-top-left-radius: 5px;
    border-top-right-radius: 5px;
    margin-right: 2px;
    font-weight: 600;
}
QTabBar::tab:selected {
    background: #2563eb;
    color: #ffffff;
}
QLineEdit, QComboBox, QSpinBox, QDoubleSpinBox, QPlainTextEdit, QTextEdit {
    border: 1px solid #cbd5e1;
    border-radius: 4px;
    padding: 4px 6px;
    background: #ffffff;
}
QTableWidget {
    border: 1px solid #d1d5db;
    gridline-color: #e5e7eb;
    background-color: #ffffff;
}
QHeaderView::section {
    background-color: #f1f5f9;
    padding: 5px;
    border: 1px solid #e2e8f0;
    font-weight: bold;
}
"""


DISPLAY_UI_STYLE = """
QMainWindow {
    background-color: #0f172a;
    color: #f8fafc;
    font-family: "Noto Sans CJK SC", "Microsoft YaHei", "WenQuanYi Micro Hei", sans-serif;
}
QFrame#headerBar {
    background-color: #1e293b;
    border-bottom: 2px solid #10b981;
    border-radius: 8px;
}
QFrame#card {
    background-color: #1e293b;
    border: 1px solid #334155;
    border-radius: 10px;
}
QLabel#titleLabel {
    font-size: 24px;
    font-weight: bold;
    color: #34d399;
}
QLabel#sampleBadge {
    font-size: 20px;
    font-weight: bold;
    background-color: #065f46;
    color: #ecfdf5;
    border-radius: 8px;
    padding: 6px 14px;
}
QLabel#stageLabel {
    font-size: 18px;
    font-weight: bold;
    color: #fbbf24;
}
QLabel#countdownLabel {
    font-size: 26px;
    font-weight: bold;
    color: #38bdf8;
    background-color: #0f172a;
    border: 1px solid #38bdf8;
    border-radius: 8px;
    padding: 4px 14px;
}
QLabel#cardTitle {
    font-size: 16px;
    font-weight: bold;
    color: #a7f3d0;
}
QLabel#metricLabel {
    font-size: 14px;
    color: #e2e8f0;
}
QTextEdit#aiReport {
    background-color: #0f172a;
    color: #f1f5f9;
    border: 1px solid #334155;
    border-radius: 6px;
    font-size: 15px;
    padding: 8px;
}
QTableWidget {
    background-color: #0f172a;
    color: #f1f5f9;
    gridline-color: #334155;
    border: 1px solid #334155;
    font-size: 14px;
}
QHeaderView::section {
    background-color: #1e293b;
    color: #a7f3d0;
    padding: 6px;
    border: 1px solid #334155;
    font-weight: bold;
    font-size: 14px;
}
QProgressBar {
    border: 1px solid #334155;
    border-radius: 6px;
    text-align: center;
    background-color: #0f172a;
    color: #f8fafc;
    font-weight: bold;
    height: 22px;
}
QProgressBar::chunk {
    background-color: #10b981;
    border-radius: 5px;
}
QPushButton {
    background-color: #334155;
    color: #f8fafc;
    border: none;
    border-radius: 5px;
    padding: 5px 10px;
}
QPushButton:hover {
    background-color: #475569;
}
"""
