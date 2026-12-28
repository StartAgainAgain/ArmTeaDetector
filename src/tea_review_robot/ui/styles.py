"""控制 UI 与大屏显示 UI 现代化样式表及图像格式转换工具。"""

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
    background-color: #f1f5f9;
    color: #0f172a;
    font-family: "Noto Sans CJK SC", "Microsoft YaHei", "WenQuanYi Micro Hei", sans-serif;
    font-size: 13px;
}

/* 顶部深色导航状态栏 */
QFrame#topNavBar {
    background-color: #0f172a;
    border-radius: 10px;
    padding: 4px 8px;
}
QLabel#navBrand {
    color: #f8fafc;
    font-size: 15px;
    font-weight: 700;
    padding-right: 8px;
}
QLabel#statusPillOk {
    background-color: #064e3b;
    color: #6ee7b7;
    border: 1px solid #059669;
    border-radius: 12px;
    padding: 4px 10px;
    font-size: 12px;
    font-weight: 600;
}
QLabel#statusPillOff {
    background-color: #450a0a;
    color: #fca5a5;
    border: 1px solid #dc2626;
    border-radius: 12px;
    padding: 4px 10px;
    font-size: 12px;
    font-weight: 600;
}
QLabel#statusPillInfo {
    background-color: #1e293b;
    color: #93c5fd;
    border: 1px solid #334155;
    border-radius: 12px;
    padding: 4px 10px;
    font-size: 12px;
    font-weight: 600;
}

/* 卡片容器 */
QFrame#panelCard {
    background-color: #ffffff;
    border: 1px solid #e2e8f0;
    border-radius: 10px;
}
QFrame#heroCard {
    background-color: #ffffff;
    border: 2px solid #10b981;
    border-radius: 12px;
}
QFrame#camCard {
    background-color: #0f172a;
    border: 1px solid #334155;
    border-radius: 10px;
}
QLabel#camTitle {
    color: #cbd5e1;
    font-size: 12px;
    font-weight: 700;
}
QLabel#sectionTitle {
    color: #0f172a;
    font-size: 14px;
    font-weight: 700;
}
QLabel#heroStageTitle {
    color: #065f46;
    font-size: 20px;
    font-weight: 700;
}
QLabel#heroHint {
    color: #475569;
    font-size: 13px;
}
QLabel#heroCountdown {
    color: #b45309;
    background-color: #fef3c7;
    border: 1px solid #f59e0b;
    border-radius: 8px;
    padding: 6px 14px;
    font-size: 20px;
    font-weight: 700;
}

/* GroupBox 更轻盈 */
QGroupBox {
    background-color: #ffffff;
    border: 1px solid #e2e8f0;
    border-radius: 10px;
    margin-top: 12px;
    padding: 12px;
    font-weight: 700;
    color: #1e293b;
}
QGroupBox::title {
    subcontrol-origin: margin;
    left: 12px;
    padding: 0 6px;
}

/* 按钮体系 */
QPushButton {
    background-color: #2563eb;
    color: #ffffff;
    border: none;
    border-radius: 6px;
    padding: 7px 14px;
    font-weight: 600;
}
QPushButton:hover { background-color: #1d4ed8; }
QPushButton:disabled { background-color: #cbd5e1; color: #64748b; }

QPushButton#btnPrimaryLg {
    background-color: #059669;
    font-size: 15px;
    padding: 11px 24px;
    border-radius: 8px;
}
QPushButton#btnPrimaryLg:hover { background-color: #047857; }

QPushButton#btnWarningLg {
    background-color: #d97706;
    font-size: 15px;
    padding: 11px 22px;
    border-radius: 8px;
}
QPushButton#btnWarningLg:hover { background-color: #b45309; }

QPushButton#btnSecondaryLg {
    background-color: #64748b;
    font-size: 14px;
    padding: 10px 18px;
    border-radius: 8px;
}
QPushButton#btnSecondaryLg:hover { background-color: #475569; }

QPushButton#btnSuccess { background-color: #059669; }
QPushButton#btnSuccess:hover { background-color: #047857; }

QPushButton#btnWarning { background-color: #d97706; }
QPushButton#btnWarning:hover { background-color: #b45309; }

QPushButton#btnDanger {
    background-color: #dc2626;
    font-size: 13px;
    font-weight: 700;
    padding: 7px 16px;
    border-radius: 6px;
}
QPushButton#btnDanger:hover { background-color: #b91c1c; }

QPushButton#btnGhost {
    background-color: #334155;
    color: #f8fafc;
    padding: 6px 12px;
}
QPushButton#btnGhost:hover { background-color: #475569; }

QPushButton#btnSecondary { background-color: #64748b; }
QPushButton#btnSecondary:hover { background-color: #475569; }

/* Tab 页签 */
QTabWidget::pane {
    border: none;
    background: transparent;
}
QTabBar::tab {
    background: #e2e8f0;
    color: #475569;
    padding: 9px 20px;
    border-radius: 8px;
    margin-right: 6px;
    margin-bottom: 6px;
    font-weight: 700;
}
QTabBar::tab:selected {
    background: #0f172a;
    color: #ffffff;
}

/* 输入框与表格 */
QLineEdit, QComboBox, QSpinBox, QDoubleSpinBox, QPlainTextEdit, QTextEdit {
    border: 1px solid #cbd5e1;
    border-radius: 6px;
    padding: 5px 8px;
    background: #ffffff;
    color: #0f172a;
}
QLineEdit:focus, QComboBox:focus, QSpinBox:focus, QDoubleSpinBox:focus {
    border: 1px solid #2563eb;
}
QPlainTextEdit#logBox {
    background-color: #0f172a;
    color: #cbd5e1;
    border: none;
    border-radius: 8px;
    font-family: "JetBrains Mono", "DejaVu Sans Mono", monospace;
    font-size: 12px;
    padding: 8px;
}
QTableWidget {
    border: 1px solid #e2e8f0;
    border-radius: 8px;
    gridline-color: #f1f5f9;
    background-color: #ffffff;
    alternate-background-color: #f8fafc;
}
QHeaderView::section {
    background-color: #f8fafc;
    color: #334155;
    padding: 7px 6px;
    border: none;
    border-bottom: 1px solid #e2e8f0;
    font-weight: 700;
}
QSplitter::handle {
    background-color: transparent;
    width: 8px;
}
"""


DISPLAY_UI_STYLE = """
QMainWindow {
    background-color: #09111f;
    color: #f8fafc;
    font-family: "Noto Sans CJK SC", "Microsoft YaHei", "WenQuanYi Micro Hei", sans-serif;
}
QFrame#headerBar {
    background-color: #111c32;
    border: 1px solid #1e293b;
    border-bottom: 2px solid #10b981;
    border-radius: 12px;
}
QFrame#card {
    background-color: #111c32;
    border: 1px solid #1e293b;
    border-radius: 12px;
}
QLabel#titleLabel {
    font-size: 24px;
    font-weight: 800;
    color: #34d399;
    letter-spacing: 1px;
}
QLabel#subTitleLabel {
    font-size: 13px;
    color: #94a3b8;
}
QLabel#sampleBadge {
    font-size: 18px;
    font-weight: 700;
    background-color: #064e3b;
    color: #ecfdf5;
    border: 1px solid #10b981;
    border-radius: 10px;
    padding: 6px 16px;
}
QLabel#countdownLabel {
    font-size: 24px;
    font-weight: 800;
    color: #38bdf8;
    background-color: #09111f;
    border: 1px solid #0284c7;
    border-radius: 10px;
    padding: 6px 16px;
}
QLabel#cardTitle {
    font-size: 15px;
    font-weight: 700;
    color: #a7f3d0;
}
QLabel#kpiPill {
    background-color: #09111f;
    color: #e2e8f0;
    border: 1px solid #1e293b;
    border-radius: 8px;
    padding: 6px 12px;
    font-size: 14px;
    font-weight: 600;
}
QLabel#stepDone {
    background-color: #064e3b;
    color: #6ee7b7;
    border-radius: 14px;
    padding: 5px 14px;
    font-size: 13px;
    font-weight: 700;
}
QLabel#stepActive {
    background-color: #059669;
    color: #ffffff;
    border: 1px solid #34d399;
    border-radius: 14px;
    padding: 5px 14px;
    font-size: 13px;
    font-weight: 800;
}
QLabel#stepPending {
    background-color: #1e293b;
    color: #64748b;
    border-radius: 14px;
    padding: 5px 14px;
    font-size: 13px;
    font-weight: 600;
}
QTextEdit#aiReport {
    background-color: #09111f;
    color: #f1f5f9;
    border: 1px solid #1e293b;
    border-radius: 8px;
    font-size: 15px;
    padding: 10px;
}
QTableWidget {
    background-color: #09111f;
    alternate-background-color: #0f172a;
    color: #f1f5f9;
    gridline-color: #1e293b;
    border: 1px solid #1e293b;
    border-radius: 8px;
    font-size: 14px;
}
QHeaderView::section {
    background-color: #16233b;
    color: #a7f3d0;
    padding: 8px 6px;
    border: none;
    border-bottom: 1px solid #1e293b;
    font-weight: 700;
    font-size: 14px;
}
QPushButton#subtleBtn {
    background-color: #1e293b;
    color: #cbd5e1;
    border: 1px solid #334155;
    border-radius: 6px;
    padding: 5px 10px;
    font-size: 12px;
}
QPushButton#subtleBtn:hover {
    background-color: #334155;
    color: #ffffff;
}
"""
