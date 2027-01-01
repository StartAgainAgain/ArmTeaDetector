"""控制 UI、智慧屏大屏与弹窗的统一深空科幻指挥舱样式表及图像转换工具。"""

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


_COMMON_SCROLLBAR = """
QScrollBar:vertical {
    background: #060e1f;
    width: 8px;
    border-radius: 4px;
    margin: 2px;
}
QScrollBar::handle:vertical {
    background: #1e3a5f;
    border-radius: 4px;
    min-height: 24px;
}
QScrollBar::handle:vertical:hover { background: #00e5ff; }
QScrollBar::add-line:vertical, QScrollBar::sub-line:vertical { height: 0px; }
QScrollBar:horizontal {
    background: #060e1f;
    height: 8px;
    border-radius: 4px;
    margin: 2px;
}
QScrollBar::handle:horizontal {
    background: #1e3a5f;
    border-radius: 4px;
    min-width: 24px;
}
QScrollBar::handle:horizontal:hover { background: #00e5ff; }
QScrollBar::add-line:horizontal, QScrollBar::sub-line:horizontal { width: 0px; }
"""


CONTROL_UI_STYLE = """
QWidget {
    font-family: "Microsoft YaHei UI", "Microsoft YaHei", "Noto Sans CJK SC", sans-serif;
    font-size: 13px;
    color: #e2e8f0;
}
QMainWindow {
    background-color: #030711;
    color: #e2e8f0;
}
QLabel {
    color: #cbd5e1;
    background: transparent;
}
QWidget#transparentPane {
    background: transparent;
    border: none;
}
QScrollArea {
    background: transparent;
    border: none;
}
QCheckBox {
    color: #e2e8f0;
    spacing: 7px;
    font-weight: 600;
    background: transparent;
}
QCheckBox::indicator {
    width: 16px;
    height: 16px;
    border-radius: 4px;
    border: 1px solid #00f0ff;
    background: #071326;
}
QCheckBox::indicator:checked {
    background: #00ff9d;
    border: 1px solid #00ff9d;
}

/* 顶部科幻导航指挥栏 */
QFrame#topNavBar {
    background: qlineargradient(x1:0, y1:0, x2:1, y2:0,
        stop:0 #09162d, stop:0.5 #0d1f3c, stop:1 #09162d);
    border: 1px solid #1d3557;
    border-bottom: 2px solid #00e5ff;
    border-radius: 10px;
    padding: 4px 8px;
}
QLabel#navBrand {
    color: #00f5a0;
    font-size: 16px;
    font-weight: 800;
    letter-spacing: 1px;
    padding-right: 8px;
}
QLabel#statusPillOk {
    background-color: rgba(0, 245, 160, 28);
    color: #00f5a0;
    border: 1px solid #00f5a0;
    border-radius: 12px;
    padding: 4px 11px;
    font-size: 12px;
    font-weight: 700;
}
QLabel#statusPillOff {
    background-color: rgba(239, 68, 68, 32);
    color: #fca5a5;
    border: 1px solid #ef4444;
    border-radius: 12px;
    padding: 4px 11px;
    font-size: 12px;
    font-weight: 700;
}
QLabel#statusPillInfo {
    background-color: rgba(0, 229, 255, 22);
    color: #67e8f9;
    border: 1px solid #0284c7;
    border-radius: 12px;
    padding: 4px 11px;
    font-size: 12px;
    font-weight: 700;
}

/* 卡片容器 */
QFrame#panelCard {
    background-color: rgba(10, 20, 38, 232);
    border: 1px solid #1d3557;
    border-radius: 10px;
}
QFrame#heroCard {
    background: qlineargradient(x1:0, y1:0, x2:1, y2:1,
        stop:0 #0b1c36, stop:1 #071326);
    border: 2px solid #00f5a0;
    border-radius: 12px;
}
QFrame#camCard {
    background-color: #081224;
    border: 1px solid #1e3a5f;
    border-radius: 10px;
}
QLabel#camTitle {
    color: #67e8f9;
    font-size: 12px;
    font-weight: 700;
}
QLabel#sectionTitle {
    color: #00e5ff;
    font-size: 14px;
    font-weight: 800;
    letter-spacing: 0.5px;
}
QLabel#heroStageTitle {
    color: #00f5a0;
    font-size: 20px;
    font-weight: 800;
}
QLabel#heroHint {
    color: #cbd5e1;
    font-size: 13px;
}
QLabel#heroCountdown {
    color: #fbbf24;
    background-color: rgba(245, 158, 11, 28);
    border: 1px solid #f59e0b;
    border-radius: 8px;
    padding: 6px 14px;
    font-size: 18px;
    font-weight: 800;
    font-family: "Consolas", monospace;
}

/* GroupBox 科幻面板（按角色色可通过 objectName 定制） */
QGroupBox {
    background-color: rgba(10, 21, 40, 228);
    border: 1px solid #1e3a5f;
    border-radius: 10px;
    margin-top: 13px;
    padding: 12px;
    font-weight: 700;
    color: #7dd3fc;
}
QGroupBox::title {
    subcontrol-origin: margin;
    left: 14px;
    padding: 0 8px;
    color: #00e5ff;
}
QGroupBox#grpRoleA {
    border: 1px solid rgba(245, 158, 11, 120);
}
QGroupBox#grpRoleA::title { color: #fbbf24; }
QGroupBox#grpRoleB {
    border: 1px solid rgba(0, 229, 255, 120);
}
QGroupBox#grpRoleB::title { color: #00e5ff; }
QGroupBox#grpRoleC {
    border: 1px solid rgba(0, 245, 160, 120);
}
QGroupBox#grpRoleC::title { color: #00f5a0; }

/* 按钮体系 — 高对比度霓虹科技按键 */
QPushButton {
    background: qlineargradient(x1:0, y1:0, x2:0, y2:1, stop:0 #0284c7, stop:1 #0369a1);
    color: #f8fafc;
    border: 1px solid #38bdf8;
    border-radius: 7px;
    padding: 7px 14px;
    font-weight: 700;
}
QPushButton:hover {
    background: qlineargradient(x1:0, y1:0, x2:0, y2:1, stop:0 #0ea5e9, stop:1 #0284c7);
    border: 1px solid #7dd3fc;
}
QPushButton:disabled {
    background: #162238;
    color: #475569;
    border: 1px solid #1e293b;
}

QPushButton#btnPrimaryLg {
    background: qlineargradient(x1:0, y1:0, x2:1, y2:0, stop:0 #059669, stop:1 #00c896);
    color: #02120c;
    border: 1px solid #00f5a0;
    font-size: 15px;
    font-weight: 800;
    padding: 11px 24px;
    border-radius: 8px;
}
QPushButton#btnPrimaryLg:hover {
    background: qlineargradient(x1:0, y1:0, x2:1, y2:0, stop:0 #10b981, stop:1 #00f5a0);
}

QPushButton#btnWarningLg {
    background: qlineargradient(x1:0, y1:0, x2:1, y2:0, stop:0 #b45309, stop:1 #f59e0b);
    color: #0f0a02;
    border: 1px solid #fbbf24;
    font-size: 15px;
    font-weight: 800;
    padding: 11px 22px;
    border-radius: 8px;
}
QPushButton#btnWarningLg:hover {
    background: qlineargradient(x1:0, y1:0, x2:1, y2:0, stop:0 #d97706, stop:1 #fbbf24);
}

QPushButton#btnSecondaryLg {
    background: #162540;
    color: #cbd5e1;
    border: 1px solid #334e78;
    font-size: 14px;
    padding: 10px 18px;
    border-radius: 8px;
}
QPushButton#btnSecondaryLg:hover {
    background: #1e3358;
    color: #ffffff;
    border: 1px solid #60a5fa;
}

QPushButton#btnSuccess {
    background: qlineargradient(x1:0, y1:0, x2:0, y2:1, stop:0 #059669, stop:1 #047857);
    color: #ecfdf5;
    border: 1px solid #10b981;
}
QPushButton#btnSuccess:hover {
    background: qlineargradient(x1:0, y1:0, x2:0, y2:1, stop:0 #10b981, stop:1 #059669);
    border: 1px solid #00f5a0;
}

QPushButton#btnWarning {
    background: qlineargradient(x1:0, y1:0, x2:0, y2:1, stop:0 #d97706, stop:1 #b45309);
    color: #fffbeb;
    border: 1px solid #fbbf24;
}
QPushButton#btnWarning:hover {
    background: qlineargradient(x1:0, y1:0, x2:0, y2:1, stop:0 #f59e0b, stop:1 #d97706);
}

QPushButton#btnDanger {
    background: qlineargradient(x1:0, y1:0, x2:0, y2:1, stop:0 #dc2626, stop:1 #991b1b);
    color: #ffffff;
    border: 1px solid #f87171;
    font-size: 13px;
    font-weight: 800;
    padding: 7px 16px;
    border-radius: 7px;
}
QPushButton#btnDanger:hover {
    background: qlineargradient(x1:0, y1:0, x2:0, y2:1, stop:0 #ef4444, stop:1 #dc2626);
    border: 1px solid #fca5a5;
}

QPushButton#btnGhost {
    background-color: #13233e;
    color: #cbd5e1;
    border: 1px solid #2a436e;
    padding: 6px 12px;
}
QPushButton#btnGhost:hover {
    background-color: #1c345a;
    color: #ffffff;
    border: 1px solid #38bdf8;
}

QPushButton#btnSecondary {
    background-color: #162642;
    color: #cbd5e1;
    border: 1px solid #2b446e;
}
QPushButton#btnSecondary:hover {
    background-color: #21385e;
    color: #ffffff;
    border: 1px solid #60a5fa;
}

QPushButton#navStationBtn {
    background: rgba(8, 18, 38, 220);
    color: #94a3b8;
    border: 1px solid #1b3256;
    border-left: 3px solid #26426e;
    border-radius: 6px;
    padding: 10px 10px;
    text-align: left;
    font-size: 12px;
    font-weight: 700;
}
QPushButton#navStationBtn:hover {
    background: rgba(14, 34, 68, 240);
    color: #f8fafc;
    border: 1px solid #00f0ff;
    border-left: 4px solid #00f0ff;
}
QPushButton#navStationBtn[active="true"] {
    background: qlineargradient(x1:0, y1:0, x2:1, y2:0, stop:0 rgba(0, 240, 255, 62), stop:1 rgba(0, 255, 157, 26));
    color: #ffffff;
    border: 1px solid #00f0ff;
    border-left: 4px solid #00ff9d;
}

/* Tab 页签 — 指挥舱切换栏 */
QTabWidget::pane {
    border: none;
    background: transparent;
}
QTabBar::tab {
    background: #0c182e;
    color: #94a3b8;
    border: 1px solid #1e3354;
    padding: 9px 20px;
    border-radius: 8px;
    margin-right: 8px;
    margin-bottom: 6px;
    font-weight: 700;
}
QTabBar::tab:hover {
    color: #e2e8f0;
    border: 1px solid #38bdf8;
}
QTabBar::tab:selected {
    background: qlineargradient(x1:0, y1:0, x2:1, y2:0, stop:0 #0b2a4a, stop:1 #0b3b3c);
    color: #00f5a0;
    border: 1px solid #00e5ff;
}

/* 输入框、列表与表格 */
QLineEdit, QComboBox, QSpinBox, QDoubleSpinBox, QPlainTextEdit, QTextEdit, QListWidget {
    border: 1px solid #233c63;
    border-radius: 6px;
    padding: 5px 8px;
    background-color: #071122;
    color: #f1f5f9;
    selection-background-color: #0284c7;
}
QLineEdit:focus, QComboBox:focus, QSpinBox:focus, QDoubleSpinBox:focus, QTextEdit:focus {
    border: 1px solid #00e5ff;
}
QComboBox QAbstractItemView {
    background-color: #091529;
    color: #f1f5f9;
    border: 1px solid #00e5ff;
    selection-background-color: #0369a1;
}
QListWidget::item {
    padding: 5px 6px;
    border-radius: 4px;
}
QListWidget::item:selected {
    background-color: rgba(0, 229, 255, 48);
    color: #ffffff;
    border: 1px solid #00e5ff;
}
QPlainTextEdit#logBox {
    background-color: #030812;
    color: #7dd3fc;
    border: 1px solid #172b4a;
    border-radius: 8px;
    font-family: "Consolas", "JetBrains Mono", "DejaVu Sans Mono", monospace;
    font-size: 12px;
    padding: 8px;
}
QTableWidget {
    border: 1px solid #1d3557;
    border-radius: 8px;
    gridline-color: #132542;
    background-color: #060f1e;
    alternate-background-color: #0a162b;
    color: #f1f5f9;
    selection-background-color: rgba(0, 229, 255, 45);
}
QHeaderView::section {
    background-color: #0d1d38;
    color: #67e8f9;
    padding: 7px 6px;
    border: none;
    border-bottom: 1px solid #1e3a5f;
    font-weight: 700;
}

/* 灵巧手 6 指科幻滑块 */
QSlider::groove:horizontal {
    height: 6px;
    background: #10203a;
    border: 1px solid #1e3a5f;
    border-radius: 3px;
}
QSlider::sub-page:horizontal {
    background: qlineargradient(x1:0, y1:0, x2:1, y2:0, stop:0 #00f5a0, stop:1 #00e5ff);
    border-radius: 3px;
}
QSlider::handle:horizontal {
    background: #f8fafc;
    border: 2px solid #00e5ff;
    width: 14px;
    margin: -5px 0;
    border-radius: 7px;
}

QScrollArea { background: transparent; border: none; }
QSplitter::handle { background-color: transparent; width: 8px; }
""" + _COMMON_SCROLLBAR


DISPLAY_UI_STYLE = """
QWidget {
    font-family: "Microsoft YaHei UI", "Microsoft YaHei", "Noto Sans CJK SC", sans-serif;
    color: #f8fafc;
}
QMainWindow {
    background-color: #030711;
    color: #f8fafc;
}
QLabel { background: transparent; }
QFrame#headerBar {
    background: qlineargradient(x1:0, y1:0, x2:1, y2:0,
        stop:0 #08152b, stop:0.5 #0d2140, stop:1 #08152b);
    border: 1px solid #1d3557;
    border-bottom: 2px solid #00e5ff;
    border-radius: 12px;
}
QFrame#card {
    background-color: rgba(9, 18, 36, 236);
    border: 1px solid #1d3557;
    border-radius: 12px;
}
QLabel#titleLabel {
    font-size: 24px;
    font-weight: 900;
    color: #00f5a0;
    letter-spacing: 2px;
}
QLabel#subTitleLabel {
    font-size: 12px;
    color: #7dd3fc;
    letter-spacing: 0.5px;
}
QLabel#sampleBadge {
    font-size: 16px;
    font-weight: 800;
    background: qlineargradient(x1:0, y1:0, x2:1, y2:0, stop:0 #064e3b, stop:1 #0c4a6e);
    color: #ecfdf5;
    border: 1px solid #00f5a0;
    border-radius: 10px;
    padding: 7px 16px;
}
QLabel#countdownLabel {
    font-size: 20px;
    font-weight: 800;
    color: #38bdf8;
    background-color: #061021;
    border: 1px solid #0284c7;
    border-radius: 10px;
    padding: 6px 14px;
    font-family: "Consolas", monospace;
}
QLabel#cardTitle {
    font-size: 15px;
    font-weight: 800;
    color: #00e5ff;
    letter-spacing: 0.5px;
}
QLabel#cardTitleAmber {
    font-size: 15px;
    font-weight: 800;
    color: #fbbf24;
    letter-spacing: 0.5px;
}
QLabel#cardTitleEmerald {
    font-size: 15px;
    font-weight: 800;
    color: #00f5a0;
    letter-spacing: 0.5px;
}
QLabel#kpiPill {
    background-color: #060f1e;
    color: #e2e8f0;
    border: 1px solid #1e3354;
    border-radius: 8px;
    padding: 6px 12px;
    font-size: 13px;
    font-weight: 600;
}
QTextEdit#aiReport {
    background-color: #050c19;
    color: #e2e8f0;
    border: 1px solid #1b3154;
    border-radius: 8px;
    font-size: 14px;
    padding: 10px;
}
QTableWidget {
    background-color: #050c19;
    alternate-background-color: #091529;
    color: #f1f5f9;
    gridline-color: #142645;
    border: 1px solid #1c3459;
    border-radius: 8px;
    font-size: 13px;
    selection-background-color: rgba(0, 229, 255, 52);
    selection-color: #ffffff;
}
QHeaderView::section {
    background-color: #0d1f3c;
    color: #67e8f9;
    padding: 8px 6px;
    border: none;
    border-bottom: 1px solid #1f3b66;
    font-weight: 800;
    font-size: 13px;
}
QPushButton#subtleBtn {
    background-color: #12233f;
    color: #bae6fd;
    border: 1px solid #2b4c7e;
    border-radius: 6px;
    padding: 5px 11px;
    font-size: 12px;
    font-weight: 700;
}
QPushButton#subtleBtn:hover {
    background-color: #1d3966;
    color: #ffffff;
    border: 1px solid #00e5ff;
}
""" + _COMMON_SCROLLBAR
