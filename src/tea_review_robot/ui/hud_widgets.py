"""旗舰级赛博具身指挥舱 Qt 原生自绘控件引擎（3D双臂数字孪生 / 仿生灵巧手全息骨架 / 八维审评雷达 / JARVIS三环反应堆 / 斜切追光装甲面板）。"""

from __future__ import annotations

import math
import time
from typing import Dict, List, Optional, Tuple

from qtpy.QtCore import QPointF, QRectF, Qt, QTimer
from qtpy.QtGui import (
    QBrush,
    QColor,
    QConicalGradient,
    QFont,
    QLinearGradient,
    QPainter,
    QPainterPath,
    QPen,
    QPolygonF,
    QRadialGradient,
)
from qtpy.QtWidgets import (
    QFrame,
    QHBoxLayout,
    QLabel,
    QVBoxLayout,
    QWidget,
)

from tea_review_robot.workflow.controller import WorkflowStage

def make_hud_header(role_tag: str, title: str, accent: str) -> QWidget:
    """生成带角色霓虹标签 + 激光分隔线的科幻面板标题栏（彻底替代老式 QGroupBox 标题）。"""
    box = QWidget()
    box.setStyleSheet("background: transparent;")
    vl = QVBoxLayout(box)
    vl.setContentsMargins(0, 0, 0, 4)
    vl.setSpacing(5)

    row = QHBoxLayout()
    row.setContentsMargins(0, 0, 0, 0)
    row.setSpacing(8)
    c = QColor(accent)
    tag = QLabel(role_tag)
    tag.setStyleSheet(
        f"background:rgba({c.red()},{c.green()},{c.blue()},42); color:{accent}; "
        f"border:1px solid {accent}; border-radius:4px; padding:1px 7px; "
        "font-family:'Consolas', 'Microsoft YaHei UI'; font-size:10px; font-weight:800;"
    )
    lbl = QLabel(title)
    lbl.setStyleSheet(f"color:#f1f5f9; font-size:13px; font-weight:800; letter-spacing:0.4px;")
    row.addWidget(tag)
    row.addWidget(lbl)
    row.addStretch()
    vl.addLayout(row)

    line = QFrame()
    line.setFixedHeight(1)
    line.setStyleSheet(
        f"background: qlineargradient(x1:0, y1:0, x2:1, y2:0, stop:0 {accent}, stop:0.65 rgba({c.red()},{c.green()},{c.blue()},45), stop:1 transparent); border:none;"
    )
    vl.addWidget(line)
    return box
ROLE_A_HEX = "#FFAE00"  # 角色 A：评茶规范与感官复核（炽茶琥珀金）
ROLE_B_HEX = "#00F0FF"  # 角色 B：视觉检测与 AI 审评（高能极光青）
ROLE_C_HEX = "#00FF9D"  # 角色 C：双臂控制与人机交互（具身赛博翠）
ACCENT_PURPLE = "#A855F7"
ACCENT_DANGER = "#FF2E5B"


def _chamfer_path(rect: QRectF, cut: float = 14.0) -> QPainterPath:
    """生成 45° 斜切科幻机甲多边形路径（替代平庸圆角矩形）。"""
    x1, y1, x2, y2 = rect.left(), rect.top(), rect.right(), rect.bottom()
    c = min(cut, rect.width() * 0.25, rect.height() * 0.25)
    p = QPainterPath()
    p.moveTo(x1 + c, y1)
    p.lineTo(x2 - c, y1)
    p.lineTo(x2, y1 + c)
    p.lineTo(x2, y2 - c)
    p.lineTo(x2 - c, y2)
    p.lineTo(x1 + c, y2)
    p.lineTo(x1, y2 - c)
    p.lineTo(x1, y1 + c)
    p.closeSubpath()
    return p


def cie_lab_to_qcolor(l_val: float, a_val: float, b_val: float) -> QColor:
    """将标准 CIE L*a*b* (D65) 精确转换为 sRGB QColor。"""
    fy = (l_val + 16.0) / 116.0
    fx = fy + (a_val / 500.0)
    fz = fy - (b_val / 200.0)

    def _inv_f(t: float) -> float:
        return t ** 3 if t > 0.20689655 else (t - 16.0 / 116.0) / 7.787

    x = 0.95047 * _inv_f(fx)
    y = 1.00000 * _inv_f(fy)
    z = 1.08883 * _inv_f(fz)

    r_lin = 3.2406 * x - 1.5372 * y - 0.4986 * z
    g_lin = -0.9689 * x + 1.8758 * y + 0.0415 * z
    b_lin = 0.0557 * x - 0.2040 * y + 1.0570 * z

    def _gamma(c: float) -> int:
        c = max(0.0, min(1.0, c))
        v = 12.92 * c if c <= 0.0031308 else 1.055 * (c ** (1.0 / 2.4)) - 0.055
        return int(round(max(0.0, min(1.0, v)) * 255.0))

    return QColor(_gamma(r_lin), _gamma(g_lin), _gamma(b_lin))


class HudGridBackdrop(QWidget):
    """旗舰指挥舱动态深空星尘与透视网格背景（含漂浮发光粒子、极光星云、顶部激光能束）。"""

    def __init__(self, parent: Optional[QWidget] = None):
        super().__init__(parent)
        self.setAttribute(Qt.WA_StyledBackground, False)
        self._phase = 0.0
        # 26 个确定性星尘粒子 (x_norm, y_norm, speed, size, hue_idx)
        self._particles = [
            (((i * 73 + 19) % 100) / 100.0, ((i * 41 + 7) % 100) / 100.0, 0.0004 + (i % 5) * 0.00018, 1.5 + (i % 3) * 0.9, i % 3)
            for i in range(26)
        ]
        self._timer = QTimer(self)
        self._timer.timeout.connect(self._tick)
        self._timer.start(55)

    def _tick(self) -> None:
        if not self.isVisible():
            return
        self._phase = (self._phase + 0.045) % (2.0 * math.pi)
        self.update()

    def paintEvent(self, event) -> None:
        p = QPainter(self)
        p.setRenderHint(QPainter.Antialiasing, True)
        w, h = float(self.width()), float(self.height())

        # 1. 深空星舰基底
        bg = QLinearGradient(0, 0, w * 0.3, h)
        bg.setColorAt(0.0, QColor("#040B1A"))
        bg.setColorAt(0.5, QColor("#020713"))
        bg.setColorAt(1.0, QColor("#01040B"))
        p.fillRect(0, 0, int(w), int(h), bg)

        # 2. 三角星云氛围晕染（左翡翠、中极光青、右琥珀金）
        g1 = QRadialGradient(w * 0.16, h * 0.25, w * 0.42)
        g1.setColorAt(0.0, QColor(0, 255, 157, 26))
        g1.setColorAt(1.0, QColor(0, 0, 0, 0))
        p.fillRect(0, 0, int(w), int(h), g1)

        g2 = QRadialGradient(w * 0.52, h * 0.08, w * 0.45)
        g2.setColorAt(0.0, QColor(0, 240, 255, 32))
        g2.setColorAt(1.0, QColor(0, 0, 0, 0))
        p.fillRect(0, 0, int(w), int(h), g2)

        g3 = QRadialGradient(w * 0.86, h * 0.78, w * 0.40)
        g3.setColorAt(0.0, QColor(255, 174, 0, 22))
        g3.setColorAt(1.0, QColor(0, 0, 0, 0))
        p.fillRect(0, 0, int(w), int(h), g3)

        # 3. 精密蓝图网格
        p.setRenderHint(QPainter.Antialiasing, False)
        step = 42
        p.setPen(QPen(QColor(0, 240, 255, 11), 1))
        for x in range(0, int(w), step):
            p.drawLine(x, 0, x, int(h))
        for y in range(0, int(h), step):
            p.drawLine(0, y, int(w), y)

        # 底部透视地平线放射网
        hor_y = h * 0.82
        p.setPen(QPen(QColor(0, 240, 255, 18), 1))
        for i in range(-8, 9):
            p.drawLine(int(w * 0.5 + i * 70), int(hor_y), int(w * 0.5 + i * 210), int(h))
        for j in range(1, 5):
            yy = hor_y + (h - hor_y) * ((j / 4.0) ** 1.5)
            p.drawLine(0, int(yy), int(w), int(yy))

        # 4. 动态漂浮发光星尘粒子 + 微弱连线
        p.setRenderHint(QPainter.Antialiasing, True)
        cols = [QColor(ROLE_C_HEX), QColor(ROLE_B_HEX), QColor(ROLE_A_HEX)]
        pts: List[Tuple[float, float, QColor]] = []
        for idx, (xn, yn, spd, sz, ci) in enumerate(self._particles):
            px = ((xn + self._phase * spd * 18.0) % 1.0) * w
            py = ((yn - self._phase * spd * 9.0) % 1.0) * h
            alpha = int(75 + 95 * (0.5 + 0.5 * math.sin(self._phase * 2.0 + idx)))
            c = QColor(cols[ci])
            c.setAlpha(alpha)
            p.setBrush(c)
            p.setPen(Qt.NoPen)
            p.drawEllipse(QPointF(px, py), sz, sz)
            pts.append((px, py, c))

        for i in range(len(pts)):
            x1, y1, c1 = pts[i]
            for j in range(i + 1, min(len(pts), i + 5)):
                x2, y2, _ = pts[j]
                if (x1 - x2) ** 2 + (y1 - y2) ** 2 < 24000.0:
                    lc = QColor(c1)
                    lc.setAlpha(22)
                    p.setPen(QPen(lc, 1.0))
                    p.drawLine(QPointF(x1, y1), QPointF(x2, y2))

        # 5. 顶部流光激光能量束
        scan_x = ((self._phase / (2.0 * math.pi)) * 1.4 - 0.2) * w
        beam = QLinearGradient(0, 0, w, 0)
        beam.setColorAt(0.0, QColor(0, 255, 157, 15))
        beam.setColorAt(0.25, QColor(0, 255, 157, 220))
        beam.setColorAt(0.50, QColor(0, 240, 255, 255))
        beam.setColorAt(0.75, QColor(255, 174, 0, 220))
        beam.setColorAt(1.0, QColor(255, 174, 0, 15))
        p.fillRect(0, 0, int(w), 3, beam)

        flare = QRadialGradient(scan_x, 2, 110)
        flare.setColorAt(0.0, QColor(255, 255, 255, 210))
        flare.setColorAt(0.4, QColor(0, 240, 255, 110))
        flare.setColorAt(1.0, QColor(0, 0, 0, 0))
        p.fillRect(int(scan_x - 110), 0, 220, 10, flare)
        p.end()


class CyberHeaderBanner(QWidget):
    """旗舰级斜翼梯形指挥大屏顶冠（含动态流光翼、赛事徽章、毫秒任务时钟）。"""

    def __init__(self, title: str, subtitle: str, parent: Optional[QWidget] = None):
        super().__init__(parent)
        self._title = title
        self._subtitle = subtitle
        self._phase = 0.0
        self.setFixedHeight(74)
        self._timer = QTimer(self)
        self._timer.timeout.connect(self._tick)
        self._timer.start(60)

    def _tick(self) -> None:
        if not self.isVisible():
            return
        self._phase = (self._phase + 0.08) % (2.0 * math.pi)
        self.update()

    def paintEvent(self, event) -> None:
        p = QPainter(self)
        p.setRenderHint(QPainter.Antialiasing, True)
        w, h = float(self.width()), float(self.height())
        cx = w * 0.5
        crest_w = min(w * 0.54, 780.0)
        pulse = 0.5 + 0.5 * math.sin(self._phase)

        # 两侧科技装甲长翼底线
        wing_grad = QLinearGradient(0, 0, w, 0)
        wing_grad.setColorAt(0.0, QColor(0, 255, 157, 20))
        wing_grad.setColorAt(0.22, QColor(0, 240, 255, 180))
        wing_grad.setColorAt(0.50, QColor(0, 255, 157, 255))
        wing_grad.setColorAt(0.78, QColor(255, 174, 0, 180))
        wing_grad.setColorAt(1.0, QColor(255, 174, 0, 20))

        # 左侧飞翼路径
        left_wing = QPolygonF([
            QPointF(4, 14),
            QPointF(cx - crest_w * 0.5 + 18, 14),
            QPointF(cx - crest_w * 0.5 - 12, h - 18),
            QPointF(24, h - 18),
        ])
        right_wing = QPolygonF([
            QPointF(w - 4, 14),
            QPointF(cx + crest_w * 0.5 - 18, 14),
            QPointF(cx + crest_w * 0.5 + 12, h - 18),
            QPointF(w - 24, h - 18),
        ])
        p.setBrush(QColor(8, 18, 38, 185))
        p.setPen(QPen(QColor(0, 240, 255, 70), 1.0))
        p.drawPolygon(left_wing)
        p.drawPolygon(right_wing)

        # 中央梯形主冠（炫酷旗舰大屏视觉锚点）
        crest = QPolygonF([
            QPointF(cx - crest_w * 0.5 - 10, 4),
            QPointF(cx + crest_w * 0.5 + 10, 4),
            QPointF(cx + crest_w * 0.5 - 26, h - 6),
            QPointF(cx - crest_w * 0.5 + 26, h - 6),
        ])
        c_fill = QLinearGradient(cx, 4, cx, h - 6)
        c_fill.setColorAt(0.0, QColor(14, 38, 72, 245))
        c_fill.setColorAt(0.55, QColor(7, 20, 42, 245))
        c_fill.setColorAt(1.0, QColor(4, 12, 28, 250))

        # 外发光轮廓
        halo = QColor(0, 240, 255, int(45 + 45 * pulse))
        p.setBrush(Qt.NoBrush)
        p.setPen(QPen(halo, 6.0))
        p.drawPolygon(crest)

        p.setBrush(c_fill)
        p.setPen(QPen(QBrush(wing_grad), 2.2))
        p.drawPolygon(crest)

        # 两侧动态发光能量折线
        for side in (-1, 1):
            for k in range(4):
                shift = ((self._phase * 2.5 + k * 0.8) % 3.2) / 3.2
                ox = cx + side * (crest_w * 0.5 + 18 + k * 14)
                alpha = int(60 + 180 * (1.0 - abs(shift - 0.5) * 2.0))
                cc = QColor(ROLE_C_HEX if side == -1 else ROLE_A_HEX)
                cc.setAlpha(max(30, min(255, alpha)))
                p.setPen(QPen(cc, 2.2))
                p.drawLine(QPointF(ox, 22), QPointF(ox - side * 8, h * 0.5))
                p.drawLine(QPointF(ox - side * 8, h * 0.5), QPointF(ox, h - 22))

        # 标题发光文字
        p.setFont(QFont("Microsoft YaHei", 19, QFont.Black))
        # 文字霓虹柔光影
        p.setPen(QColor(0, 240, 255, 70))
        p.drawText(QRectF(cx - crest_w * 0.5, 9, crest_w, 34), Qt.AlignCenter, self._title)
        p.setPen(QColor("#E6FFF7"))
        p.drawText(QRectF(cx - crest_w * 0.5, 8, crest_w, 34), Qt.AlignCenter, self._title)

        p.setFont(QFont("Microsoft YaHei", 9, QFont.Bold))
        p.setPen(QColor("#67E8F9"))
        p.drawText(QRectF(cx - crest_w * 0.5, 42, crest_w, 22), Qt.AlignCenter, self._subtitle)

        # 左翼实时系统遥测时钟
        now_s = time.strftime("%Y-%m-%d %H:%M:%S")
        ms = int((time.time() % 1.0) * 10)
        p.setFont(QFont("Consolas", 10, QFont.Bold))
        p.setPen(QColor(ROLE_C_HEX))
        p.drawText(QRectF(22, 18, 290, 20), Qt.AlignVCenter | Qt.AlignLeft, f"◈ {now_s}.{ms}")
        p.setFont(QFont("Microsoft YaHei UI", 8, QFont.Bold))
        p.setPen(QColor("#7DD3FC"))
        p.drawText(QRectF(22, 38, 290, 16), Qt.AlignVCenter | Qt.AlignLeft, "具身双臂 × 6路视觉 × DEEPSEEK 中枢")
        p.end()


class HudCard(QFrame):
    """45° 斜切科幻机甲装甲面板（带多层霓虹泛光 + 沿边追光能量粒子 + 科技斜纹角标）。"""

    def __init__(
        self,
        accent: str = ROLE_B_HEX,
        corner_len: int = 16,
        animated_chase: bool = True,
        parent: Optional[QWidget] = None,
    ):
        super().__init__(parent)
        self._accent = QColor(accent)
        self._corner_len = corner_len
        self._chase = animated_chase
        self._t = (id(self) % 100) / 100.0
        self.setAttribute(Qt.WA_TranslucentBackground, False)
        if animated_chase:
            self._timer = QTimer(self)
            self._timer.timeout.connect(self._tick)
            self._timer.start(65)

    def _tick(self) -> None:
        if not self.isVisible():
            return
        self._t = (self._t + 0.008) % 1.0
        self.update()

    def set_accent(self, accent: str) -> None:
        self._accent = QColor(accent)
        self.update()

    def paintEvent(self, event) -> None:
        p = QPainter(self)
        p.setRenderHint(QPainter.Antialiasing, True)
        rect = QRectF(2.5, 2.5, self.width() - 5.0, self.height() - 5.0)
        cut = min(14.0, float(self._corner_len))
        path = _chamfer_path(rect, cut=cut)

        # 1. 装甲玻璃渐变填充
        fill = QLinearGradient(0, 0, self.width() * 0.4, self.height())
        fill.setColorAt(0.0, QColor(12, 27, 54, 228))
        fill.setColorAt(0.5, QColor(6, 15, 32, 236))
        fill.setColorAt(1.0, QColor(4, 10, 22, 242))
        p.fillPath(path, fill)

        # 2. 顶部环境霓虹反光带
        top_glow = QLinearGradient(0, 0, 0, 34)
        c_top = QColor(self._accent)
        c_top.setAlpha(36)
        top_glow.setColorAt(0.0, c_top)
        top_glow.setColorAt(1.0, QColor(0, 0, 0, 0))
        p.save()
        p.setClipPath(path)
        p.fillRect(QRectF(0, 0, self.width(), 34), top_glow)
        # 左上角科幻警示斜纹装饰
        p.setPen(QPen(QColor(self._accent.red(), self._accent.green(), self._accent.blue(), 42), 2.0))
        for k in range(4):
            p.drawLine(QPointF(14 + k * 7, 3), QPointF(6 + k * 7, 13))
        p.restore()

        # 3. 双层外边框（柔光晕 + 锐利线条）
        halo = QColor(self._accent)
        halo.setAlpha(34)
        p.setBrush(Qt.NoBrush)
        p.setPen(QPen(halo, 4.5))
        p.drawPath(path)

        bc = QColor(self._accent)
        bc.setAlpha(115)
        p.setPen(QPen(bc, 1.2))
        p.drawPath(path)

        # 4. 沿斜切边框游走的激光流光点
        if self._chase and path.length() > 10:
            for offset in (0.0, 0.5):
                pos_pct = (self._t + offset) % 1.0
                pt = path.pointAtPercent(pos_pct)
                sp = QRadialGradient(pt, 26.0)
                c_hi = QColor(self._accent)
                c_hi.setAlpha(235)
                c_lo = QColor(self._accent)
                c_lo.setAlpha(0)
                sp.setColorAt(0.0, QColor(255, 255, 255, 240))
                sp.setColorAt(0.25, c_hi)
                sp.setColorAt(1.0, c_lo)
                p.setBrush(sp)
                p.setPen(Qt.NoPen)
                p.drawEllipse(pt, 24.0, 24.0)

        # 5. 四角高能斜切加强装甲角标
        cl = cut + 8.0
        strong = QColor(self._accent)
        strong.setAlpha(245)
        p.setBrush(Qt.NoBrush)
        p.setPen(QPen(strong, 2.4, Qt.SolidLine, Qt.RoundCap))
        x1, y1, x2, y2 = rect.left(), rect.top(), rect.right(), rect.bottom()
        # 左上斜角加强
        p.drawPolyline(QPolygonF([QPointF(x1, y1 + cl), QPointF(x1, y1 + cut), QPointF(x1 + cut, y1), QPointF(x1 + cl, y1)]))
        # 右上斜角加强
        p.drawPolyline(QPolygonF([QPointF(x2 - cl, y1), QPointF(x2 - cut, y1), QPointF(x2, y1 + cut), QPointF(x2, y1 + cl)]))
        # 左下斜角加强
        p.drawPolyline(QPolygonF([QPointF(x1, y2 - cl), QPointF(x1, y2 - cut), QPointF(x1 + cut, y2), QPointF(x1 + cl, y2)]))
        # 右下斜角加强
        p.drawPolyline(QPolygonF([QPointF(x2 - cl, y2), QPointF(x2 - cut, y2), QPointF(x2, y2 - cut), QPointF(x2, y2 - cl)]))
        p.end()


class RoleRelayBar(QWidget):
    """三角色等离子接力指挥舱：斜切机甲徽章 + 流动等离子能量粒子 + 实时主导扫光高亮。"""

    ROLES = [
        ("A", "角色 A · 评茶规范与感官复核", "国标规则 · 备样确认 · 人工终审", ROLE_A_HEX),
        ("C", "角色 C · 双臂控制与人机交互", "RM65傲意手 · RM75知行爪 · 示教互锁", ROLE_C_HEX),
        ("B", "角色 B · 视觉检测与 AI 审评", "6路感知 · OpenCV量化 · DeepSeek", ROLE_B_HEX),
    ]

    STAGE_MAP: Dict[WorkflowStage, Tuple[List[str], Dict[str, str]]] = {
        WorkflowStage.IDLE: (["A"], {"A": "选择茶样与国标阈值把关", "C": "双臂安全就绪", "B": "6路视觉待命"}),
        WorkflowStage.ASK_RAW_CAPTURE: (["A"], {"A": "01台摊样 · 发起原茶采图", "C": "双臂待命", "B": "原茶镜头对焦就绪"}),
        WorkflowStage.CONFIRM_RAW_IMAGE: (["A", "B"], {"A": "核对原茶图像确认", "C": "等待投茶指令", "B": "已生成红绿碎片轮廓标注"}),
        WorkflowStage.ASK_FEED_TEA: (["A", "C"], {"A": "确认工位安全下达投茶", "C": "准备双臂初始归位", "B": "腕部D405识码就绪"}),
        WorkflowStage.ARM1_RUNNING: (["C", "B"], {"A": "过程监护", "C": "RM65+傲意手投茶送交接", "B": "腕部D405实时二维码核对"}),
        WorkflowStage.ARM2_WATER_RUNNING: (["C"], {"A": "过程监护", "C": "RM75放热水器 · RM65点击取水", "B": "全局画面实时留证"}),
        WorkflowStage.WAIT_WATER: (["C"], {"A": "监控定量注水", "C": "定量取水倒计时管控", "B": "全局与成品镜头监控"}),
        WorkflowStage.ARM2_STEEP_RUNNING: (["C"], {"A": "过程监护", "C": "RM75+知行爪移杯至静泡区", "B": "全程视觉留证"}),
        WorkflowStage.WAIT_STEEP: (["C", "A"], {"A": "把控国标静泡容差", "C": "静泡精准计时倒数", "B": "曝光与白平衡锁定"}),
        WorkflowStage.ARM2_OBSERVE_RUNNING: (["C"], {"A": "准备成品核验", "C": "RM75移杯至04观察区", "B": "04台双成品镜头就绪"}),
        WorkflowStage.ASK_BREW_CAPTURE: (["A", "B"], {"A": "确认液面平稳发起采图", "C": "制样执行完毕", "B": "双视角成品同步抓拍"}),
        WorkflowStage.CONFIRM_BREW_IMAGE: (["A", "B"], {"A": "确认成品双图质量", "C": "双臂安全待命", "B": "已算CIE Lab与ΔE*ab色差"}),
        WorkflowStage.AI_ANALYZING: (["B"], {"A": "等待综合辅助结论", "C": "双臂安全待命", "B": "DeepSeek生成国标审评报告"}),
        WorkflowStage.COMPLETED: (["A", "B"], {"A": "人工感官终审与归档", "C": "可切换下一茶样", "B": "八维雷达与多图对照已更新"}),
    }

    def __init__(self, compact: bool = False, parent: Optional[QWidget] = None):
        super().__init__(parent)
        self._compact = compact
        self._active_roles: List[str] = ["A"]
        self._role_notes: Dict[str, str] = {
            "A": "选择茶样与国标阈值把关",
            "C": "双臂安全就绪",
            "B": "6路视觉待命",
        }
        self._phase = 0.0
        self.setFixedHeight(56 if compact else 68)

        self._anim_timer = QTimer(self)
        self._anim_timer.timeout.connect(self._tick)
        self._anim_timer.start(55)

    def _tick(self) -> None:
        if not self.isVisible():
            return
        self._phase = (self._phase + 0.14) % (2.0 * math.pi)
        self.update()

    def set_stage(self, stage: WorkflowStage) -> None:
        active, notes = self.STAGE_MAP.get(stage, (["A"], self._role_notes))
        self._active_roles = list(active)
        self._role_notes = dict(notes)
        self.update()

    def paintEvent(self, event) -> None:
        p = QPainter(self)
        p.setRenderHint(QPainter.Antialiasing, True)
        w, h = float(self.width()), float(self.height())
        gap = 34.0
        card_w = (w - gap * 2.0 - 6.0) / 3.0
        pulse = 0.5 + 0.5 * math.sin(self._phase)

        for idx, (code, title, desc, hex_c) in enumerate(self.ROLES):
            x = 3.0 + idx * (card_w + gap)
            rect = QRectF(x, 4.0, card_w, h - 8.0)
            path = _chamfer_path(rect, cut=11.0)
            is_active = code in self._active_roles
            accent = QColor(hex_c)

            if is_active:
                halo = QColor(accent)
                halo.setAlpha(int(48 + 56 * pulse))
                p.setBrush(Qt.NoBrush)
                p.setPen(QPen(halo, 5.5))
                p.drawPath(path)

            bg = QLinearGradient(rect.left(), rect.top(), rect.right(), rect.bottom())
            if is_active:
                c_bg = QColor(accent)
                c_bg.setAlpha(58)
                bg.setColorAt(0.0, c_bg)
                bg.setColorAt(0.55, QColor(8, 22, 44, 240))
                bg.setColorAt(1.0, QColor(5, 14, 30, 245))
            else:
                bg.setColorAt(0.0, QColor(10, 20, 38, 205))
                bg.setColorAt(1.0, QColor(5, 11, 22, 215))
            p.fillPath(path, bg)

            # 激活态斜向流光扫过特效
            if is_active:
                p.save()
                p.setClipPath(path)
                sweep_x = rect.left() + ((self._phase / (2.0 * math.pi)) * 1.6 - 0.3) * rect.width()
                sg = QLinearGradient(sweep_x - 50, 0, sweep_x + 50, rect.height())
                sg.setColorAt(0.0, QColor(255, 255, 255, 0))
                sg.setColorAt(0.5, QColor(accent.red(), accent.green(), accent.blue(), 42))
                sg.setColorAt(1.0, QColor(255, 255, 255, 0))
                p.fillRect(QRectF(sweep_x - 50, rect.top(), 100, rect.height()), sg)
                p.restore()

            bcol = QColor(accent)
            bcol.setAlpha(int(215 + 40 * pulse) if is_active else 65)
            p.setBrush(Qt.NoBrush)
            p.setPen(QPen(bcol, 2.0 if is_active else 1.0))
            p.drawPath(path)

            # 六边形角色大徽章
            bsz = 34.0 if self._compact else 40.0
            bx = rect.left() + 12.0
            by = rect.center().y() - bsz * 0.5
            b_rect = QRectF(bx, by, bsz, bsz)
            b_path = _chamfer_path(b_rect, cut=8.0)
            bf = QColor(accent)
            bf.setAlpha(240 if is_active else 55)
            p.fillPath(b_path, bf)
            p.setPen(QPen(accent, 1.4))
            p.drawPath(b_path)

            p.setFont(QFont("Consolas", 14 if self._compact else 16, QFont.Black))
            p.setPen(QColor("#030812") if is_active else accent)
            p.drawText(b_rect, Qt.AlignCenter, code)

            # 右上角战术状态胶囊
            pill_w = 78.0 if self._compact else 86.0
            pill_h = 20.0
            pill_rect = QRectF(rect.right() - pill_w - 12.0, rect.top() + 7.0, pill_w, pill_h)
            if is_active:
                pc = QColor(accent)
                pc.setAlpha(58)
                p.setBrush(pc)
                p.setPen(QPen(accent, 1.2))
                p.drawRoundedRect(pill_rect, 4, 4)
                p.setFont(QFont("Microsoft YaHei", 8, QFont.Bold))
                p.setPen(accent)
                p.drawText(pill_rect, Qt.AlignCenter, "◉ 当前主导")
            else:
                p.setBrush(QColor(14, 24, 44, 185))
                p.setPen(QPen(QColor("#2A3F63"), 1.0))
                p.drawRoundedRect(pill_rect, 4, 4)
                p.setFont(QFont("Microsoft YaHei", 8))
                p.setPen(QColor("#64748b"))
                p.drawText(pill_rect, Qt.AlignCenter, "◇ 协同待命")

            tx = b_rect.right() + 10.0
            tw = pill_rect.left() - tx - 6.0
            p.setFont(QFont("Microsoft YaHei", 10 if self._compact else 11, QFont.Black))
            p.setPen(QColor("#ffffff") if is_active else QColor("#94a3b8"))
            p.drawText(QRectF(tx, rect.top() + 6.0, tw, 22.0), Qt.AlignVCenter | Qt.AlignLeft, title)

            note = self._role_notes.get(code, desc)
            p.setFont(QFont("Microsoft YaHei", 8 if self._compact else 9, QFont.Bold if is_active else QFont.Normal))
            p.setPen(accent if is_active else QColor("#64748b"))
            p.drawText(
                QRectF(tx, rect.top() + (27.0 if self._compact else 33.0), rect.right() - tx - 10.0, 22.0),
                Qt.AlignVCenter | Qt.AlignLeft,
                note if is_active else desc,
            )

            # 角色之间的流动等离子能量导管
            if idx < 2:
                x1, x2 = rect.right() + 2.0, rect.right() + gap - 2.0
                cy = rect.center().y()
                p.setPen(QPen(QColor(0, 240, 255, 75), 2.0))
                p.drawLine(QPointF(x1, cy), QPointF(x2, cy))
                orb_t = (self._phase / (2.0 * math.pi)) % 1.0
                ox = x1 + (x2 - x1) * orb_t
                og = QRadialGradient(ox, cy, 8.0)
                og.setColorAt(0.0, QColor(255, 255, 255, 255))
                og.setColorAt(0.45, QColor(0, 240, 255, 220))
                og.setColorAt(1.0, QColor(0, 240, 255, 0))
                p.setBrush(og)
                p.setPen(Qt.NoPen)
                p.drawEllipse(QPointF(ox, cy), 7.5, 7.5)
        p.end()


class DualArmDigitalTwinWidget(QWidget):
    """实时 3D 透视双臂数字孪生全息舞台（RM65 6轴+灵巧手 × RM75 7轴+夹爪 × 5工位全息台面）。"""

    def __init__(self, parent: Optional[QWidget] = None):
        super().__init__(parent)
        self.setMinimumHeight(230)
        self._j1: List[float] = [0.0, -10.0, 95.0, 165.0, -60.0, 80.0]
        self._j2: List[float] = [-12.0, 10.0, 5.0, 90.0, 5.0, 75.0, -75.0]
        self._a1_online = False
        self._a2_online = False
        self._stage = WorkflowStage.IDLE
        self._phase = 0.0

        self._timer = QTimer(self)
        self._timer.timeout.connect(self._tick)
        self._timer.start(45)

    def _tick(self) -> None:
        if not self.isVisible():
            return
        self._phase = (self._phase + 0.07) % (2.0 * math.pi)
        self.update()

    def update_state(
        self,
        a1_online: bool,
        j1: List[float],
        a2_online: bool,
        j2: List[float],
        stage: WorkflowStage,
    ) -> None:
        self._a1_online = a1_online
        self._a2_online = a2_online
        if a1_online and len(j1) >= 6:
            self._j1 = list(j1[:6])
        if a2_online and len(j2) >= 7:
            self._j2 = list(j2[:7])
        self._stage = stage

    def _project(self, x: float, y: float, z: float, cx: float, cy: float, scale: float) -> QPointF:
        """简易 3D 透视投影（带轻微呼吸视角摆动，立体感极强）。"""
        yaw = 0.06 * math.sin(self._phase * 0.4)
        rx = x * math.cos(yaw) - y * math.sin(yaw)
        ry = x * math.sin(yaw) + y * math.cos(yaw)
        pitch = 0.56
        py = ry * math.cos(pitch) - z * math.sin(pitch)
        pz = ry * math.sin(pitch) + z * math.cos(pitch)
        persp = 3.8 / max(1.6, 3.8 - py * 0.35)
        sx = cx + rx * scale * persp
        sy = cy - pz * scale * persp + py * scale * 0.16
        return QPointF(sx, sy)

    def _compute_arm_pts(self, base_x: float, joints: List[float], is_rm75: bool) -> List[Tuple[float, float, float]]:
        """由真实关节角计算紧凑且姿态自然的 3D 双臂运动学节点链（完整居中在全息台面上方）。"""
        j0 = math.radians(joints[0]) * 0.45
        j1 = math.radians(joints[1]) * 0.40
        j2 = math.radians(joints[2] if not is_rm75 else joints[3]) * 0.38
        j4 = math.radians(joints[4] if not is_rm75 else joints[5]) * 0.35

        # 若离线或处于纯零位，给予自然的前探工作姿态 + 轻柔微动，避免直挺戳出顶边
        all_zero = all(abs(x) < 0.5 for x in joints)
        if (not is_rm75 and not self._a1_online) or (is_rm75 and not self._a2_online) or all_zero:
            sgn = 1.0 if not is_rm75 else -1.0
            j0 = sgn * 0.28 + 0.22 * math.sin(self._phase * 0.7 + (0.0 if not is_rm75 else 1.8))
            j1 = 0.0
            j2 = 0.0
            j4 = 0.0

        p0 = (base_x, 0.36, 0.0)
        p1 = (base_x, 0.36, 0.22)
        l1, l2, l3 = 0.48, 0.44, 0.22

        # 肩部前倾抬起约 58°，肘部自然前折约 -32°，腕部微垂指向台面
        a1 = 1.02 - j1 * 0.55
        r1 = l1 * math.cos(a1)
        z1 = p1[2] + l1 * math.sin(a1)
        p2 = (p1[0] + r1 * math.sin(j0), p1[1] - r1 * math.cos(j0), z1)

        a2 = -0.32 - (j2 - 0.8) * 0.25
        r2 = l2 * math.cos(a2)
        z2 = max(0.24, z1 + l2 * math.sin(a2))
        p3 = (p2[0] + r2 * math.sin(j0), p2[1] - r2 * math.cos(j0), z2)

        a3 = -1.15 - j4 * 0.22
        r3 = l3 * math.cos(a3)
        z3 = max(0.10, z2 + l3 * math.sin(a3))
        p4 = (p3[0] + r3 * math.sin(j0), p3[1] - r3 * math.cos(j0), z3)
        return [p0, p1, p2, p3, p4]

    def paintEvent(self, event) -> None:
        p = QPainter(self)
        p.setRenderHint(QPainter.Antialiasing, True)
        w, h = float(self.width()), float(self.height())
        cx, cy = w * 0.5, h * 0.68
        scale = min(w / 3.25, h / 1.85)
        pulse = 0.5 + 0.5 * math.sin(self._phase * 2.0)

        # 1. 全息底座舞台背景晕染
        rad = QRadialGradient(cx, cy + 12, max(w, h) * 0.52)
        rad.setColorAt(0.0, QColor(0, 240, 255, 36))
        rad.setColorAt(0.55, QColor(0, 255, 157, 14))
        rad.setColorAt(1.0, QColor(2, 7, 18, 0))
        p.fillRect(0, 0, int(w), int(h), rad)

        # 2. 3D 透视全息工作台网格
        p.setPen(QPen(QColor(0, 240, 255, 42), 1.0))
        for gx in (-1.4, -1.05, -0.7, -0.35, 0.0, 0.35, 0.7, 1.05, 1.4):
            a = self._project(gx, -0.75, 0.0, cx, cy, scale)
            b = self._project(gx, 0.75, 0.0, cx, cy, scale)
            p.drawLine(a, b)
        for gy in (-0.75, -0.45, -0.15, 0.15, 0.45, 0.75):
            a = self._project(-1.4, gy, 0.0, cx, cy, scale)
            b = self._project(1.4, gy, 0.0, cx, cy, scale)
            p.drawLine(a, b)

        # 3. 五大物理工位全息定位圈 + 工位间发光能量路径弧
        zones = [
            (-1.12, -0.32, "01 原茶", ROLE_A_HEX, self._stage in (WorkflowStage.ASK_RAW_CAPTURE, WorkflowStage.CONFIRM_RAW_IMAGE)),
            (-0.42, -0.38, "交接区", ROLE_C_HEX, self._stage in (WorkflowStage.ARM1_RUNNING, WorkflowStage.ASK_FEED_TEA)),
            (0.08, -0.46, "热水器", "#FB7185", self._stage in (WorkflowStage.ARM2_WATER_RUNNING, WorkflowStage.WAIT_WATER)),
            (0.62, -0.38, "静泡区", ROLE_A_HEX, self._stage in (WorkflowStage.ARM2_STEEP_RUNNING, WorkflowStage.WAIT_STEEP)),
            (1.12, -0.32, "04 观察", ROLE_B_HEX, self._stage in (WorkflowStage.ARM2_OBSERVE_RUNNING, WorkflowStage.ASK_BREW_CAPTURE, WorkflowStage.CONFIRM_BREW_IMAGE, WorkflowStage.AI_ANALYZING, WorkflowStage.COMPLETED)),
        ]
        zone_pts = [self._project(zx, zy, 0.0, cx, cy, scale) for zx, zy, *_ in zones]
        for zi in range(len(zone_pts) - 1):
            p_a, p_b = zone_pts[zi], zone_pts[zi + 1]
            ctrl = QPointF((p_a.x() + p_b.x()) * 0.5, min(p_a.y(), p_b.y()) - 22.0)
            arc = QPainterPath(p_a)
            arc.quadTo(ctrl, p_b)
            p.setBrush(Qt.NoBrush)
            p.setPen(QPen(QColor(0, 240, 255, 72), 1.4, Qt.DashLine))
            p.drawPath(arc)
            # 沿工位弧线游走的能量光珠
            orb_p = arc.pointAtPercent((self._phase / (2.0 * math.pi) + zi * 0.25) % 1.0)
            p.setBrush(QColor(0, 255, 157, 220))
            p.setPen(Qt.NoPen)
            p.drawEllipse(orb_p, 2.6, 2.6)

        for idx_z, (zx, zy, zname, zcol, zact) in enumerate(zones):
            pt = zone_pts[idx_z]
            zc = QColor(zcol)
            if zact:
                rr = 18.0 + 8.0 * pulse
                zc_halo = QColor(zc)
                zc_halo.setAlpha(int(135 - 75 * pulse))
                p.setBrush(Qt.NoBrush)
                p.setPen(QPen(zc_halo, 2.2))
                p.drawEllipse(pt, rr, rr * 0.48)

            zc_fill = QColor(zc)
            zc_fill.setAlpha(75 if zact else 30)
            p.setBrush(zc_fill)
            p.setPen(QPen(zc, 1.8 if zact else 1.0))
            p.drawEllipse(pt, 15.0, 7.5)

            # 当前激活工位绘制全息茶杯光柱 + 升腾微粒
            if zact:
                beam = QLinearGradient(pt.x(), pt.y() - 48, pt.x(), pt.y())
                c_top = QColor(zc)
                c_top.setAlpha(0)
                c_bot = QColor(zc)
                c_bot.setAlpha(105)
                beam.setColorAt(0.0, c_top)
                beam.setColorAt(1.0, c_bot)
                p.fillRect(QRectF(pt.x() - 11, pt.y() - 48, 22, 48), beam)
                p.setBrush(QColor(255, 255, 255, 45))
                p.setPen(QPen(QColor("#ffffff"), 1.5))
                p.drawRoundedRect(QRectF(pt.x() - 7, pt.y() - 16, 14, 14), 2, 2)
                for sp_i in range(4):
                    st = ((self._phase / (2.0 * math.pi)) + sp_i * 0.25) % 1.0
                    spx = pt.x() + math.sin(self._phase * 2.0 + sp_i * 1.7) * 6.0
                    spy = pt.y() - 16.0 - st * 32.0
                    sc = QColor(zc)
                    sc.setAlpha(int((1.0 - st) * 210))
                    p.setBrush(sc)
                    p.setPen(Qt.NoPen)
                    p.drawEllipse(QPointF(spx, spy), 2.2, 2.2)

            p.setFont(QFont("Microsoft YaHei UI", 8, QFont.Bold))
            p.setPen(zc if zact else QColor("#94a3b8"))
            p.drawText(QRectF(pt.x() - 34, pt.y() + 8, 68, 16), Qt.AlignCenter, zname)

        # 4. 渲染双机械臂 3D 发光骨架（RM65 翡翠绿 + RM75 极光青）
        for base_x, joints, is_rm75, hex_c, tag in (
            (-0.62, self._j1, False, ROLE_C_HEX, "RM65·傲意手"),
            (0.62, self._j2, True, ROLE_B_HEX, "RM75·知行爪"),
        ):
            pts3d = self._compute_arm_pts(base_x, joints, is_rm75)
            pts2d = [self._project(x, y, z, cx, cy, scale) for x, y, z in pts3d]
            col = QColor(hex_c)

            # 底座光环
            p.setBrush(QColor(col.red(), col.green(), col.blue(), 45))
            p.setPen(QPen(col, 1.8))
            p.drawEllipse(pts2d[0], 20.0, 9.5)
            p.setFont(QFont("Consolas", 7, QFont.Bold))
            p.setPen(col)
            p.drawText(QRectF(pts2d[0].x() - 45, pts2d[0].y() + 10, 90, 14), Qt.AlignCenter, tag)

            # 多层发光连杆
            for i in range(len(pts2d) - 1):
                halo_c = QColor(col)
                halo_c.setAlpha(65)
                p.setPen(QPen(halo_c, 9.0 - i * 1.2, Qt.SolidLine, Qt.RoundCap))
                p.drawLine(pts2d[i], pts2d[i + 1])

                p.setPen(QPen(col, 3.6 - i * 0.4, Qt.SolidLine, Qt.RoundCap))
                p.drawLine(pts2d[i], pts2d[i + 1])

                p.setPen(QPen(QColor(255, 255, 255, 210), 1.2, Qt.SolidLine, Qt.RoundCap))
                p.drawLine(pts2d[i], pts2d[i + 1])

            # 发光关节圆环
            for i, pt in enumerate(pts2d[1:], start=1):
                r = 5.5 if i < len(pts2d) - 1 else 4.5
                p.setBrush(QColor("#040B18"))
                p.setPen(QPen(col, 2.0))
                p.drawEllipse(pt, r, r)
                p.setBrush(QColor("#ffffff"))
                p.setPen(Qt.NoPen)
                p.drawEllipse(pt, 2.0, 2.0)

            # 末端执行器全息锥（RM65 画出腕部 D405 扫描光锥）
            tip = pts2d[-1]
            if not is_rm75:
                cone = QPolygonF([tip, QPointF(tip.x() - 18, tip.y() + 34), QPointF(tip.x() + 18, tip.y() + 34)])
                cg = QLinearGradient(tip.x(), tip.y(), tip.x(), tip.y() + 34)
                cg.setColorAt(0.0, QColor(0, 255, 157, 110))
                cg.setColorAt(1.0, QColor(0, 255, 157, 0))
                p.setBrush(cg)
                p.setPen(Qt.NoPen)
                p.drawPolygon(cone)

        # 5. 右上/左上全息 HUD 坐标水印
        p.setFont(QFont("Consolas", 8, QFont.Bold))
        s1 = "LIVE" if self._a1_online else "SIM"
        s2 = "LIVE" if self._a2_online else "SIM"
        p.setPen(QColor(ROLE_C_HEX))
        p.drawText(QRectF(8, 4, w * 0.5, 16), Qt.AlignLeft | Qt.AlignVCenter, f"3D TWIN // RM65[{s1}]  RM75[{s2}]")
        p.setPen(QColor("#64748b"))
        p.drawText(QRectF(w * 0.5, 4, w * 0.5 - 8, 16), Qt.AlignRight | Qt.AlignVCenter, "KINEMATICS SYNC 22Hz")
        p.end()


class BionicHandWidget(QWidget):
    """傲意 RH-A001 六自由度仿生灵巧手全息骨架（拖动滑块/切换手势时 5 指实时弯曲与拇指旋转）。"""

    def __init__(self, parent: Optional[QWidget] = None):
        super().__init__(parent)
        self._pose: List[int] = [0, 0, 0, 0, 0, 0]  # [拇指弯, 食指, 中指, 无名指, 小指, 拇指旋]
        self.setMinimumSize(175, 150)

    def set_pose(self, pose: List[int]) -> None:
        if len(pose) == 6:
            self._pose = [max(0, min(1000, int(x))) for x in pose]
            self.update()

    def paintEvent(self, event) -> None:
        p = QPainter(self)
        p.setRenderHint(QPainter.Antialiasing, True)
        w, h = float(self.width()), float(self.height())

        # 背景框
        bg = _chamfer_path(QRectF(1.5, 1.5, w - 3.0, h - 3.0), cut=10.0)
        p.fillPath(bg, QColor(4, 11, 24, 235))
        p.setPen(QPen(QColor(0, 255, 157, 95), 1.2))
        p.drawPath(bg)

        cx = w * 0.52
        palm_y = h * 0.68
        palm_w = min(w * 0.34, 58.0)
        palm_h = min(h * 0.30, 46.0)

        # 全息手掌装甲底座
        palm = QPolygonF([
            QPointF(cx - palm_w * 0.45, palm_y - palm_h * 0.5),
            QPointF(cx + palm_w * 0.48, palm_y - palm_h * 0.46),
            QPointF(cx + palm_w * 0.40, palm_y + palm_h * 0.5),
            QPointF(cx - palm_w * 0.38, palm_y + palm_h * 0.5),
        ])
        p.setBrush(QColor(0, 255, 157, 30))
        p.setPen(QPen(QColor(ROLE_C_HEX), 1.6))
        p.drawPolygon(palm)

        # 掌心核心反应圈
        p.setBrush(QColor(0, 240, 255, 45))
        p.setPen(QPen(QColor(ROLE_B_HEX), 1.4))
        p.drawEllipse(QPointF(cx, palm_y + 2), 9.0, 9.0)

        # 绘制四指（食指/中指/无名指/小指：pose[1..4]）
        finger_specs = [
            (1, -0.34, 46.0, "食"),
            (2, -0.10, 52.0, "中"),
            (3, 0.14, 48.0, "无"),
            (4, 0.36, 38.0, "小"),
        ]
        for idx, x_off, max_len, _lbl in finger_specs:
            curl = self._pose[idx] / 1000.0  # 0=伸直, 1=全握
            bx = cx + palm_w * x_off
            by = palm_y - palm_h * 0.48
            # 随着弯曲增大，指节视觉缩短并向掌心微收，颜色从翡翠变极光青/琥珀
            seg1 = max_len * 0.52 * (1.0 - 0.38 * curl)
            seg2 = max_len * 0.48 * (1.0 - 0.62 * curl)
            mid = QPointF(bx, by - seg1)
            tip = QPointF(bx, mid.y() - seg2 + curl * 14.0)

            col = QColor(ROLE_A_HEX if curl > 0.65 else (ROLE_B_HEX if curl > 0.25 else ROLE_C_HEX))
            halo = QColor(col)
            halo.setAlpha(65)
            p.setPen(QPen(halo, 7.0, Qt.SolidLine, Qt.RoundCap))
            p.drawLine(QPointF(bx, by), mid)
            p.drawLine(mid, tip)
            p.setPen(QPen(col, 2.8, Qt.SolidLine, Qt.RoundCap))
            p.drawLine(QPointF(bx, by), mid)
            p.drawLine(mid, tip)

            for pt in (QPointF(bx, by), mid, tip):
                p.setBrush(QColor("#ffffff"))
                p.setPen(QPen(col, 1.4))
                p.drawEllipse(pt, 3.0, 3.0)

        # 绘制大拇指（pose[0]=弯曲, pose[5]=旋转）
        t_curl = self._pose[0] / 1000.0
        t_rot = self._pose[5] / 1000.0
        tbx = cx - palm_w * 0.44
        tby = palm_y + palm_h * 0.08
        angle = math.radians(-148.0 + t_rot * 75.0)
        tl1 = 24.0 * (1.0 - 0.25 * t_curl)
        tl2 = 20.0 * (1.0 - 0.50 * t_curl)
        tm = QPointF(tbx + tl1 * math.cos(angle), tby + tl1 * math.sin(angle))
        tt = QPointF(tm.x() + tl2 * math.cos(angle + t_curl * 0.9), tm.y() + tl2 * math.sin(angle + t_curl * 0.9))
        tc = QColor(ROLE_A_HEX if t_curl > 0.6 else ROLE_C_HEX)
        p.setPen(QPen(QColor(tc.red(), tc.green(), tc.blue(), 70), 7.5, Qt.SolidLine, Qt.RoundCap))
        p.drawLine(QPointF(tbx, tby), tm)
        p.drawLine(tm, tt)
        p.setPen(QPen(tc, 3.0, Qt.SolidLine, Qt.RoundCap))
        p.drawLine(QPointF(tbx, tby), tm)
        p.drawLine(tm, tt)
        for pt in (QPointF(tbx, tby), tm, tt):
            p.setBrush(QColor("#ffffff"))
            p.setPen(QPen(tc, 1.4))
            p.drawEllipse(pt, 3.2, 3.2)

        p.setFont(QFont("Consolas", 8, QFont.Bold))
        p.setPen(QColor(ROLE_C_HEX))
        p.drawText(QRectF(8, 4, w - 16, 16), Qt.AlignLeft | Qt.AlignVCenter, "RH-A001 BIONIC")
        p.setPen(QColor("#67E8F9"))
        p.drawText(QRectF(8, h - 18, w - 16, 15), Qt.AlignCenter, f"ROT:{self._pose[5]}  GRIP:{int(sum(self._pose[:5])/50)}%")
        p.end()


class TeaRadarChartWidget(QWidget):
    """国标八维珠茶审评全息雷达图（成交样 R 琥珀金 vs 当前盲样 极光青 + 动态旋转雷达扫描扇）。"""

    AXES = ["形状", "色泽", "整碎", "净度", "汤色", "叶底", "香气", "滋味"]

    def __init__(self, parent: Optional[QWidget] = None):
        super().__init__(parent)
        self.setMinimumHeight(185)
        self._ref_vals: List[float] = [0.88, 0.86, 0.90, 0.94, 0.90, 0.82, 0.85, 0.85]
        self._cur_vals: Optional[List[float]] = None
        self._cur_label = "等待采样"
        self._sweep_deg = 0.0

        self._timer = QTimer(self)
        self._timer.timeout.connect(self._tick)
        self._timer.start(50)

    def _tick(self) -> None:
        if not self.isVisible():
            return
        self._sweep_deg = (self._sweep_deg + 3.2) % 360.0
        self.update()

    def set_scores(
        self,
        ref_vals: Optional[List[float]],
        cur_vals: Optional[List[float]],
        cur_label: str = "当前样",
    ) -> None:
        if ref_vals and len(ref_vals) == 8:
            self._ref_vals = [max(0.15, min(1.0, float(v))) for v in ref_vals]
        self._cur_vals = [max(0.15, min(1.0, float(v))) for v in cur_vals] if (cur_vals and len(cur_vals) == 8) else None
        self._cur_label = cur_label
        self.update()

    def paintEvent(self, event) -> None:
        p = QPainter(self)
        p.setRenderHint(QPainter.Antialiasing, True)
        w, h = float(self.width()), float(self.height())
        cx, cy = w * 0.5, h * 0.54
        radius = min(w * 0.34, h * 0.37)
        n = len(self.AXES)

        # 1. 同心八边形蜘蛛网格
        for ring in (0.25, 0.5, 0.75, 1.0):
            poly = QPolygonF()
            for i in range(n):
                ang = math.radians(-90.0 + i * 360.0 / n)
                poly.append(QPointF(cx + radius * ring * math.cos(ang), cy + radius * ring * math.sin(ang)))
            p.setBrush(Qt.NoBrush)
            p.setPen(QPen(QColor(0, 240, 255, 58 if ring == 1.0 else 28), 1.2 if ring == 1.0 else 0.9))
            p.drawPolygon(poly)

        # 2. 放射轴线 + 维度标签
        p.setFont(QFont("Microsoft YaHei", 8, QFont.Bold))
        for i, name in enumerate(self.AXES):
            ang = math.radians(-90.0 + i * 360.0 / n)
            ex = cx + radius * math.cos(ang)
            ey = cy + radius * math.sin(ang)
            p.setPen(QPen(QColor(0, 240, 255, 38), 1.0))
            p.drawLine(QPointF(cx, cy), QPointF(ex, ey))

            lx = cx + (radius + 17.0) * math.cos(ang)
            ly = cy + (radius + 14.0) * math.sin(ang)
            p.setPen(QColor("#BAE6FD"))
            p.drawText(QRectF(lx - 22, ly - 9, 44, 18), Qt.AlignCenter, name)

        # 3. 旋转全息雷达扫描光锥
        scan_rect = QRectF(cx - radius, cy - radius, radius * 2.0, radius * 2.0)
        cg = QConicalGradient(cx, cy, -self._sweep_deg)
        cg.setColorAt(0.0, QColor(0, 240, 255, 78))
        cg.setColorAt(0.14, QColor(0, 240, 255, 0))
        cg.setColorAt(1.0, QColor(0, 240, 255, 0))
        p.setBrush(cg)
        p.setPen(Qt.NoPen)
        p.drawEllipse(scan_rect)

        # 4. 参照样 R 多边形（琥珀金）
        def _draw_poly(vals: List[float], hex_c: str, fill_alpha: int) -> None:
            poly = QPolygonF()
            for i, v in enumerate(vals):
                ang = math.radians(-90.0 + i * 360.0 / n)
                poly.append(QPointF(cx + radius * v * math.cos(ang), cy + radius * v * math.sin(ang)))
            col = QColor(hex_c)
            p.setBrush(QColor(col.red(), col.green(), col.blue(), fill_alpha))
            p.setPen(QPen(col, 2.0))
            p.drawPolygon(poly)
            for pt in poly:
                p.setBrush(QColor("#ffffff"))
                p.setPen(QPen(col, 1.4))
                p.drawEllipse(pt, 3.0, 3.0)

        _draw_poly(self._ref_vals, ROLE_A_HEX, 36)
        if self._cur_vals is not None:
            _draw_poly(self._cur_vals, ROLE_B_HEX, 58)

        # 5. 图例
        p.setFont(QFont("Microsoft YaHei", 8, QFont.Bold))
        p.setPen(QColor(ROLE_A_HEX))
        p.drawText(QRectF(8, 3, w * 0.5, 16), Qt.AlignLeft | Qt.AlignVCenter, "◆ R 成交基准")
        p.setPen(QColor(ROLE_B_HEX))
        p.drawText(QRectF(w * 0.5, 3, w * 0.5 - 8, 16), Qt.AlignRight | Qt.AlignVCenter, f"◆ {self._cur_label}")
        p.end()


class NeuralWaveWidget(QWidget):
    """DeepSeek AI 神经推理频谱波（分析中剧烈涌动，平时轻柔呼吸）。"""

    def __init__(self, parent: Optional[QWidget] = None):
        super().__init__(parent)
        self.setFixedHeight(28)
        self._active = False
        self._phase = 0.0
        self._timer = QTimer(self)
        self._timer.timeout.connect(self._tick)
        self._timer.start(45)

    def set_active(self, active: bool) -> None:
        self._active = active

    def _tick(self) -> None:
        if not self.isVisible():
            return
        self._phase = (self._phase + (0.28 if self._active else 0.09)) % (2.0 * math.pi)
        self.update()

    def paintEvent(self, event) -> None:
        p = QPainter(self)
        p.setRenderHint(QPainter.Antialiasing, True)
        w, h = float(self.width()), float(self.height())
        mid = h * 0.5

        waves = [
            (ROLE_B_HEX, 1.0, 0.0, 1.8),
            (ROLE_C_HEX, 1.45, 1.3, 1.3),
            (ACCENT_PURPLE, 2.1, 2.4, 1.1),
        ]
        for hex_c, freq, off, pen_w in waves:
            path = QPainterPath()
            amp = (h * 0.36 if self._active else h * 0.16)
            for x in range(0, int(w), 4):
                xn = x / max(1.0, w)
                env = math.sin(xn * math.pi)
                y = mid + math.sin(xn * math.pi * 6.0 * freq + self._phase + off) * amp * env
                if x == 0:
                    path.moveTo(x, y)
                else:
                    path.lineTo(x, y)
            c = QColor(hex_c)
            c.setAlpha(220 if self._active else 135)
            p.setPen(QPen(c, pen_w))
            p.setBrush(Qt.NoBrush)
            p.drawPath(path)
        p.end()


class NeonFlowStepper(QWidget):
    """5 段式高能赛博链路步骤条（角色色标 + 发光脉冲连线 + 斜切节点）。"""

    STEPS = [
        ("1. 原茶采图分析", "A", ROLE_A_HEX),
        ("2. 臂1识码投茶", "C", ROLE_C_HEX),
        ("3. 臂2注水静泡", "C", ROLE_C_HEX),
        ("4. 双视角成品采图", "B", ROLE_B_HEX),
        ("5. AI审评与复核", "B·A", ROLE_B_HEX),
    ]

    def __init__(self, parent: Optional[QWidget] = None):
        super().__init__(parent)
        self._current_idx = 0
        self._is_idle = True
        self._is_completed = False
        self._phase = 0.0
        self.setFixedHeight(38)

        self._timer = QTimer(self)
        self._timer.timeout.connect(self._tick)
        self._timer.start(60)

    def _tick(self) -> None:
        if not self.isVisible():
            return
        self._phase = (self._phase + 0.18) % (2.0 * math.pi)
        self.update()

    def set_progress(self, macro_idx: int, is_idle: bool, is_completed: bool) -> None:
        self._current_idx = max(0, min(len(self.STEPS) - 1, macro_idx))
        self._is_idle = is_idle
        self._is_completed = is_completed
        self.update()

    def paintEvent(self, event) -> None:
        p = QPainter(self)
        p.setRenderHint(QPainter.Antialiasing, True)
        w, h = float(self.width()), float(self.height())
        n = len(self.STEPS)
        pad_x = 12.0
        slot_w = (w - pad_x * 2.0) / n
        cy = h * 0.5
        pulse = 0.5 + 0.5 * math.sin(self._phase)

        for i in range(n - 1):
            x1 = pad_x + (i + 0.5) * slot_w
            x2 = pad_x + (i + 1.5) * slot_w
            done = self._is_completed or (not self._is_idle and i < self._current_idx)
            if done:
                grad = QLinearGradient(x1, cy, x2, cy)
                grad.setColorAt(0.0, QColor(ROLE_C_HEX))
                grad.setColorAt(1.0, QColor(ROLE_B_HEX))
                p.setPen(QPen(QBrush(grad), 3.0))
            else:
                p.setPen(QPen(QColor("#1B2D4E"), 2.0, Qt.DashLine))
            p.drawLine(QPointF(x1, cy), QPointF(x2, cy))

        for i, (label, role_tag, hex_c) in enumerate(self.STEPS):
            cx = pad_x + (i + 0.5) * slot_w
            pw = min(slot_w - 14.0, 210.0)
            ph = 28.0
            rect = QRectF(cx - pw * 0.5, cy - ph * 0.5, pw, ph)
            path = _chamfer_path(rect, cut=7.0)
            accent = QColor(hex_c)

            is_done = self._is_completed or (not self._is_idle and i < self._current_idx)
            is_act = (not self._is_idle) and (not self._is_completed) and (i == self._current_idx)

            if is_act:
                halo = QColor(accent)
                halo.setAlpha(int(65 + 85 * pulse))
                p.setBrush(Qt.NoBrush)
                p.setPen(QPen(halo, 4.5))
                p.drawPath(path)
                p.fillPath(path, QColor(accent.red(), accent.green(), accent.blue(), 55))
                p.setBrush(Qt.NoBrush)
                p.setPen(QPen(accent, 1.8))
                p.drawPath(path)
            elif is_done:
                p.fillPath(path, QColor(6, 78, 59, 215))
                p.setBrush(Qt.NoBrush)
                p.setPen(QPen(QColor(ROLE_C_HEX), 1.4))
                p.drawPath(path)
            else:
                p.fillPath(path, QColor(10, 20, 38, 225))
                p.setBrush(Qt.NoBrush)
                p.setPen(QPen(QColor("#23375A"), 1.0))
                p.drawPath(path)

            dot_r = 9.0
            dot_rect = QRectF(rect.left() + 8.0, cy - dot_r, dot_r * 2.0, dot_r * 2.0)
            if is_done:
                p.setBrush(QColor(ROLE_C_HEX))
                p.setPen(Qt.NoPen)
                p.drawEllipse(dot_rect)
                p.setPen(QColor("#030812"))
                p.setFont(QFont("Microsoft YaHei", 8, QFont.Bold))
                p.drawText(dot_rect, Qt.AlignCenter, "✓")
            else:
                dc = QColor(accent)
                dc.setAlpha(240 if is_act else 75)
                p.setBrush(dc)
                p.setPen(Qt.NoPen)
                p.drawEllipse(dot_rect)
                p.setPen(QColor("#030812") if is_act else QColor("#94a3b8"))
                p.setFont(QFont("Consolas", 7, QFont.Bold))
                p.drawText(dot_rect, Qt.AlignCenter, role_tag[:1])

            p.setFont(QFont("Microsoft YaHei", 9, QFont.Bold if (is_act or is_done) else QFont.Normal))
            p.setPen(QColor("#ffffff") if is_act else (QColor("#a7f3d0") if is_done else QColor("#64748b")))
            p.drawText(
                QRectF(dot_rect.right() + 5.0, rect.top(), rect.right() - dot_rect.right() - 10.0, rect.height()),
                Qt.AlignVCenter | Qt.AlignLeft,
                label,
            )
        p.end()


class CircularCountdownWidget(QWidget):
    """JARVIS 三环反向旋转科幻反应堆倒计时仪表（60 激光刻度 + 双反向陀螺环 + 核心光晕）。"""

    def __init__(self, size: int = 94, parent: Optional[QWidget] = None):
        super().__init__(parent)
        self._size = size
        self.setFixedSize(size, size)
        self._remaining = 0
        self._total = 0
        self._label = "就绪"
        self._mode = "idle"
        self._angle = 0.0

        self._timer = QTimer(self)
        self._timer.timeout.connect(self._tick)
        self._timer.start(45)

    def _tick(self) -> None:
        if not self.isVisible():
            return
        self._angle = (self._angle + (4.5 if self._mode != "idle" else 1.8)) % 360.0
        self.update()

    def set_countdown(self, label: str, remaining: int, total: int) -> None:
        self._label = label
        self._remaining = max(0, remaining)
        self._total = max(0, total)
        if "静泡" in label:
            self._mode = "steep"
        elif "取水" in label:
            self._mode = "water"
        else:
            self._mode = "busy"
        self.update()

    def set_standby(self, text: str = "就绪", busy: bool = False) -> None:
        self._label = text
        self._remaining = 0
        self._total = 0
        self._mode = "busy" if busy else "idle"
        self.update()

    def paintEvent(self, event) -> None:
        p = QPainter(self)
        p.setRenderHint(QPainter.Antialiasing, True)
        s = float(min(self.width(), self.height()))
        cx, cy = self.width() * 0.5, self.height() * 0.5
        r_tick = s * 0.47
        r_mid = s * 0.40
        r_in = s * 0.31

        accent = QColor(
            ROLE_A_HEX if self._mode == "steep" else (ROLE_B_HEX if self._mode == "water" else ROLE_C_HEX)
        )

        # 核心径向等离子光晕
        core = QRadialGradient(cx, cy, s * 0.46)
        cc = QColor(accent)
        cc.setAlpha(46 if self._mode != "idle" else 24)
        core.setColorAt(0.0, cc)
        core.setColorAt(1.0, QColor(0, 0, 0, 0))
        p.setBrush(core)
        p.setPen(Qt.NoPen)
        p.drawEllipse(QPointF(cx, cy), s * 0.46, s * 0.46)

        # 外圈 48 激光刻度
        for i in range(48):
            deg = i * 7.5 + self._angle * 0.25
            rad = math.radians(deg)
            inner = r_tick - (4.5 if i % 4 == 0 else 2.2)
            c = QColor(accent)
            c.setAlpha(180 if i % 4 == 0 else 50)
            p.setPen(QPen(c, 1.3 if i % 4 == 0 else 0.9))
            p.drawLine(
                QPointF(cx + inner * math.cos(rad), cy + inner * math.sin(rad)),
                QPointF(cx + r_tick * math.cos(rad), cy + r_tick * math.sin(rad)),
            )

        # 反向旋转分段陀螺内环
        in_rect = QRectF(cx - r_in, cy - r_in, r_in * 2.0, r_in * 2.0)
        c_in = QColor(accent)
        c_in.setAlpha(135)
        p.setBrush(Qt.NoBrush)
        p.setPen(QPen(c_in, 1.8, Qt.SolidLine, Qt.FlatCap))
        for k in range(3):
            a0 = int((self._angle * 1.6 + k * 120.0) * 16.0)
            p.drawArc(in_rect, a0, 58 * 16)

        # 主能量进度弧
        mid_rect = QRectF(cx - r_mid, cy - r_mid, r_mid * 2.0, r_mid * 2.0)
        p.setPen(QPen(QColor("#11233F"), 5.5, Qt.SolidLine, Qt.RoundCap))
        p.drawArc(mid_rect, 0, 360 * 16)

        if self._total > 0:
            ratio = max(0.0, min(1.0, self._remaining / float(self._total)))
            span = int(round(-ratio * 360.0 * 16.0))
            glow = QColor(accent)
            glow.setAlpha(88)
            p.setPen(QPen(glow, 10.5, Qt.SolidLine, Qt.RoundCap))
            p.drawArc(mid_rect, 90 * 16, span)
            p.setPen(QPen(accent, 4.6, Qt.SolidLine, Qt.RoundCap))
            p.drawArc(mid_rect, 90 * 16, span)
            # 弧端高能火花粒子
            tip_ang = math.radians(90.0 - ratio * 360.0)
            tx = cx + r_mid * math.cos(tip_ang)
            ty = cy - r_mid * math.sin(tip_ang)
            p.setBrush(QColor("#ffffff"))
            p.setPen(Qt.NoPen)
            p.drawEllipse(QPointF(tx, ty), 3.6, 3.6)
        else:
            start_a = int(round((90.0 - self._angle * 1.4) * 16.0))
            span_a = -110 * 16 if self._mode == "busy" else -65 * 16
            glow = QColor(accent)
            glow.setAlpha(75)
            p.setPen(QPen(glow, 9.0, Qt.SolidLine, Qt.RoundCap))
            p.drawArc(mid_rect, start_a, span_a)
            p.setPen(QPen(accent, 4.0, Qt.SolidLine, Qt.RoundCap))
            p.drawArc(mid_rect, start_a, span_a)

        # 中央高清发光数字
        if self._total > 0:
            mins, secs = divmod(self._remaining, 60)
            main_txt = f"{mins:02d}:{secs:02d}"
            sub_txt = "静泡" if self._mode == "steep" else "取水"
            p.setFont(QFont("Consolas", max(11, int(s * 0.165)), QFont.Black))
            p.setPen(QColor("#ffffff"))
            p.drawText(QRectF(0, cy - s * 0.17, self.width(), s * 0.22), Qt.AlignCenter, main_txt)
            p.setFont(QFont("Microsoft YaHei", max(7, int(s * 0.10)), QFont.Bold))
            p.setPen(accent)
            p.drawText(QRectF(0, cy + s * 0.06, self.width(), s * 0.16), Qt.AlignCenter, sub_txt)
        else:
            short = self._label if len(self._label) <= 4 else self._label[:4]
            p.setFont(QFont("Microsoft YaHei", max(8, int(s * 0.125)), QFont.Black))
            p.setPen(accent)
            p.drawText(QRectF(4, cy - s * 0.11, self.width() - 8, s * 0.22), Qt.AlignCenter, short)
        p.end()


class HoloImageLabel(QLabel):
    """带全息激光扫描线与靶心准星的定格茶图展示框（角色 B 视觉冲击亮点）。"""

    def __init__(self, placeholder: str, accent: str = ROLE_B_HEX, parent: Optional[QWidget] = None):
        super().__init__(placeholder, parent)
        self._accent = QColor(accent)
        self._scan_y = 0.0
        self.setAlignment(Qt.AlignCenter)
        self.setStyleSheet("background:#020612; color:#475569; border:1px solid #172d50; border-radius:6px;")
        self._timer = QTimer(self)
        self._timer.timeout.connect(self._tick)
        self._timer.start(55)

    def _tick(self) -> None:
        if not self.isVisible():
            return
        self._scan_y = (self._scan_y + 0.022) % 1.0
        self.update()

    def paintEvent(self, event) -> None:
        super().paintEvent(event)
        p = QPainter(self)
        p.setRenderHint(QPainter.Antialiasing, True)
        w, h = float(self.width()), float(self.height())

        # 全息激光扫过线（有图片时尤其炫酷）
        sy = self._scan_y * h
        grad = QLinearGradient(0, sy - 16, 0, sy + 2)
        c0 = QColor(self._accent)
        c0.setAlpha(0)
        c1 = QColor(self._accent)
        c1.setAlpha(72 if (self.pixmap() and not self.pixmap().isNull()) else 32)
        grad.setColorAt(0.0, c0)
        grad.setColorAt(1.0, c1)
        p.fillRect(QRectF(2, max(2.0, sy - 16), w - 4, 18), grad)
        p.setPen(QPen(QColor(self._accent.red(), self._accent.green(), self._accent.blue(), 170), 1.4))
        p.drawLine(QPointF(4, sy), QPointF(w - 4, sy))

        # 四角微型瞄准准星
        cl = 10.0
        p.setPen(QPen(QColor(self._accent.red(), self._accent.green(), self._accent.blue(), 210), 1.8))
        p.drawLine(QPointF(5, 5 + cl), QPointF(5, 5))
        p.drawLine(QPointF(5, 5), QPointF(5 + cl, 5))
        p.drawLine(QPointF(w - 5 - cl, 5), QPointF(w - 5, 5))
        p.drawLine(QPointF(w - 5, 5), QPointF(w - 5, 5 + cl))
        p.drawLine(QPointF(5, h - 5 - cl), QPointF(5, h - 5))
        p.drawLine(QPointF(5, h - 5), QPointF(5 + cl, h - 5))
        p.drawLine(QPointF(w - 5 - cl, h - 5), QPointF(w - 5, h - 5))
        p.drawLine(QPointF(w - 5, h - 5), QPointF(w - 5, h - 5 - cl))
        p.end()


class HudCameraBox(QFrame):
    """单路斜切 HUD 监控窗：通道编号 + 在线呼吸灯 + 可选扫码高亮锁框。"""

    def __init__(
        self,
        channel_tag: str,
        title: str,
        accent: str = ROLE_B_HEX,
        show_qr_badge: bool = False,
        parent: Optional[QWidget] = None,
    ):
        super().__init__(parent)
        self._accent = QColor(accent)
        self._online = False
        self.setStyleSheet("background: transparent; border: none;")

        bl = QVBoxLayout(self)
        bl.setContentsMargins(6, 5, 6, 6)
        bl.setSpacing(3)

        bh = QHBoxLayout()
        bh.setSpacing(5)
        self.lbl_dot = QLabel("●")
        self.lbl_dot.setStyleSheet("color:#64748b; font-size:9px; border:none; background:transparent;")

        self.lbl_ch = QLabel(channel_tag)
        self.lbl_ch.setStyleSheet(
            f"background:rgba({self._accent.red()},{self._accent.green()},{self._accent.blue()},42); "
            f"color:{accent}; border:1px solid rgba({self._accent.red()},{self._accent.green()},{self._accent.blue()},135); "
            "border-radius:3px; padding:0px 5px; font-family:Consolas; font-size:9px; font-weight:800;"
        )

        self.lbl_title = QLabel(title)
        self.lbl_title.setStyleSheet("color:#e2e8f0; font-size:10px; font-weight:700; border:none; background:transparent;")

        bh.addWidget(self.lbl_dot)
        bh.addWidget(self.lbl_ch)
        bh.addWidget(self.lbl_title)
        bh.addStretch()

        self.lbl_qr_badge: Optional[QLabel] = None
        if show_qr_badge:
            self.lbl_qr_badge = QLabel("QR SCAN")
            self.lbl_qr_badge.setStyleSheet(
                "background:rgba(0,255,157,34); color:#00ff9d; border:1px solid #00ff9d; "
                "border-radius:3px; padding:0px 5px; font-size:9px; font-weight:800;"
            )
            bh.addWidget(self.lbl_qr_badge)

        self.img_label = QLabel("等待视频流...")
        self.img_label.setAlignment(Qt.AlignCenter)
        self.img_label.setMinimumSize(140, 82)
        self.img_label.setStyleSheet("background:#020612; color:#475569; border-radius:4px; border:none;")

        bl.addLayout(bh)
        bl.addWidget(self.img_label, 1)

    def set_online(self, online: bool) -> None:
        if self._online == online:
            return
        self._online = online
        col = ROLE_C_HEX if online else ROLE_A_HEX
        self.lbl_dot.setStyleSheet(f"color:{col}; font-size:9px; border:none; background:transparent;")
        self.update()

    def paintEvent(self, event) -> None:
        p = QPainter(self)
        p.setRenderHint(QPainter.Antialiasing, True)
        rect = QRectF(1.0, 1.0, self.width() - 2.0, self.height() - 2.0)
        path = _chamfer_path(rect, cut=8.0)

        p.fillPath(path, QColor(5, 12, 26, 238))
        bc = QColor(self._accent)
        bc.setAlpha(130 if self._online else 50)
        p.setPen(QPen(bc, 1.1))
        p.drawPath(path)

        cl = 9.0
        cc = QColor(self._accent)
        cc.setAlpha(240 if self._online else 90)
        p.setPen(QPen(cc, 1.8))
        x1, y1, x2, y2 = rect.left() + 1.5, rect.top() + 1.5, rect.right() - 1.5, rect.bottom() - 1.5
        p.drawLine(QPointF(x1, y1 + cl), QPointF(x1, y1 + 6))
        p.drawLine(QPointF(x1 + 6, y1), QPointF(x1 + cl, y1))
        p.drawLine(QPointF(x2 - cl, y2), QPointF(x2 - 6, y2))
        p.drawLine(QPointF(x2, y2 - 6), QPointF(x2, y2 - cl))
        p.end()


class FragmentMeterWidget(QWidget):
    """干茶形态与碎片占比高对比能量仪。"""

    def __init__(self, parent: Optional[QWidget] = None):
        super().__init__(parent)
        self.setFixedHeight(60)
        self._has_data = False
        self._frag_pct = 0.0
        self._ref_frag_pct: Optional[float] = None
        self._threshold_pct = 2.0
        self._particles = 0
        self._roundness = 0.0
        self._clean_txt = "--"

    def set_metrics(
        self,
        has_data: bool,
        frag_pct: float = 0.0,
        particles: int = 0,
        roundness: float = 0.0,
        clean_txt: str = "--",
        ref_frag_pct: Optional[float] = None,
        threshold_pct: float = 2.0,
    ) -> None:
        self._has_data = has_data
        self._frag_pct = frag_pct
        self._particles = particles
        self._roundness = roundness
        self._clean_txt = clean_txt
        self._ref_frag_pct = ref_frag_pct
        self._threshold_pct = max(0.5, threshold_pct)
        self.update()

    def paintEvent(self, event) -> None:
        p = QPainter(self)
        p.setRenderHint(QPainter.Antialiasing, True)
        rect = QRectF(1.0, 1.0, self.width() - 2.0, self.height() - 2.0)
        path = _chamfer_path(rect, cut=7.0)
        p.fillPath(path, QColor(4, 11, 24, 235))
        p.setPen(QPen(QColor(255, 174, 0, 85), 1.0))
        p.drawPath(path)

        p.setFont(QFont("Microsoft YaHei", 8, QFont.Bold))
        if not self._has_data:
            p.setPen(QColor("#64748b"))
            p.drawText(rect, Qt.AlignCenter, "颗粒数：--  |  疑似碎片：--  |  圆整度：--")
            p.end()
            return

        diff_txt = ""
        over_thresh = False
        if self._ref_frag_pct is not None:
            diff = self._frag_pct - self._ref_frag_pct
            diff_txt = f" ({diff:+.2f}%)"
            over_thresh = abs(diff) > self._threshold_pct

        top_rect = QRectF(10, 5, self.width() - 20, 20)
        p.setPen(QColor("#e2e8f0"))
        p.drawText(top_rect, Qt.AlignVCenter | Qt.AlignLeft, f"颗粒 {self._particles} | 圆整 {self._roundness:.2f} | 净度 {self._clean_txt}")
        p.setPen(QColor(ACCENT_DANGER) if over_thresh else QColor(ROLE_C_HEX))
        p.drawText(top_rect, Qt.AlignVCenter | Qt.AlignRight, f"碎片 {self._frag_pct:.2f}%{diff_txt}")

        bx, by, bw, bh = 10.0, 34.0, self.width() - 20.0, 14.0
        p.setBrush(QColor("#0C1A32"))
        p.setPen(Qt.NoPen)
        p.drawRoundedRect(QRectF(bx, by, bw, bh), 4, 4)

        max_scale = max(25.0, self._frag_pct * 1.4)
        fill_w = max(8.0, bw * min(1.0, self._frag_pct / max_scale))
        grad = QLinearGradient(bx, by, bx + bw, by)
        grad.setColorAt(0.0, QColor(ROLE_C_HEX))
        grad.setColorAt(0.55, QColor(ROLE_A_HEX))
        grad.setColorAt(1.0, QColor(ACCENT_DANGER))
        p.setBrush(grad)
        p.drawRoundedRect(QRectF(bx, by, fill_w, bh), 4, 4)

        if self._ref_frag_pct is not None:
            rx = bx + bw * min(1.0, self._ref_frag_pct / max_scale)
            p.setPen(QPen(QColor("#ffffff"), 2.0))
            p.drawLine(QPointF(rx, by - 3), QPointF(rx, by + bh + 3))
        p.end()


class LabColorGaugeWidget(QWidget):
    """真实茶汤色卡对比（参照样 R vs 当前样）+ ΔE*ab 阈值光谱尺。"""

    def __init__(self, parent: Optional[QWidget] = None):
        super().__init__(parent)
        self.setFixedHeight(60)
        self._has_data = False
        self._lab: Tuple[float, float, float] = (0.0, 0.0, 0.0)
        self._ref_lab: Optional[Tuple[float, float, float]] = None
        self._delta_e: Optional[float] = None
        self._threshold = 3.0
        self._shift_desc = "--"

    def set_metrics(
        self,
        has_data: bool,
        lab: Tuple[float, float, float] = (0.0, 0.0, 0.0),
        delta_e: Optional[float] = None,
        shift_desc: str = "--",
        ref_lab: Optional[Tuple[float, float, float]] = None,
        threshold: float = 3.0,
    ) -> None:
        self._has_data = has_data
        self._lab = lab
        self._delta_e = delta_e
        self._shift_desc = shift_desc
        self._ref_lab = ref_lab
        self._threshold = max(0.5, threshold)
        self.update()

    def paintEvent(self, event) -> None:
        p = QPainter(self)
        p.setRenderHint(QPainter.Antialiasing, True)
        rect = QRectF(1.0, 1.0, self.width() - 2.0, self.height() - 2.0)
        path = _chamfer_path(rect, cut=7.0)
        p.fillPath(path, QColor(4, 11, 24, 235))
        p.setPen(QPen(QColor(0, 240, 255, 85), 1.0))
        p.drawPath(path)

        if not self._has_data:
            p.setFont(QFont("Microsoft YaHei", 8, QFont.Bold))
            p.setPen(QColor("#64748b"))
            p.drawText(rect, Qt.AlignCenter, "茶汤真实色卡：待拍摄  |  CIE Lab：--  |  ΔE*ab：--")
            p.end()
            return

        sw_x, sw_y, sw_w, sw_h = 8.0, 8.0, 44.0, 44.0
        cur_col = cie_lab_to_qcolor(*self._lab)
        ref_col = cie_lab_to_qcolor(*self._ref_lab) if self._ref_lab else cur_col

        r_box = QRectF(sw_x, sw_y, sw_w, sw_h)
        p.setBrush(ref_col)
        p.setPen(QPen(QColor(ROLE_A_HEX), 1.4))
        p.drawRoundedRect(r_box, 5, 5)
        p.setFont(QFont("Microsoft YaHei", 7, QFont.Bold))
        p.setPen(QColor("#030812") if ref_col.lightness() > 120 else QColor("#f8fafc"))
        p.drawText(r_box, Qt.AlignCenter, "R基准")

        c_box = QRectF(sw_x + sw_w + 5.0, sw_y, sw_w, sw_h)
        p.setBrush(cur_col)
        p.setPen(QPen(QColor(ROLE_B_HEX), 1.8))
        p.drawRoundedRect(c_box, 5, 5)
        p.setPen(QColor("#030812") if cur_col.lightness() > 120 else QColor("#f8fafc"))
        p.drawText(c_box, Qt.AlignCenter, "当前样")

        rx = c_box.right() + 10.0
        rw = self.width() - rx - 10.0
        p.setFont(QFont("Microsoft YaHei", 8, QFont.Bold))
        p.setPen(QColor("#e2e8f0"))
        l_v, a_v, b_v = self._lab
        p.drawText(QRectF(rx, 5, rw, 20), Qt.AlignVCenter | Qt.AlignLeft, f"Lab({l_v:.1f},{a_v:.1f},{b_v:.1f}) {self._shift_desc}")

        de_val = self._delta_e
        over = de_val is not None and de_val > self._threshold
        de_txt = f"ΔE {de_val:.2f}" if de_val is not None else "基准"
        p.setPen(QColor(ACCENT_DANGER) if over else QColor(ROLE_B_HEX))
        p.drawText(QRectF(rx, 5, rw, 20), Qt.AlignVCenter | Qt.AlignRight, de_txt)

        by, bh = 34.0, 14.0
        scale_max = max(self._threshold * 2.2, (de_val or 0.0) * 1.25, 6.0)
        grad = QLinearGradient(rx, by, rx + rw, by)
        grad.setColorAt(0.0, QColor(ROLE_C_HEX))
        grad.setColorAt(min(0.85, self._threshold / scale_max), QColor(ROLE_A_HEX))
        grad.setColorAt(1.0, QColor(ACCENT_DANGER))
        p.setBrush(grad)
        p.setPen(Qt.NoPen)
        p.drawRoundedRect(QRectF(rx, by, rw, bh), 4, 4)

        tx = rx + rw * min(0.95, self._threshold / scale_max)
        p.setPen(QPen(QColor("#ffffff"), 1.6, Qt.DashLine))
        p.drawLine(QPointF(tx, by - 3), QPointF(tx, by + bh + 3))

        if de_val is not None:
            nx = rx + rw * min(0.98, max(0.02, de_val / scale_max))
            p.setBrush(QColor("#ffffff"))
            p.setPen(QPen(QColor("#030812"), 1.6))
            p.drawEllipse(QPointF(nx, by + bh * 0.5), 6.5, 6.5)
        p.end()


class ArmTelemetryWidget(QWidget):
    """机械臂 6/7 轴实时双向能量遥测仪（角色 C 专属）。"""

    def __init__(self, parent: Optional[QWidget] = None):
        super().__init__(parent)
        self._joints: List[float] = []
        self._dof = 6
        self._connected = False
        self._drag = False
        self._arm_name = "RM65"
        self.setMinimumHeight(92)
        self.setMaximumHeight(110)

    def update_telemetry(self, arm_name: str, dof: int, connected: bool, joints: List[float], drag: bool) -> None:
        self._arm_name = arm_name
        self._dof = dof
        self._connected = connected
        self._joints = list(joints) if connected else []
        self._drag = drag
        self.update()

    def paintEvent(self, event) -> None:
        p = QPainter(self)
        p.setRenderHint(QPainter.Antialiasing, True)
        rect = QRectF(1.0, 1.0, self.width() - 2.0, self.height() - 2.0)
        path = _chamfer_path(rect, cut=8.0)
        p.fillPath(path, QColor(4, 10, 22, 242))
        border = QColor(ROLE_A_HEX if self._drag else (ROLE_C_HEX if self._connected else "#2B4368"))
        p.setPen(QPen(border, 1.3))
        p.drawPath(path)

        p.setFont(QFont("Consolas", 8, QFont.Bold))
        stat = "DRAG TEACH ACTIVE" if self._drag else ("TELEMETRY ONLINE" if self._connected else "OFFLINE")
        p.setPen(QColor(ROLE_C_HEX if self._connected else "#64748b"))
        p.drawText(QRectF(10, 4, self.width() - 20, 16), Qt.AlignVCenter | Qt.AlignLeft, f"◈ {self._arm_name} // {self._dof}-DOF")
        p.setPen(QColor(ROLE_A_HEX if self._drag else (ROLE_C_HEX if self._connected else ACCENT_DANGER)))
        p.drawText(QRectF(10, 4, self.width() - 20, 16), Qt.AlignVCenter | Qt.AlignRight, stat)

        cols = 2
        rows = (self._dof + 1) // 2
        top_y = 22.0
        row_h = (self.height() - top_y - 6.0) / max(1, rows)
        col_w = (self.width() - 24.0) / cols

        for idx in range(self._dof):
            c = idx % cols
            r = idx // cols
            x = 10.0 + c * (col_w + 6.0)
            y = top_y + r * row_h

            val = self._joints[idx] if idx < len(self._joints) else 0.0
            p.setFont(QFont("Consolas", 8, QFont.Bold))
            p.setPen(QColor("#94a3b8"))
            p.drawText(QRectF(x, y, 22, row_h), Qt.AlignVCenter | Qt.AlignLeft, f"J{idx + 1}")

            bar_x = x + 22.0
            bar_w = max(34.0, col_w - 82.0)
            bar_y = y + (row_h - 7.0) * 0.5
            p.setBrush(QColor("#0E1D36"))
            p.setPen(Qt.NoPen)
            p.drawRoundedRect(QRectF(bar_x, bar_y, bar_w, 7.0), 3.0, 3.0)

            mid_x = bar_x + bar_w * 0.5
            p.setPen(QPen(QColor("#334155"), 1.0))
            p.drawLine(QPointF(mid_x, bar_y - 1), QPointF(mid_x, bar_y + 8))

            if self._connected and idx < len(self._joints):
                norm = max(-1.0, min(1.0, val / 180.0))
                fw = abs(norm) * (bar_w * 0.5)
                fx = mid_x if norm >= 0 else mid_x - fw
                bar_col = QColor(ROLE_A_HEX if self._drag else ROLE_C_HEX)
                p.setBrush(bar_col)
                p.setPen(Qt.NoPen)
                p.drawRoundedRect(QRectF(fx, bar_y, max(2.0, fw), 7.0), 3.0, 3.0)

            p.setPen(QColor("#e2e8f0") if self._connected else QColor("#475569"))
            val_txt = f"{val:+6.1f}°" if (self._connected and idx < len(self._joints)) else "   --  "
            p.drawText(QRectF(bar_x + bar_w + 4.0, y, 52.0, row_h), Qt.AlignVCenter | Qt.AlignRight, val_txt)
        p.end()
