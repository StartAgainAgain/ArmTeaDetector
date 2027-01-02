"""旗舰级智慧屏指挥大屏（3D双臂数字孪生 × 八维审评全息雷达 × 三环JARVIS反应堆 × 激光扫描茶图 × 神经频谱AI终端）。"""

from __future__ import annotations

from typing import Dict, List, Optional
from qtpy.QtCore import Qt, QTimer
from qtpy.QtGui import QColor
from qtpy.QtWidgets import (
    QDialog,
    QFrame,
    QGridLayout,
    QHBoxLayout,
    QHeaderView,
    QLabel,
    QMainWindow,
    QPushButton,
    QScrollArea,
    QTableWidget,
    QTableWidgetItem,
    QTextEdit,
    QVBoxLayout,
    QWidget,
)

from tea_review_robot.config.models import ArmId, CameraRole, TeaSampleRecord
from tea_review_robot.ui.hud_widgets import (
    ACCENT_DANGER,
    ROLE_A_HEX,
    ROLE_B_HEX,
    ROLE_C_HEX,
    CircularCountdownWidget,
    CyberHeaderBanner,
    DualArmDigitalTwinWidget,
    FragmentMeterWidget,
    HoloImageLabel,
    HudCameraBox,
    HudCard,
    HudGridBackdrop,
    LabColorGaugeWidget,
    NeonFlowStepper,
    NeuralWaveWidget,
    RoleRelayBar,
    TeaRadarChartWidget,
)
from tea_review_robot.ui.manual_review_dialog import ManualReviewDialog
from tea_review_robot.ui.styles import DISPLAY_UI_STYLE, bgr_to_qpixmap, load_image_to_qpixmap
from tea_review_robot.vision.barcode_scanner import BarcodeScanner
from tea_review_robot.vision.camera_manager import CameraManager
from tea_review_robot.vision.water_flow_detector import draw_water_ar_on_pixmap
from tea_review_robot.vision.yolo_detector import draw_yolo_ar_on_pixmap
from tea_review_robot.workflow.controller import WorkflowController, WorkflowStage


def _compute_radar_scores(
    rec: Optional[TeaSampleRecord],
    ref_rec: Optional[TeaSampleRecord],
) -> Optional[List[float]]:
    """将茶样的真实视觉与感官记录映射为 8 维归一化雷达分值 [形状, 色泽, 整碎, 净度, 汤色, 叶底, 香气, 滋味]。"""
    if rec is None or (rec.dry_features is None and rec.soup_features is None):
        return None
    df = rec.dry_features
    sf = rec.soup_features

    # 1. 形状 (圆整度)
    s_shape = min(1.0, max(0.30, (df.avg_roundness * 1.12))) if df else 0.75
    # 2. 色泽 (基于干茶 L* 与墨绿倾向)
    if df and df.mean_lab:
        s_color = min(1.0, max(0.45, 0.92 - abs(df.mean_lab[0] - 38.0) * 0.008))
    else:
        s_color = 0.78
    # 3. 整碎 (碎片越少分越高)
    if df:
        s_frag = min(1.0, max(0.25, 1.0 - df.fragment_ratio_pct / 22.0))
    else:
        s_frag = 0.78
    # 4. 净度
    s_clean = min(1.0, max(0.40, df.cleanliness_pct / 100.0)) if df else 0.85
    # 5. 汤色 (参照样 R 基准 0.94；盲样按 ΔE*ab 衰减)
    if sf:
        if sf.delta_e is None:
            s_soup = 0.94
        else:
            s_soup = min(1.0, max(0.25, 0.96 - sf.delta_e * 0.065))
    else:
        s_soup = 0.72
    # 6. 叶底
    s_leaf = min(0.95, max(0.55, 0.78 + (sf.leaf_ratio_pct * 0.005))) if sf else 0.72
    # 7/8. 香气与滋味（人工复核通过则高亮提升，否则保持参考基线）
    if rec.manual_reviewed:
        bonus = 0.92 if rec.manual_disposition in ("人工确认通过", "参照基准", "") else 0.62
        s_aroma = bonus if rec.manual_aroma else 0.82
        s_taste = bonus if rec.manual_taste else 0.82
    else:
        s_aroma = 0.84 if rec.is_reference else 0.76
        s_taste = 0.84 if rec.is_reference else 0.76

    return [s_shape, s_color, s_frag, s_clean, s_soup, s_leaf, s_aroma, s_taste]


class SampleGalleryDialog(QDialog):
    """本轮全部茶样同屏多图对照窗口（原茶 + 成品1 + 成品2 并排对比 · 斜切装甲 HUD 风格）。"""

    def __init__(self, controller: WorkflowController, parent: Optional[QWidget] = None):
        super().__init__(parent)
        self.controller = controller
        self.setWindowTitle(f"第 {controller.round_no} 轮 — 全部茶样同屏多图对照")
        self.resize(1380, 840)
        self.setStyleSheet(
            "QDialog { background-color:#030711; color:#f8fafc; font-family:'Microsoft YaHei', sans-serif; }"
            "QPushButton { background-color:#0d203d; color:#00f0ff; border:1px solid #00f0ff; "
            "border-radius:6px; padding:6px 14px; font-weight:800; }"
            "QPushButton:hover { background-color:#153666; color:#ffffff; }"
        )
        root = QVBoxLayout(self)
        root.setContentsMargins(16, 14, 16, 14)
        root.setSpacing(10)

        hdr = QHBoxLayout()
        self.lbl_title = QLabel()
        self.lbl_title.setStyleSheet("font-size:18px; font-weight:900; color:#00ff9d; letter-spacing:1px;")
        btn_refresh = QPushButton("↻ 刷新图像")
        btn_refresh.clicked.connect(self._populate)
        btn_close = QPushButton("关闭")
        btn_close.clicked.connect(self.accept)
        hdr.addWidget(self.lbl_title)
        hdr.addStretch()
        hdr.addWidget(btn_refresh)
        hdr.addWidget(btn_close)
        root.addLayout(hdr)

        self.scroll = QScrollArea()
        self.scroll.setWidgetResizable(True)
        self.scroll.setFrameShape(QFrame.NoFrame)
        self.scroll.setStyleSheet("background:transparent; border:none;")
        self.scroll.viewport().setStyleSheet("background:transparent;")
        root.addWidget(self.scroll, 1)

        self._populate()

    def _populate(self) -> None:
        recs = list(self.controller.records.values())
        self.lbl_title.setText(f"◈ 第 {self.controller.round_no} 轮 · 全部茶样全息多图对照（共 {len(recs)} 份）")

        container = QWidget()
        container.setStyleSheet("background:transparent;")
        vl = QVBoxLayout(container)
        vl.setContentsMargins(2, 2, 6, 2)
        vl.setSpacing(12)

        for r in recs:
            card = HudCard(accent=ROLE_A_HEX if r.is_reference else ROLE_B_HEX, corner_len=12, animated_chase=False)
            hl = QHBoxLayout(card)
            hl.setContentsMargins(16, 12, 16, 12)
            hl.setSpacing(12)

            info = QWidget()
            info.setFixedWidth(215)
            info.setStyleSheet("background:transparent;")
            il = QVBoxLayout(info)
            il.setContentsMargins(0, 0, 0, 0)
            il.setSpacing(8)

            badge_bg = "rgba(255,174,0,48)" if r.is_reference else "rgba(0,240,255,36)"
            badge_bd = ROLE_A_HEX if r.is_reference else ROLE_B_HEX
            tag = "参照样" if r.is_reference else "盲样"
            lbl_id = QLabel(f"{r.sample_id} · {r.label} ({tag})")
            lbl_id.setWordWrap(True)
            lbl_id.setStyleSheet(
                f"background:{badge_bg}; color:#f8fafc; border:1px solid {badge_bd}; "
                "padding:6px 8px; border-radius:6px; font-size:14px; font-weight:800;"
            )
            frag_s = f"{r.dry_features.fragment_ratio_pct:.2f}%" if r.dry_features else "--"
            de_s = (
                "基准"
                if (r.soup_features and r.soup_features.delta_e is None)
                else (f"{r.soup_features.delta_e:.2f}" if r.soup_features else "--")
            )
            steep_s = f"{r.steep_actual_s:.0f}s" if r.steep_actual_s > 0 else "--"
            disp_s = r.manual_disposition or (r.ai_review.disposition if r.ai_review else "待审评")
            rev_s = "已评审" if r.manual_reviewed else "待评审"
            lbl_meta = QLabel(
                f"状态：{r.status}\n"
                f"静泡：{steep_s}\n"
                f"碎片占比：{frag_s}\n"
                f"汤色 ΔE*ab：{de_s}\n"
                f"处置建议：{disp_s}\n"
                f"人工复核：{rev_s}"
            )
            lbl_meta.setWordWrap(True)
            lbl_meta.setStyleSheet("color:#cbd5e1; font-size:12px; line-height:1.55;")
            il.addWidget(lbl_id)
            il.addWidget(lbl_meta)
            il.addStretch()
            hl.addWidget(info)

            raw_path = (
                r.dry_features.annotated_image_path
                if r.dry_features and r.dry_features.annotated_image_path
                else r.raw_image_path
            )
            brew1_path = (
                r.soup_features.annotated_image_path
                if r.soup_features and r.soup_features.annotated_image_path
                else r.brew_image_path
            )
            brew2_path = r.brew2_image_path

            for title, path in (
                ("● 原茶定格（形态标注）", raw_path),
                ("● 成品 1（主视角 · 色差标注）", brew1_path),
                ("● 成品 2（副视角定格）", brew2_path),
            ):
                box = QFrame()
                box.setStyleSheet("background:#040b18; border:1px solid #1b345c; border-radius:8px;")
                bl = QVBoxLayout(box)
                bl.setContentsMargins(6, 5, 6, 6)
                bl.setSpacing(4)
                lt = QLabel(title)
                lt.setStyleSheet("color:#00f0ff; font-size:11px; font-weight:700; border:none;")
                img = QLabel("未拍摄")
                img.setAlignment(Qt.AlignCenter)
                img.setFixedSize(330, 215)
                img.setStyleSheet("background:#020612; color:#475569; border-radius:6px; border:none;")
                if path:
                    pix = load_image_to_qpixmap(path, 324, 209)
                    if not pix.isNull():
                        img.setPixmap(pix)
                bl.addWidget(lt)
                bl.addWidget(img, 0, Qt.AlignCenter)
                hl.addWidget(box, 1)

            vl.addWidget(card)

        vl.addStretch()
        self.scroll.setWidget(container)


class DisplayWindow(QMainWindow):
    """三翼旗舰指挥大屏：左翼(角色C 3D双臂数字孪生+6路监控) · 中翼(角色B 全息激光茶图+神经AI) · 右翼(角色B/A 八维雷达+JARVIS反应堆+对照终审)。"""

    MACRO_STEPS = [
        "1. 原茶拍摄与分析",
        "2. 臂1 识码与投茶",
        "3. 臂2 注水与静泡",
        "4. 成品茶汤拍摄",
        "5. AI 智能审评",
    ]

    def __init__(
        self,
        controller: WorkflowController,
        cam_mgr: CameraManager,
        scanner: Optional[BarcodeScanner] = None,
    ):
        super().__init__()
        self.controller = controller
        self.cam_mgr = cam_mgr
        self.scanner = scanner or BarcodeScanner()
        self._last_wrist_code: str = ""
        self._live_labels: Dict[CameraRole, QLabel] = {}
        self._cam_boxes: Dict[CameraRole, HudCameraBox] = {}
        self._view_sample_id: Optional[str] = None
        self._compare_row_sids: List[str] = []
        self._ar_scan_phase: float = 0.0

        self.setWindowTitle("珠茶智能辅助审评机器人 — 具身智能指挥大屏")
        self.resize(1600, 920)
        self.setStyleSheet(DISPLAY_UI_STYLE)

        self._build_ui()
        self._connect_signals()

        self._live_timer = QTimer(self)
        self._live_timer.timeout.connect(self._refresh_live_view)
        self._live_timer.start(100)

        self._refresh_all_data()
        self._on_stage_changed(self.controller.stage.value, self.controller.stage.display_name)

    def _build_ui(self) -> None:
        central = HudGridBackdrop()
        self.setCentralWidget(central)
        root = QVBoxLayout(central)
        root.setContentsMargins(12, 8, 12, 10)
        root.setSpacing(8)

        # ---- 1. 旗舰梯形流光顶冠 + 右翼控制浮标 ----
        top_wrap = QWidget()
        top_wrap.setFixedHeight(74)
        top_l = QGridLayout(top_wrap)
        top_l.setContentsMargins(0, 0, 0, 0)
        self.banner = CyberHeaderBanner(
            title="珠茶智能辅助审评机器人 · 具身智能指挥中枢",
            subtitle="浙江省职业院校技能大赛 · 高职组人工智能赛道   |   GB/T 23776-2018   |   三人分工协同实景演示",
        )
        top_l.addWidget(self.banner, 0, 0)

        # 右翼悬浮状态徽章与全屏键
        right_overlay = QHBoxLayout()
        right_overlay.setContentsMargins(0, 14, 18, 16)
        right_overlay.setSpacing(8)
        right_overlay.addStretch()

        self.lbl_sample_badge = QLabel("第 1 轮 · 当前样：R")
        self.lbl_sample_badge.setStyleSheet(
            "background:rgba(0,255,157,30); color:#00ff9d; border:1px solid #00ff9d; "
            "border-radius:6px; padding:4px 12px; font-size:13px; font-weight:800;"
        )
        self.lbl_countdown = QLabel("就绪")
        self.lbl_countdown.setVisible(False)

        btn_fs = QPushButton("⛶ F11")
        btn_fs.setObjectName("subtleBtn")
        btn_fs.setToolTip("切换全屏展示（快捷键 F11）")
        btn_fs.clicked.connect(self._toggle_fullscreen)

        right_overlay.addWidget(self.lbl_sample_badge)
        right_overlay.addWidget(btn_fs)
        top_l.addLayout(right_overlay, 0, 0)
        root.addWidget(top_wrap)

        # ---- 2. 三角色等离子接力舱 + 5 段发光步骤链路 ----
        self.role_relay_bar = RoleRelayBar(compact=False)
        root.addWidget(self.role_relay_bar)

        self.flow_stepper = NeonFlowStepper()
        root.addWidget(self.flow_stepper)

        # ---- 3. 三翼科幻指挥主舱（左翼角色C孪生+6路监控 | 中翼角色B激光茶图+神经AI | 右翼八维雷达+反应堆+角色A终审）----
        wings = QHBoxLayout()
        wings.setSpacing(10)

        # ================= 左翼（stretch 4）：3D 双臂数字孪生 + 6 路监控矩阵 =================
        left_wing = QVBoxLayout()
        left_wing.setSpacing(10)

        twin_card = HudCard(accent=ROLE_C_HEX, corner_len=14)
        tw_l = QVBoxLayout(twin_card)
        tw_l.setContentsMargins(12, 10, 12, 10)
        tw_l.setSpacing(4)
        tw_hdr = QHBoxLayout()
        t_twin = QLabel("◈ 3D 双臂具身数字孪生（角色 C · RM65 × RM75）")
        t_twin.setObjectName("cardTitleEmerald")
        self.lbl_live_stage = QLabel("就绪待命")
        self.lbl_live_stage.setStyleSheet(
            "background:rgba(255,174,0,30); color:#ffae00; border:1px solid #ffae00; "
            "border-radius:4px; padding:1px 8px; font-size:10px; font-weight:800;"
        )
        tw_hdr.addWidget(t_twin)
        tw_hdr.addStretch()
        tw_hdr.addWidget(self.lbl_live_stage)
        self.digital_twin = DualArmDigitalTwinWidget()
        tw_l.addLayout(tw_hdr)
        tw_l.addWidget(self.digital_twin, 1)
        left_wing.addWidget(twin_card, 4)

        live_card = HudCard(accent=ROLE_B_HEX, corner_len=14)
        lg_l = QVBoxLayout(live_card)
        lg_l.setContentsMargins(10, 9, 10, 10)
        lg_l.setSpacing(5)
        t_live = QLabel("◈ 六路混合视觉感知矩阵（角色 B · 4 USB + 2 D405）")
        t_live.setObjectName("cardTitle")
        lg_l.addWidget(t_live)

        cam_grid = QGridLayout()
        cam_grid.setSpacing(5)
        cam_specs = [
            (CameraRole.OVERVIEW, 0, 0, "CH-01", "全局场景", ROLE_B_HEX, False),
            (CameraRole.RAW, 0, 1, "CH-02", "原料原茶", ROLE_A_HEX, True),
            (CameraRole.WRIST_RM65, 1, 0, "D405-1", "RM65识码", ROLE_C_HEX, True),
            (CameraRole.WRIST_RM75, 1, 1, "D405-2", "RM75腕部", ROLE_C_HEX, True),
            (CameraRole.BREW1, 2, 0, "CH-03", "成品1主视", ROLE_B_HEX, False),
            (CameraRole.BREW2, 2, 1, "CH-04", "成品2副视", ROLE_B_HEX, False),
        ]
        for role, r_i, c_i, ch_tag, title, accent, badge_flag in cam_specs:
            box = HudCameraBox(ch_tag, title, accent=accent, show_qr_badge=badge_flag)
            self._cam_boxes[role] = box
            self._live_labels[role] = box.img_label
            if role == CameraRole.WRIST_RM65 and box.lbl_qr_badge is not None:
                self.lbl_wrist_code = box.lbl_qr_badge
            elif role == CameraRole.RAW and box.lbl_qr_badge is not None:
                box.lbl_qr_badge.setText("AR 待识别")
            elif role == CameraRole.WRIST_RM75 and box.lbl_qr_badge is not None:
                box.lbl_qr_badge.setText("AR 断流待命")
            cam_grid.addWidget(box, r_i, c_i)
        for r_i in range(3):
            cam_grid.setRowStretch(r_i, 1)
        cam_grid.setColumnStretch(0, 1)
        cam_grid.setColumnStretch(1, 1)
        lg_l.addLayout(cam_grid, 1)
        left_wing.addWidget(live_card, 6)

        # ================= 中翼（stretch 4）：激光扫描原茶 + 双视角成品与真实色卡 + 神经 AI 终端 =================
        center_wing = QVBoxLayout()
        center_wing.setSpacing(10)

        # 上：原茶全息激光扫描 + 双视角成品全息定格
        holo_card = HudCard(accent=ROLE_B_HEX, corner_len=14)
        hc_l = QVBoxLayout(holo_card)
        hc_l.setContentsMargins(12, 10, 12, 10)
        hc_l.setSpacing(7)

        t_holo = QLabel("◈ 干茶形态 & 成品茶汤双视角全息扫描（角色 B · OpenCV 量化）")
        t_holo.setObjectName("cardTitle")
        hc_l.addWidget(t_holo)

        img_row = QHBoxLayout()
        img_row.setSpacing(7)

        def _make_holo_slot(title: str, placeholder: str, accent: str) -> tuple[QFrame, HoloImageLabel]:
            box = QFrame()
            box.setStyleSheet("background:#040b18; border:1px solid #183056; border-radius:6px;")
            bl = QVBoxLayout(box)
            bl.setContentsMargins(5, 4, 5, 5)
            bl.setSpacing(3)
            lt = QLabel(title)
            lt.setStyleSheet(f"color:{accent}; font-size:10px; font-weight:800; border:none;")
            img = HoloImageLabel(placeholder, accent=accent)
            img.setMinimumSize(145, 165)
            bl.addWidget(lt)
            bl.addWidget(img, 1)
            return box, img

        raw_slot, self.lbl_raw_img = _make_holo_slot("● 原茶干茶（轮廓标注）", "尚未拍摄原茶", ROLE_A_HEX)
        b1_slot, self.lbl_brew_img = _make_holo_slot("● 成品 1（主视·色差）", "尚未拍摄成品", ROLE_B_HEX)
        b2_slot, self.lbl_brew2_img = _make_holo_slot("● 成品 2（副视定格）", "尚未拍摄副视", ROLE_C_HEX)
        img_row.addWidget(raw_slot, 1)
        img_row.addWidget(b1_slot, 1)
        img_row.addWidget(b2_slot, 1)
        hc_l.addLayout(img_row, 1)

        self.frag_meter = FragmentMeterWidget()
        self.lab_gauge = LabColorGaugeWidget()
        self.lbl_raw_metrics = QLabel("")
        self.lbl_raw_metrics.setVisible(False)
        self.lbl_brew_metrics = QLabel("")
        self.lbl_brew_metrics.setVisible(False)
        hc_l.addWidget(self.frag_meter)
        hc_l.addWidget(self.lab_gauge)
        center_wing.addWidget(holo_card, 6)

        # 下：DeepSeek AI 神经推理终端 + 实时频谱波
        ai_card = HudCard(accent=ROLE_B_HEX, corner_len=14)
        ai_l = QVBoxLayout(ai_card)
        ai_l.setContentsMargins(12, 10, 12, 10)
        ai_l.setSpacing(6)

        ai_head = QHBoxLayout()
        ai_head.setSpacing(6)
        t_ai = QLabel("◈ DeepSeek AI 神经审评终端（角色 B）")
        t_ai.setObjectName("cardTitle")
        self.lbl_ai_source = QLabel("● DeepSeek 待命")
        self.lbl_ai_source.setStyleSheet(
            "background:rgba(0,240,255,26); color:#00f0ff; border:1px solid #00f0ff; "
            "border-radius:4px; padding:1px 7px; font-size:10px; font-weight:800;"
        )
        self.lbl_disposition = QLabel("待审评")
        self.lbl_disposition.setStyleSheet(
            "background:#13233e; color:#94a3b8; border:1px solid #2b446e; padding:3px 10px; border-radius:6px; font-weight:800;"
        )
        ai_head.addWidget(t_ai)
        ai_head.addStretch()
        ai_head.addWidget(self.lbl_ai_source)
        ai_head.addWidget(self.lbl_disposition)

        self.neural_wave = NeuralWaveWidget()
        self.txt_ai_report = QTextEdit()
        self.txt_ai_report.setObjectName("aiReport")
        self.txt_ai_report.setReadOnly(True)
        self.txt_ai_report.setPlaceholderText("完成泡茶与双视角成品拍摄后，此处将实时输出国标术语辅助审评报告...")
        ai_l.addLayout(ai_head)
        ai_l.addWidget(self.neural_wave)
        ai_l.addWidget(self.txt_ai_report, 1)
        center_wing.addWidget(ai_card, 4)

        # ================= 右翼（stretch 4）：八维审评全息雷达 + JARVIS三环反应堆 + 角色A感官终审表 =================
        right_wing = QVBoxLayout()
        right_wing.setSpacing(10)

        # 上：八维国标雷达图 + JARVIS 三环倒计时反应堆并排双仪表
        inst_card = HudCard(accent=ROLE_A_HEX, corner_len=14)
        inst_l = QVBoxLayout(inst_card)
        inst_l.setContentsMargins(12, 10, 12, 10)
        inst_l.setSpacing(6)

        t_inst = QLabel("◈ 八维国标审评全息雷达 × JARVIS 制样反应堆（角色 A / B / C）")
        t_inst.setObjectName("cardTitleAmber")
        inst_l.addWidget(t_inst)

        inst_row = QHBoxLayout()
        inst_row.setSpacing(8)
        self.radar_chart = TeaRadarChartWidget()

        reactor_col = QVBoxLayout()
        reactor_col.setSpacing(6)
        reactor_col.setAlignment(Qt.AlignCenter)
        self.countdown_gauge = CircularCountdownWidget(size=126)
        self.lbl_reactor_sub = QLabel("制样节拍反应堆")
        self.lbl_reactor_sub.setAlignment(Qt.AlignCenter)
        self.lbl_reactor_sub.setStyleSheet("color:#7dd3fc; font-size:11px; font-weight:800;")
        reactor_col.addStretch()
        reactor_col.addWidget(self.countdown_gauge, 0, Qt.AlignCenter)
        reactor_col.addWidget(self.lbl_reactor_sub)
        reactor_col.addStretch()

        inst_row.addWidget(self.radar_chart, 3)
        inst_row.addLayout(reactor_col, 2)
        inst_l.addLayout(inst_row, 1)
        right_wing.addWidget(inst_card, 4)

        # 下：本轮茶样对照与人工感官终审表（角色 A）
        cmp_card = HudCard(accent=ROLE_A_HEX, corner_len=14)
        cmp_l = QVBoxLayout(cmp_card)
        cmp_l.setContentsMargins(12, 10, 12, 10)
        cmp_l.setSpacing(7)

        cmp_head = QHBoxLayout()
        cmp_head.setSpacing(6)
        t_cmp = QLabel("◈ 本轮对照与感官终审（角色 A · 点行切换）")
        t_cmp.setObjectName("cardTitleAmber")
        self.lbl_preview_hint = QLabel("")
        self.lbl_preview_hint.setStyleSheet(
            "background:rgba(255,174,0,48); color:#fde68a; border:1px solid #ffae00; border-radius:4px; "
            "padding:1px 7px; font-size:10px; font-weight:800;"
        )
        self.lbl_preview_hint.setVisible(False)
        self.btn_follow_cur = QPushButton("返回当前")
        self.btn_follow_cur.setObjectName("subtleBtn")
        self.btn_follow_cur.setVisible(False)
        self.btn_follow_cur.clicked.connect(self._on_follow_current_sample)
        btn_gallery = QPushButton("⊞ 多图对照")
        btn_gallery.setObjectName("subtleBtn")
        btn_gallery.clicked.connect(self._open_sample_gallery)
        cmp_head.addWidget(t_cmp)
        cmp_head.addStretch()
        cmp_head.addWidget(self.lbl_preview_hint)
        cmp_head.addWidget(self.btn_follow_cur)
        cmp_head.addWidget(btn_gallery)

        self.tbl_compare = QTableWidget(0, 5)
        self.tbl_compare.setHorizontalHeaderLabels(["样号", "状态", "静泡", "整碎", "处置建议"])
        self.tbl_compare.horizontalHeader().setSectionResizeMode(QHeaderView.ResizeToContents)
        self.tbl_compare.horizontalHeader().setStretchLastSection(False)
        self.tbl_compare.verticalHeader().setVisible(False)
        self.tbl_compare.setAlternatingRowColors(True)
        self.tbl_compare.setEditTriggers(QTableWidget.NoEditTriggers)
        self.tbl_compare.setSelectionBehavior(QTableWidget.SelectRows)
        self.tbl_compare.setSelectionMode(QTableWidget.SingleSelection)
        self.tbl_compare.setStyleSheet(
            "QTableWidget { font-size: 12px; } QHeaderView::section { font-size: 11px; padding: 6px 5px; }"
        )
        self.tbl_compare.cellClicked.connect(self._on_compare_row_clicked)
        cmp_l.addLayout(cmp_head)
        cmp_l.addWidget(self.tbl_compare, 1)
        right_wing.addWidget(cmp_card, 6)

        wings.addLayout(left_wing, 4)
        wings.addLayout(center_wing, 4)
        wings.addLayout(right_wing, 5)
        root.addLayout(wings, 1)

    def _connect_signals(self) -> None:
        self.controller.stage_changed.connect(self._on_stage_changed)
        self.controller.sample_changed.connect(lambda _: self._on_follow_current_sample())
        self.controller.records_updated.connect(self._refresh_all_data)
        self.controller.countdown_updated.connect(self._on_countdown_updated)
        self.controller.raw_image_updated.connect(lambda _r, _a: self._on_follow_current_sample())
        self.controller.brew_image_updated.connect(lambda _b, _a: self._on_follow_current_sample())

    def _on_follow_current_sample(self) -> None:
        self._view_sample_id = None
        self._refresh_all_data()

    def _on_compare_row_clicked(self, row: int, col: int) -> None:
        # 第 1 列为「感官终审」按钮，由按钮自身弹出评审窗，不触发切行
        if col == 1:
            return
        if 0 <= row < len(self._compare_row_sids):
            sid = self._compare_row_sids[row]
            self._view_sample_id = None if sid == self.controller.current_sample_id else sid
            self._refresh_all_data()

    def _open_sample_gallery(self) -> None:
        dlg = SampleGalleryDialog(self.controller, parent=self)
        dlg.exec_()

    def _stage_to_macro_index(self, stage: WorkflowStage) -> int:
        if stage in (WorkflowStage.IDLE, WorkflowStage.ASK_RAW_CAPTURE, WorkflowStage.CONFIRM_RAW_IMAGE):
            return 0
        if stage in (WorkflowStage.ASK_FEED_TEA, WorkflowStage.ARM1_RUNNING):
            return 1
        if stage in (
            WorkflowStage.ARM2_WATER_RUNNING,
            WorkflowStage.WAIT_WATER,
            WorkflowStage.ARM2_STEEP_RUNNING,
            WorkflowStage.WAIT_STEEP,
            WorkflowStage.ARM2_OBSERVE_RUNNING,
        ):
            return 2
        if stage in (WorkflowStage.ASK_BREW_CAPTURE, WorkflowStage.CONFIRM_BREW_IMAGE):
            return 3
        return 4

    def _on_stage_changed(self, stage_val: str, stage_name: str) -> None:
        stage = WorkflowStage(stage_val)
        self.lbl_live_stage.setText(stage_name if len(stage_name) <= 18 else stage_name[:18] + "…")
        self.role_relay_bar.set_stage(stage)
        self.neural_wave.set_active(stage == WorkflowStage.AI_ANALYZING)
        self.flow_stepper.set_progress(
            macro_idx=self._stage_to_macro_index(stage),
            is_idle=(stage == WorkflowStage.IDLE),
            is_completed=(stage == WorkflowStage.COMPLETED),
        )

        if stage not in (WorkflowStage.WAIT_WATER, WorkflowStage.WAIT_STEEP):
            busy = stage in (
                WorkflowStage.ARM1_RUNNING,
                WorkflowStage.ARM2_WATER_RUNNING,
                WorkflowStage.ARM2_STEEP_RUNNING,
                WorkflowStage.ARM2_OBSERVE_RUNNING,
                WorkflowStage.AI_ANALYZING,
            )
            short_map = {
                WorkflowStage.IDLE: "就绪",
                WorkflowStage.ASK_RAW_CAPTURE: "拍原茶",
                WorkflowStage.CONFIRM_RAW_IMAGE: "核原茶",
                WorkflowStage.ASK_FEED_TEA: "待投茶",
                WorkflowStage.ARM1_RUNNING: "臂1运行",
                WorkflowStage.ARM2_WATER_RUNNING: "取水中",
                WorkflowStage.ARM2_STEEP_RUNNING: "移静泡",
                WorkflowStage.ARM2_OBSERVE_RUNNING: "移观察",
                WorkflowStage.ASK_BREW_CAPTURE: "拍成品",
                WorkflowStage.CONFIRM_BREW_IMAGE: "核成品",
                WorkflowStage.AI_ANALYZING: "AI推理",
                WorkflowStage.COMPLETED: "已完成",
            }
            lbl_s = short_map.get(stage, "运行中")
            self.countdown_gauge.set_standby(lbl_s, busy=busy)
            self.lbl_reactor_sub.setText(f"状态：{lbl_s}")
            self.lbl_countdown.setText(lbl_s)

    def _on_countdown_updated(self, label: str, remaining: int, total: int) -> None:
        mins, secs = divmod(max(0, remaining), 60)
        self.lbl_countdown.setText(f"{label}  {mins:02d}:{secs:02d}")
        self.countdown_gauge.set_countdown(label, remaining, total)
        self.lbl_reactor_sub.setText(f"{label} · 剩余 {mins:02d}:{secs:02d}")

    def _refresh_live_view(self) -> None:
        # 1. 非阻塞同步双臂 3D 数字孪生姿态（严守不阻塞机械臂锁红线）
        try:
            a1 = self.controller.arm_mgr.get_arm(ArmId.ARM1_RM65)
            a2 = self.controller.arm_mgr.get_arm(ArmId.ARM2_RM75)
            ok1, j1 = a1.get_joint_degrees(non_blocking=True)
            ok2, j2 = a2.get_joint_degrees(non_blocking=True)
            self.digital_twin.update_state(
                a1_online=bool(ok1 and a1.is_connected),
                j1=j1,
                a2_online=bool(ok2 and a2.is_connected),
                j2=j2,
                stage=self.controller.stage,
            )
        except Exception:
            pass

        # 2. 刷新 6 路混合视频流与在线呼吸灯（旁路挂载原茶 YOLO/AR 与 RM75 取水断流 AR 叠层）
        self._ar_scan_phase = (self._ar_scan_phase + 0.06) % 1.0
        vai = self.controller.config_mgr.config.vision_ai
        water_role = self.controller._resolve_water_camera_role()
        water_active = self.controller.water_detector.is_active()
        water_snap = self.controller.water_detector.get_snapshot() if water_active else None

        for role, lbl in self._live_labels.items():
            online, _ = self.cam_mgr.get_status(role)
            if role in self._cam_boxes:
                self._cam_boxes[role].set_online(online)
            frame = self.cam_mgr.get_frame(role)
            if frame is None:
                continue
            if role == CameraRole.WRIST_RM65:
                dets, frame = self.scanner.scan(frame, draw=True)
                if dets and dets[0].data != self._last_wrist_code:
                    self._last_wrist_code = dets[0].data
                    self.lbl_wrist_code.setText(f"✓ {self._last_wrist_code}")
                    self.lbl_wrist_code.setStyleSheet(
                        "background:#00ff9d; color:#030812; border:1px solid #6ee7b7; "
                        "border-radius:3px; padding:0px 5px; font-size:9px; font-weight:900;"
                    )
                    self.controller.barcode_detected.emit(self._last_wrist_code)
            elif role == CameraRole.RAW and vai.enable_raw_yolo_ar:
                self.controller.yolo_detector.submit_frame(frame)

            pix = bgr_to_qpixmap(frame, lbl.width() - 4, lbl.height() - 4)
            if not pix.isNull():
                if role == CameraRole.RAW and vai.enable_raw_yolo_ar:
                    y_dets, y_size, y_eng = self.controller.yolo_detector.get_snapshot()
                    pix = draw_yolo_ar_on_pixmap(pix, y_size, y_dets, y_eng)
                    badge = self._cam_boxes[role].lbl_qr_badge
                    if badge is not None:
                        ball_cnt = sum(1 for d in y_dets if d.is_target)
                        if ball_cnt > 0:
                            badge.setText(f"◈ 茶球 ×{ball_cnt}")
                            badge.setStyleSheet(
                                "background:#00ff9d; color:#030812; border:1px solid #6ee7b7; "
                                "border-radius:3px; padding:0px 5px; font-size:9px; font-weight:900;"
                            )
                        else:
                            badge.setText("AR 扫描中")
                            badge.setStyleSheet(
                                "background:rgba(0,240,255,30); color:#00f0ff; border:1px solid #00f0ff; "
                                "border-radius:3px; padding:0px 5px; font-size:9px; font-weight:800;"
                            )
                elif role == water_role:
                    badge = self._cam_boxes[role].lbl_qr_badge
                    if water_active and water_snap is not None:
                        pix = draw_water_ar_on_pixmap(pix, water_snap, scan_phase=self._ar_scan_phase)
                        if badge is not None:
                            if water_snap.triggered:
                                badge.setText("✓ 已断流")
                                badge.setStyleSheet(
                                    "background:#00ff9d; color:#030812; border:1px solid #6ee7b7; "
                                    "border-radius:3px; padding:0px 5px; font-size:9px; font-weight:900;"
                                )
                            elif water_snap.stop_elapsed_s > 0:
                                badge.setText(f"断流 {water_snap.stop_elapsed_s:.1f}/{water_snap.stop_target_s:.0f}s")
                                badge.setStyleSheet(
                                    "background:rgba(255,174,0,46); color:#ffae00; border:1px solid #ffae00; "
                                    "border-radius:3px; padding:0px 5px; font-size:9px; font-weight:900;"
                                )
                            else:
                                badge.setText(f"水流 {water_snap.flow_score:.0f}%")
                                badge.setStyleSheet(
                                    "background:rgba(0,240,255,38); color:#00f0ff; border:1px solid #00f0ff; "
                                    "border-radius:3px; padding:0px 5px; font-size:9px; font-weight:900;"
                                )
                    elif badge is not None:
                        badge.setText("AR 断流待命" if vai.enable_water_cutoff_detect else "监控模式")
                        badge.setStyleSheet(
                            "background:rgba(0,255,157,26); color:#00ff9d; border:1px solid #00ff9d; "
                            "border-radius:3px; padding:0px 5px; font-size:9px; font-weight:800;"
                        )
                lbl.setPixmap(pix)

    def _refresh_all_data(self) -> None:
        active_rec = self.controller.current_record
        if active_rec is not None:
            self.lbl_sample_badge.setText(f"第 {self.controller.round_no} 轮 · 当前样：{active_rec.sample_id} ({active_rec.label})")

        view_sid = (
            self._view_sample_id
            if (self._view_sample_id and self._view_sample_id in self.controller.records)
            else self.controller.current_sample_id
        )
        is_previewing_other = bool(view_sid and view_sid != self.controller.current_sample_id)
        if is_previewing_other:
            self.lbl_preview_hint.setText(f"预览：{view_sid}")
            self.lbl_preview_hint.setVisible(True)
            self.btn_follow_cur.setVisible(True)
        else:
            self._view_sample_id = None
            self.lbl_preview_hint.setVisible(False)
            self.btn_follow_cur.setVisible(False)

        rec = self.controller.records.get(view_sid)
        ref_rec = self.controller.get_reference_record()
        rules_cfg = self.controller.config_mgr.config.rules

        # 更新八维国标全息雷达图
        ref_scores = _compute_radar_scores(ref_rec, ref_rec)
        cur_scores = _compute_radar_scores(rec, ref_rec) if (rec and not rec.is_reference) else None
        cur_lbl = f"当前 {rec.sample_id}" if rec else "等待采样"
        self.radar_chart.set_scores(ref_scores, cur_scores, cur_label=cur_lbl)

        if rec is not None:
            raw_show = (
                rec.dry_features.annotated_image_path
                if rec.dry_features and rec.dry_features.annotated_image_path
                else rec.raw_image_path
            )
            if raw_show:
                pix = load_image_to_qpixmap(raw_show, self.lbl_raw_img.width() - 6, self.lbl_raw_img.height() - 6)
                if not pix.isNull():
                    self.lbl_raw_img.setPixmap(pix)
            else:
                self.lbl_raw_img.setPixmap(load_image_to_qpixmap(""))
                self.lbl_raw_img.setText("尚未拍摄原茶")

            if rec.dry_features:
                df = rec.dry_features
                ref_frag = (
                    ref_rec.dry_features.fragment_ratio_pct
                    if (not rec.is_reference and ref_rec and ref_rec.dry_features)
                    else None
                )
                self.frag_meter.set_metrics(
                    has_data=True,
                    frag_pct=df.fragment_ratio_pct,
                    particles=df.particle_count,
                    roundness=df.avg_roundness,
                    clean_txt=df.cleanliness_desc or f"{df.cleanliness_pct:.0f}%",
                    ref_frag_pct=ref_frag,
                    threshold_pct=rules_cfg.fragment_diff_threshold_pct,
                )
            else:
                self.frag_meter.set_metrics(has_data=False)

            brew_show = (
                rec.soup_features.annotated_image_path
                if rec.soup_features and rec.soup_features.annotated_image_path
                else rec.brew_image_path
            )
            if brew_show:
                pix = load_image_to_qpixmap(brew_show, self.lbl_brew_img.width() - 6, self.lbl_brew_img.height() - 6)
                if not pix.isNull():
                    self.lbl_brew_img.setPixmap(pix)
            else:
                self.lbl_brew_img.setPixmap(load_image_to_qpixmap(""))
                self.lbl_brew_img.setText("尚未拍摄成品")

            if rec.brew2_image_path:
                pix2 = load_image_to_qpixmap(
                    rec.brew2_image_path, self.lbl_brew2_img.width() - 6, self.lbl_brew2_img.height() - 6
                )
                if not pix2.isNull():
                    self.lbl_brew2_img.setPixmap(pix2)
            else:
                self.lbl_brew2_img.setPixmap(load_image_to_qpixmap(""))
                self.lbl_brew2_img.setText("尚未拍摄副视")

            if rec.soup_features:
                sf = rec.soup_features
                ref_lab = (
                    (ref_rec.soup_features.lab_l, ref_rec.soup_features.lab_a, ref_rec.soup_features.lab_b)
                    if (ref_rec and ref_rec.soup_features and ref_rec.soup_features.quality_valid)
                    else None
                )
                self.lab_gauge.set_metrics(
                    has_data=True,
                    lab=(sf.lab_l, sf.lab_a, sf.lab_b),
                    delta_e=sf.delta_e,
                    shift_desc=sf.color_shift_desc,
                    ref_lab=ref_lab,
                    threshold=rules_cfg.delta_e_threshold,
                )
            else:
                self.lab_gauge.set_metrics(has_data=False)

            if rec.ai_review:
                if rec.ai_review.source == "deepseek":
                    self.lbl_ai_source.setText("● DeepSeek 云端")
                    self.lbl_ai_source.setStyleSheet(
                        "background:rgba(0,240,255,34); color:#00f0ff; border:1px solid #00f0ff; "
                        "border-radius:4px; padding:1px 7px; font-size:10px; font-weight:800;"
                    )
                else:
                    self.lbl_ai_source.setText("● 本地离线降级")
                    self.lbl_ai_source.setStyleSheet(
                        "background:rgba(255,174,0,34); color:#ffae00; border:1px solid #ffae00; "
                        "border-radius:4px; padding:1px 7px; font-size:10px; font-weight:800;"
                    )
            else:
                self.lbl_ai_source.setText("● DeepSeek 待命")
                self.lbl_ai_source.setStyleSheet(
                    "background:rgba(0,240,255,18); color:#67e8f9; border:1px solid #1e3a5f; "
                    "border-radius:4px; padding:1px 7px; font-size:10px; font-weight:700;"
                )

            final_disp = rec.manual_disposition or (rec.ai_review.disposition if rec.ai_review else "")
            if final_disp:
                self.lbl_disposition.setText(final_disp)
                bg = "#059669" if final_disp in ("参照基准", "转人工审评", "人工确认通过") else "#d97706"
                if "超限" in final_disp or "不合格" in final_disp:
                    bg = ACCENT_DANGER
                self.lbl_disposition.setStyleSheet(
                    f"background:{bg}; color:#ffffff; padding:3px 11px; border-radius:6px; font-weight:800;"
                )
            else:
                self.lbl_disposition.setText("待审评")
                self.lbl_disposition.setStyleSheet(
                    "background:#13233e; color:#94a3b8; border:1px solid #2b446e; padding:3px 11px; border-radius:6px; font-weight:700;"
                )

            report_parts = []
            if rec.ai_review and rec.ai_review.detailed_report:
                report_parts.append(rec.ai_review.detailed_report)
            manual_lines = []
            if rec.manual_aroma:
                manual_lines.append(f"香气：{rec.manual_aroma}")
            if rec.manual_taste:
                manual_lines.append(f"滋味：{rec.manual_taste}")
            if rec.manual_disposition:
                manual_lines.append(f"人工判定：{rec.manual_disposition}")
            if rec.manual_comment:
                manual_lines.append(f"复核意见：{rec.manual_comment}")
            if manual_lines:
                report_parts.append("【评茶员人工复核 · 角色 A】\n" + " | ".join(manual_lines))
            self.txt_ai_report.setPlainText("\n\n".join(report_parts))

        # 动态构建对照表列：核心决策列置前（样号 | 感官终审 | 处置建议 | 静泡 | 各勾选审评规则），无需横向滚动即可直击终审与结论
        focus_items = list(rules_cfg.focus_items)
        col_headers = ["样号", "感官终审", "处置建议", "静泡"] + [
            ("整碎%" if it == "整碎" else ("汤色ΔE" if it == "汤色" else it))
            for it in focus_items
        ]

        if self.tbl_compare.columnCount() != len(col_headers):
            self.tbl_compare.setColumnCount(len(col_headers))
        self.tbl_compare.setHorizontalHeaderLabels(col_headers)

        recs = list(self.controller.records.values())
        self._compare_row_sids = [r.sample_id for r in recs]
        self.tbl_compare.setRowCount(len(recs))
        review_col = 1
        disp_col = 2

        for row, r in enumerate(recs):
            self.tbl_compare.setRowHeight(row, 42)
            steep_s = f"{r.steep_actual_s:.0f}s" if r.steep_actual_s > 0 else "--"
            disp_s = r.manual_disposition or (r.ai_review.disposition if r.ai_review else "待审评")

            vals = [
                f"{r.sample_id} ({'参照' if r.is_reference else '盲样'})",
                "",  # col 1: 人工评审按钮槽位
                disp_s,
                steep_s,
            ]
            for it in focus_items:
                vals.append(self._format_rule_cell(r, it))

            for col, val in enumerate(vals):
                if col == review_col:
                    continue
                item = QTableWidgetItem(val)
                item.setTextAlignment(Qt.AlignCenter)
                if col == 0:
                    item.setForeground(QColor(ROLE_A_HEX if r.is_reference else ROLE_B_HEX))
                if col == disp_col and disp_s != "待审评":
                    if disp_s in ("参照基准", "转人工审评", "人工确认通过"):
                        item.setForeground(QColor(ROLE_C_HEX))
                    elif "超限" in disp_s or "不合格" in disp_s:
                        item.setForeground(QColor(ACCENT_DANGER))
                    else:
                        item.setForeground(QColor(ROLE_A_HEX))
                self.tbl_compare.setItem(row, col, item)

            btn_rev = QPushButton("✓ 已评审" if r.manual_reviewed else "✎ 待评审")
            btn_rev.setCursor(Qt.PointingHandCursor)
            if r.manual_reviewed:
                btn_rev.setStyleSheet(
                    "QPushButton { background:rgba(0,255,157,36); color:#00ff9d; border:1px solid #00ff9d; "
                    "border-radius:5px; padding:3px 8px; font-weight:800; font-size:11px; }"
                    "QPushButton:hover { background:#059669; color:#ffffff; }"
                )
            else:
                btn_rev.setStyleSheet(
                    "QPushButton { background:rgba(255,174,0,34); color:#ffae00; border:1px solid #ffae00; "
                    "border-radius:5px; padding:3px 8px; font-weight:800; font-size:11px; }"
                    "QPushButton:hover { background:#d97706; color:#ffffff; }"
                )
            btn_rev.clicked.connect(lambda _=False, sid=r.sample_id: self._open_manual_review(sid))
            cell_box = QWidget()
            cell_box.setStyleSheet("background: transparent;")
            cl = QHBoxLayout(cell_box)
            cl.setContentsMargins(4, 4, 4, 4)
            btn_rev.setMinimumWidth(68)
            cl.addWidget(btn_rev)
            self.tbl_compare.setCellWidget(row, review_col, cell_box)

        self.tbl_compare.resizeColumnsToContents()
        self.tbl_compare.setColumnWidth(review_col, max(82, self.tbl_compare.columnWidth(review_col)))
        self.tbl_compare.setColumnWidth(disp_col, max(84, self.tbl_compare.columnWidth(disp_col)))

        if view_sid in self._compare_row_sids:
            self.tbl_compare.blockSignals(True)
            self.tbl_compare.selectRow(self._compare_row_sids.index(view_sid))
            self.tbl_compare.blockSignals(False)

    def _open_manual_review(self, sample_id: str) -> None:
        rec = self.controller.records.get(sample_id)
        if rec is None:
            return
        dlg = ManualReviewDialog(rec, parent=self)
        if dlg.exec_() == ManualReviewDialog.Accepted:
            if dlg.cleared:
                self.controller.clear_manual_review(sample_id)
            else:
                aroma, taste, disp, comment = dlg.get_values()
                self.controller.save_manual_review(sample_id, aroma, taste, disp, comment)

    @staticmethod
    def _format_rule_cell(r, rule_name: str) -> str:
        df = r.dry_features
        sf = r.soup_features
        if rule_name == "形状":
            if not df:
                return "--"
            return df.shape_desc or f"圆整{df.avg_roundness:.2f}"
        if rule_name == "色泽":
            if not df:
                return "--"
            return df.color_desc or f"L{df.mean_lab[0]:.0f}"
        if rule_name == "整碎":
            return f"{df.fragment_ratio_pct:.2f}%" if df else "--"
        if rule_name == "净度":
            if not df:
                return "--"
            return df.cleanliness_desc or f"{df.cleanliness_pct:.0f}%"
        if rule_name == "汤色":
            if not sf:
                return "--"
            return "基准" if sf.delta_e is None else f"{sf.delta_e:.2f}"
        if rule_name == "叶底":
            if not sf:
                return "--"
            return sf.leaf_base_desc or "待人工"
        if rule_name == "香气":
            return r.manual_aroma if r.manual_aroma else "人工复核"
        if rule_name == "滋味":
            return r.manual_taste if r.manual_taste else "人工复核"
        return "--"

    def _toggle_fullscreen(self) -> None:
        if self.isFullScreen():
            self.showNormal()
        else:
            self.showFullScreen()

    def keyPressEvent(self, event) -> None:
        if event.key() == Qt.Key_F11:
            self._toggle_fullscreen()
        else:
            super().keyPressEvent(event)
