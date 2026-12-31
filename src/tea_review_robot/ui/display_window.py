"""显示 UI 窗口（面向观众与评委的大屏/智慧屏展示端 — 清爽高对比视觉布局）。"""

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

from tea_review_robot.config.models import CameraRole
from tea_review_robot.ui.manual_review_dialog import ManualReviewDialog
from tea_review_robot.ui.styles import DISPLAY_UI_STYLE, bgr_to_qpixmap, load_image_to_qpixmap
from tea_review_robot.vision.barcode_scanner import BarcodeScanner
from tea_review_robot.vision.camera_manager import CameraManager
from tea_review_robot.workflow.controller import WorkflowController, WorkflowStage


class SampleGalleryDialog(QDialog):
    """本轮全部茶样同屏多图对照窗口（原茶 + 成品1 + 成品2 并排对比）。"""

    def __init__(self, controller: WorkflowController, parent: Optional[QWidget] = None):
        super().__init__(parent)
        self.controller = controller
        self.setWindowTitle(f"第 {controller.round_no} 轮 — 全部茶样同屏多图对照")
        self.resize(1360, 820)
        self.setStyleSheet(
            "QDialog { background-color:#09111f; color:#f8fafc; }"
            "QFrame#rowCard { background-color:#111c32; border:1px solid #1e293b; border-radius:10px; }"
            "QPushButton { background-color:#1e293b; color:#e2e8f0; border:1px solid #334155; "
            "border-radius:6px; padding:6px 14px; font-weight:700; }"
            "QPushButton:hover { background-color:#334155; color:#ffffff; }"
        )
        root = QVBoxLayout(self)
        root.setContentsMargins(16, 14, 16, 14)
        root.setSpacing(10)

        hdr = QHBoxLayout()
        self.lbl_title = QLabel()
        self.lbl_title.setStyleSheet("font-size:18px; font-weight:800; color:#34d399;")
        btn_refresh = QPushButton("刷新图像")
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
        self.scroll.setStyleSheet("background:transparent;")
        root.addWidget(self.scroll, 1)

        self._populate()

    def _populate(self) -> None:
        recs = list(self.controller.records.values())
        self.lbl_title.setText(f"第 {self.controller.round_no} 轮 · 全部茶样同屏多图对照（共 {len(recs)} 份）")

        container = QWidget()
        container.setStyleSheet("background:transparent;")
        vl = QVBoxLayout(container)
        vl.setContentsMargins(2, 2, 6, 2)
        vl.setSpacing(10)

        for r in recs:
            card = QFrame()
            card.setObjectName("rowCard")
            hl = QHBoxLayout(card)
            hl.setContentsMargins(12, 10, 12, 10)
            hl.setSpacing(12)

            # 左侧：茶样摘要信息
            info = QWidget()
            info.setFixedWidth(210)
            info.setStyleSheet("background:transparent;")
            il = QVBoxLayout(info)
            il.setContentsMargins(0, 0, 0, 0)
            il.setSpacing(6)

            badge_color = "#065f46" if r.is_reference else "#1e3a5f"
            tag = "参照样" if r.is_reference else "盲样"
            lbl_id = QLabel(f"{r.sample_id} · {r.label} ({tag})")
            lbl_id.setWordWrap(True)
            lbl_id.setStyleSheet(
                f"background:{badge_color}; color:#f8fafc; padding:6px 8px; border-radius:6px; font-size:14px; font-weight:700;"
            )
            frag_s = f"{r.dry_features.fragment_ratio_pct:.2f}%" if r.dry_features else "--"
            de_s = (
                "基准"
                if (r.soup_features and r.soup_features.delta_e is None)
                else (f"{r.soup_features.delta_e:.2f}" if r.soup_features else "--")
            )
            steep_s = f"{r.steep_actual_s:.0f}s" if r.steep_actual_s > 0 else "--"
            disp_s = r.manual_disposition or (r.ai_review.disposition if r.ai_review else "待审评")
            lbl_meta = QLabel(
                f"状态：{r.status}\n"
                f"静泡：{steep_s}\n"
                f"碎片占比：{frag_s}\n"
                f"汤色 ΔE*ab：{de_s}\n"
                f"处置建议：{disp_s}"
            )
            lbl_meta.setWordWrap(True)
            lbl_meta.setStyleSheet("color:#cbd5e1; font-size:12px; line-height:1.5;")
            il.addWidget(lbl_id)
            il.addWidget(lbl_meta)
            il.addStretch()
            hl.addWidget(info)

            # 右侧三列图像：原茶 / 成品1 / 成品2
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
                ("原茶定格（形态标注）", raw_path),
                ("成品 1（主视角 · 色差标注）", brew1_path),
                ("成品 2（副视角定格）", brew2_path),
            ):
                box = QFrame()
                box.setStyleSheet("background:#09111f; border:1px solid #1e293b; border-radius:8px;")
                bl = QVBoxLayout(box)
                bl.setContentsMargins(6, 5, 6, 6)
                bl.setSpacing(4)
                lt = QLabel(title)
                lt.setStyleSheet("color:#94a3b8; font-size:11px; font-weight:700; border:none;")
                img = QLabel("未拍摄")
                img.setAlignment(Qt.AlignCenter)
                img.setFixedSize(330, 215)
                img.setStyleSheet("background:#020617; color:#64748b; border-radius:6px; border:none;")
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
    """观众大屏展示窗口：5段式清晰步骤条、实时画面、原茶/茶汤对照、AI 审评与 R/A/B 汇总表。"""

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
        self._view_sample_id: Optional[str] = None
        self._compare_row_sids: List[str] = []

        self.setWindowTitle("珠茶智能辅助审评机器人 — 智慧屏展示端")
        self.resize(1480, 880)
        self.setStyleSheet(DISPLAY_UI_STYLE)

        self._build_ui()
        self._connect_signals()

        self._live_timer = QTimer(self)
        self._live_timer.timeout.connect(self._refresh_live_view)
        self._live_timer.start(100)

        self._refresh_all_data()

    def _build_ui(self) -> None:
        central = QWidget()
        self.setCentralWidget(central)
        root = QVBoxLayout(central)
        root.setContentsMargins(18, 14, 18, 14)
        root.setSpacing(14)

        # ---- 1. 顶部横幅 ----
        header = QFrame()
        header.setObjectName("headerBar")
        h_layout = QHBoxLayout(header)
        h_layout.setContentsMargins(20, 12, 20, 12)

        title_col = QVBoxLayout()
        title_col.setSpacing(2)
        self.lbl_title = QLabel("珠茶智能辅助审评机器人")
        self.lbl_title.setObjectName("titleLabel")
        lbl_sub = QLabel("GB/T 23776-2018 感官审评方法 · 双臂协同制样与视觉智能对照系统")
        lbl_sub.setObjectName("subTitleLabel")
        title_col.addWidget(self.lbl_title)
        title_col.addWidget(lbl_sub)

        self.lbl_sample_badge = QLabel("第 1 轮 · 当前茶样：R")
        self.lbl_sample_badge.setObjectName("sampleBadge")

        self.lbl_countdown = QLabel("就绪")
        self.lbl_countdown.setObjectName("countdownLabel")

        self.btn_fullscreen = QPushButton("全屏 F11")
        self.btn_fullscreen.setObjectName("subtleBtn")
        self.btn_fullscreen.clicked.connect(self.toggle_fullscreen)

        h_layout.addLayout(title_col)
        h_layout.addStretch()
        h_layout.addWidget(self.lbl_sample_badge)
        h_layout.addSpacing(14)
        h_layout.addWidget(self.lbl_countdown)
        h_layout.addSpacing(10)
        h_layout.addWidget(self.btn_fullscreen)
        root.addWidget(header)

        # ---- 2. 5段式清晰步骤条 ----
        step_row = QHBoxLayout()
        step_row.setSpacing(10)
        self._step_pills: List[QLabel] = []
        for idx, text in enumerate(self.MACRO_STEPS):
            pill = QLabel(text)
            pill.setObjectName("stepPending")
            pill.setAlignment(Qt.AlignCenter)
            self._step_pills.append(pill)
            step_row.addWidget(pill, 1)
            if idx < len(self.MACRO_STEPS) - 1:
                arrow = QLabel("→")
                arrow.setStyleSheet("color:#475569; font-size:16px; font-weight:bold;")
                step_row.addWidget(arrow)
        root.addLayout(step_row)

        # ---- 3. 中部主视觉区：左=三路实时视频区，右=原茶与成品定格分析区 ----
        mid_row = QHBoxLayout()
        mid_row.setSpacing(14)

        # 3.1 左侧：三路实时视频展示区（替代原单路实时工位卡片）
        live_group = QFrame()
        live_group.setObjectName("card")
        lg_l = QVBoxLayout(live_group)
        lg_l.setContentsMargins(12, 10, 12, 10)
        lg_l.setSpacing(8)

        lg_hdr = QHBoxLayout()
        t_live = QLabel("六路工位实时视频监控（4 USB + 2 D405）")
        t_live.setObjectName("cardTitle")
        self.lbl_live_stage = QLabel("当前状态：就绪")
        self.lbl_live_stage.setStyleSheet("color:#fbbf24; font-size:13px; font-weight:700;")
        lg_hdr.addWidget(t_live)
        lg_hdr.addStretch()
        lg_hdr.addWidget(self.lbl_live_stage)
        lg_l.addLayout(lg_hdr)

        cam_grid = QGridLayout()
        cam_grid.setSpacing(6)

        def _make_cam_box(role: CameraRole) -> QFrame:
            box = QFrame()
            box.setStyleSheet("background:#09111f; border:1px solid #1e293b; border-radius:8px;")
            bl = QVBoxLayout(box)
            bl.setContentsMargins(6, 5, 6, 6)
            bl.setSpacing(3)
            bh = QHBoxLayout()
            lbl_t = QLabel(f"● {role.display_name}")
            lbl_t.setStyleSheet("color:#94a3b8; font-size:11px; font-weight:700; border:none;")
            bh.addWidget(lbl_t)
            bh.addStretch()
            if role == CameraRole.WRIST_RM65:
                self.lbl_wrist_code = QLabel("未识码")
                self.lbl_wrist_code.setStyleSheet(
                    "background:#064e3b; color:#6ee7b7; border-radius:4px; padding:1px 6px; font-size:10px; font-weight:700; border:none;"
                )
                bh.addWidget(self.lbl_wrist_code)
            img = QLabel("等待视频流...")
            img.setAlignment(Qt.AlignCenter)
            img.setMinimumSize(180, 105)
            img.setStyleSheet("background:#020617; color:#64748b; border-radius:6px; border:none;")
            bl.addLayout(bh)
            bl.addWidget(img, 1)
            self._live_labels[role] = img
            return box

        # 2 列 × 3 行整洁网格：全局/原料、RM65/RM75腕部、成品1/成品2
        cam_grid.addWidget(_make_cam_box(CameraRole.OVERVIEW), 0, 0)
        cam_grid.addWidget(_make_cam_box(CameraRole.RAW), 0, 1)
        cam_grid.addWidget(_make_cam_box(CameraRole.WRIST_RM65), 1, 0)
        cam_grid.addWidget(_make_cam_box(CameraRole.WRIST_RM75), 1, 1)
        cam_grid.addWidget(_make_cam_box(CameraRole.BREW1), 2, 0)
        cam_grid.addWidget(_make_cam_box(CameraRole.BREW2), 2, 1)
        for r_i in range(3):
            cam_grid.setRowStretch(r_i, 1)
        cam_grid.setColumnStretch(0, 1)
        cam_grid.setColumnStretch(1, 1)
        lg_l.addLayout(cam_grid, 1)

        # 3.2 右侧：原茶干茶图 + 成品茶汤图 并排定格分析
        raw_card = QFrame()
        raw_card.setObjectName("card")
        raw_l = QVBoxLayout(raw_card)
        raw_l.setContentsMargins(12, 10, 12, 10)
        raw_l.setSpacing(8)
        t_raw = QLabel("原茶干茶形态分析")
        t_raw.setObjectName("cardTitle")
        self.lbl_raw_img = QLabel("尚未拍摄原茶")
        self.lbl_raw_img.setAlignment(Qt.AlignCenter)
        self.lbl_raw_img.setMinimumSize(280, 240)
        self.lbl_raw_img.setStyleSheet("background:#020617; border-radius:8px; color:#64748b;")
        self.lbl_raw_metrics = QLabel("颗粒数：--  |  疑似碎片：--  |  圆整度：--")
        self.lbl_raw_metrics.setObjectName("kpiPill")
        self.lbl_raw_metrics.setWordWrap(True)
        raw_l.addWidget(t_raw)
        raw_l.addWidget(self.lbl_raw_img, 1)
        raw_l.addWidget(self.lbl_raw_metrics)

        brew_card = QFrame()
        brew_card.setObjectName("card")
        brew_l = QVBoxLayout(brew_card)
        brew_l.setContentsMargins(12, 10, 12, 10)
        brew_l.setSpacing(8)
        t_brew = QLabel("成品茶汤颜色与双视角定格分析")
        t_brew.setObjectName("cardTitle")

        brew_imgs_row = QHBoxLayout()
        brew_imgs_row.setSpacing(8)

        def _make_brew_box(title: str, placeholder: str) -> tuple[QFrame, QLabel]:
            box = QFrame()
            box.setStyleSheet("background:#09111f; border:1px solid #1e293b; border-radius:8px;")
            bl = QVBoxLayout(box)
            bl.setContentsMargins(6, 5, 6, 6)
            bl.setSpacing(4)
            lt = QLabel(title)
            lt.setStyleSheet("color:#94a3b8; font-size:11px; font-weight:700; border:none;")
            img = QLabel(placeholder)
            img.setAlignment(Qt.AlignCenter)
            img.setMinimumSize(180, 180)
            img.setStyleSheet("background:#020617; border-radius:6px; color:#64748b; border:none;")
            bl.addWidget(lt)
            bl.addWidget(img, 1)
            return box, img

        b1_box, self.lbl_brew_img = _make_brew_box("● 成品 1（主视角 · 色差分析）", "尚未拍摄泡好的茶")
        b2_box, self.lbl_brew2_img = _make_brew_box("● 成品 2（副视角定格）", "尚未拍摄副视角")
        brew_imgs_row.addWidget(b1_box, 1)
        brew_imgs_row.addWidget(b2_box, 1)

        self.lbl_brew_metrics = QLabel("Lab：--  |  色差 ΔE*ab：--  |  偏色：--")
        self.lbl_brew_metrics.setObjectName("kpiPill")
        self.lbl_brew_metrics.setWordWrap(True)
        brew_l.addWidget(t_brew)
        brew_l.addLayout(brew_imgs_row, 1)
        brew_l.addWidget(self.lbl_brew_metrics)

        mid_row.addWidget(live_group, 5)
        mid_row.addWidget(raw_card, 3)
        mid_row.addWidget(brew_card, 4)
        root.addLayout(mid_row, 3)

        # ---- 4. 底部：AI 审评结论 + 三样对照表 ----
        bot_row = QHBoxLayout()
        bot_row.setSpacing(14)

        ai_card = QFrame()
        ai_card.setObjectName("card")
        ai_l = QVBoxLayout(ai_card)
        ai_l.setContentsMargins(16, 12, 16, 12)
        ai_l.setSpacing(8)
        ai_head = QHBoxLayout()
        t_ai = QLabel("AI (DeepSeek) 智能辅助审评报告")
        t_ai.setObjectName("cardTitle")
        self.lbl_disposition = QLabel("待审评")
        self.lbl_disposition.setStyleSheet(
            "background:#1e293b; color:#cbd5e1; padding:4px 12px; border-radius:8px; font-weight:700;"
        )
        ai_head.addWidget(t_ai)
        ai_head.addStretch()
        ai_head.addWidget(self.lbl_disposition)

        self.txt_ai_report = QTextEdit()
        self.txt_ai_report.setObjectName("aiReport")
        self.txt_ai_report.setReadOnly(True)
        self.txt_ai_report.setPlaceholderText("完成泡茶与成品拍摄后，此处将展示标准术语辅助审评报告...")
        ai_l.addLayout(ai_head)
        ai_l.addWidget(self.txt_ai_report, 1)

        cmp_card = QFrame()
        cmp_card.setObjectName("card")
        cmp_l = QVBoxLayout(cmp_card)
        cmp_l.setContentsMargins(16, 12, 16, 12)
        cmp_l.setSpacing(8)

        cmp_head = QHBoxLayout()
        cmp_head.setSpacing(8)
        t_cmp = QLabel("本轮茶样对照汇总（点击行可切换查看该茶样图像）")
        t_cmp.setObjectName("cardTitle")
        self.lbl_preview_hint = QLabel("")
        self.lbl_preview_hint.setStyleSheet(
            "background:#78350f; color:#fde68a; border:1px solid #f59e0b; border-radius:6px; "
            "padding:2px 8px; font-size:11px; font-weight:700;"
        )
        self.lbl_preview_hint.setVisible(False)
        self.btn_follow_cur = QPushButton("返回当前检测样")
        self.btn_follow_cur.setObjectName("subtleBtn")
        self.btn_follow_cur.setVisible(False)
        self.btn_follow_cur.clicked.connect(self._on_follow_current_sample)
        btn_gallery = QPushButton("同屏多图对照")
        btn_gallery.setObjectName("subtleBtn")
        btn_gallery.clicked.connect(self._open_sample_gallery)
        cmp_head.addWidget(t_cmp)
        cmp_head.addStretch()
        cmp_head.addWidget(self.lbl_preview_hint)
        cmp_head.addWidget(self.btn_follow_cur)
        cmp_head.addWidget(btn_gallery)

        self.tbl_compare = QTableWidget(0, 5)
        self.tbl_compare.setHorizontalHeaderLabels(["样号", "状态", "静泡", "整碎", "处置建议"])
        self.tbl_compare.horizontalHeader().setSectionResizeMode(QHeaderView.Stretch)
        self.tbl_compare.verticalHeader().setVisible(False)
        self.tbl_compare.setAlternatingRowColors(True)
        self.tbl_compare.setEditTriggers(QTableWidget.NoEditTriggers)
        self.tbl_compare.setSelectionBehavior(QTableWidget.SelectRows)
        self.tbl_compare.setSelectionMode(QTableWidget.SingleSelection)
        self.tbl_compare.cellClicked.connect(self._on_compare_row_clicked)
        cmp_l.addLayout(cmp_head)
        cmp_l.addWidget(self.tbl_compare, 1)

        bot_row.addWidget(ai_card, 2)
        bot_row.addWidget(cmp_card, 3)
        root.addLayout(bot_row, 2)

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
        # 点击最后一列「人工评审」按钮时由按钮自身处理，不重复触发
        if col == self.tbl_compare.columnCount() - 1:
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

    def _update_macro_stepper(self, stage: WorkflowStage) -> None:
        cur = self._stage_to_macro_index(stage)
        for idx, pill in enumerate(self._step_pills):
            if stage == WorkflowStage.COMPLETED or idx < cur:
                name = "stepDone"
            elif idx == cur and stage != WorkflowStage.IDLE:
                name = "stepActive"
            else:
                name = "stepPending"
            if pill.objectName() != name:
                pill.setObjectName(name)
                pill.style().unpolish(pill)
                pill.style().polish(pill)

    def _on_stage_changed(self, stage_val: str, stage_name: str) -> None:
        stage = WorkflowStage(stage_val)
        self.lbl_live_stage.setText(f"当前环节：{stage_name}")
        self._update_macro_stepper(stage)

        if stage not in (WorkflowStage.WAIT_WATER, WorkflowStage.WAIT_STEEP):
            short = stage_name.split("（")[0]
            self.lbl_countdown.setText(short if len(short) <= 10 else short[:10] + "…")

    def _on_countdown_updated(self, label: str, remaining: int, _total: int) -> None:
        mins, secs = divmod(max(0, remaining), 60)
        self.lbl_countdown.setText(f"{label}  {mins:02d}:{secs:02d}")

    def _refresh_live_view(self) -> None:
        for role, lbl in self._live_labels.items():
            frame = self.cam_mgr.get_frame(role)
            if frame is None:
                continue
            if role == CameraRole.WRIST_RM65:
                dets, frame = self.scanner.scan(frame, draw=True)
                if dets and dets[0].data != self._last_wrist_code:
                    self._last_wrist_code = dets[0].data
                    self.lbl_wrist_code.setText(f"码: {self._last_wrist_code}")
                    self.controller.barcode_detected.emit(self._last_wrist_code)
            pix = bgr_to_qpixmap(frame, lbl.width() - 4, lbl.height() - 4)
            if not pix.isNull():
                lbl.setPixmap(pix)

    def _refresh_all_data(self) -> None:
        active_rec = self.controller.current_record
        if active_rec is not None:
            self.lbl_sample_badge.setText(
                f"第 {self.controller.round_no} 轮 · 当前茶样：{active_rec.sample_id}（{active_rec.label}）"
            )

        view_sid = (
            self._view_sample_id
            if (self._view_sample_id and self._view_sample_id in self.controller.records)
            else self.controller.current_sample_id
        )
        is_previewing_other = bool(view_sid and view_sid != self.controller.current_sample_id)
        if is_previewing_other:
            self.lbl_preview_hint.setText(f"正在查看：{view_sid}")
            self.lbl_preview_hint.setVisible(True)
            self.btn_follow_cur.setVisible(True)
        else:
            self._view_sample_id = None
            self.lbl_preview_hint.setVisible(False)
            self.btn_follow_cur.setVisible(False)

        rec = self.controller.records.get(view_sid)
        if rec is not None:

            raw_show = (
                rec.dry_features.annotated_image_path
                if rec.dry_features and rec.dry_features.annotated_image_path
                else rec.raw_image_path
            )
            if raw_show:
                pix = load_image_to_qpixmap(raw_show, self.lbl_raw_img.width() - 8, self.lbl_raw_img.height() - 8)
                if not pix.isNull():
                    self.lbl_raw_img.setPixmap(pix)
            else:
                self.lbl_raw_img.setPixmap(load_image_to_qpixmap(""))
                self.lbl_raw_img.setText("尚未拍摄原茶")

            if rec.dry_features:
                df = rec.dry_features
                self.lbl_raw_metrics.setText(
                    f"颗粒数：{df.particle_count}   |   疑似碎片：{df.fragment_ratio_pct:.2f}%   |   圆整度：{df.avg_roundness:.2f}"
                )
            else:
                self.lbl_raw_metrics.setText("颗粒数：--   |   疑似碎片：--   |   圆整度：--")

            brew_show = (
                rec.soup_features.annotated_image_path
                if rec.soup_features and rec.soup_features.annotated_image_path
                else rec.brew_image_path
            )
            if brew_show:
                pix = load_image_to_qpixmap(brew_show, self.lbl_brew_img.width() - 8, self.lbl_brew_img.height() - 8)
                if not pix.isNull():
                    self.lbl_brew_img.setPixmap(pix)
            else:
                self.lbl_brew_img.setPixmap(load_image_to_qpixmap(""))
                self.lbl_brew_img.setText("尚未拍摄泡好的茶")

            if rec.brew2_image_path:
                pix2 = load_image_to_qpixmap(
                    rec.brew2_image_path, self.lbl_brew2_img.width() - 8, self.lbl_brew2_img.height() - 8
                )
                if not pix2.isNull():
                    self.lbl_brew2_img.setPixmap(pix2)
            else:
                self.lbl_brew2_img.setPixmap(load_image_to_qpixmap(""))
                self.lbl_brew2_img.setText("尚未拍摄副视角")

            if rec.soup_features:
                sf = rec.soup_features
                de_s = f"{sf.delta_e:.2f}" if sf.delta_e is not None else "基准"
                self.lbl_brew_metrics.setText(
                    f"Lab({sf.lab_l:.1f}, {sf.lab_a:.1f}, {sf.lab_b:.1f})   |   ΔE*ab：{de_s}   |   {sf.color_shift_desc}"
                )
            else:
                self.lbl_brew_metrics.setText("Lab：--   |   ΔE*ab：--   |   偏色：--")

            final_disp = rec.manual_disposition or (rec.ai_review.disposition if rec.ai_review else "")
            if final_disp:
                self.lbl_disposition.setText(final_disp)
                bg = "#059669" if final_disp in ("参照基准", "转人工审评", "人工确认通过") else "#d97706"
                if "超限" in final_disp or "不合格" in final_disp:
                    bg = "#dc2626"
                self.lbl_disposition.setStyleSheet(
                    f"background:{bg}; color:#ffffff; padding:4px 14px; border-radius:8px; font-weight:700;"
                )
            else:
                self.lbl_disposition.setText("待审评")
                self.lbl_disposition.setStyleSheet(
                    "background:#1e293b; color:#cbd5e1; padding:4px 14px; border-radius:8px; font-weight:700;"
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
                report_parts.append("【评茶员人工复核】\n" + " | ".join(manual_lines))
            self.txt_ai_report.setPlainText("\n\n".join(report_parts))

        # 动态构建对照表列：样号 + 状态 + 静泡 + 所有已勾选的检测规则项 + 处置建议 + 人工评审(可点击弹窗)
        focus_items = list(self.controller.config_mgr.config.rules.focus_items)
        col_headers = ["样号", "状态", "静泡"] + [
            ("整碎(碎片%)" if it == "整碎" else ("汤色(ΔE)" if it == "汤色" else it))
            for it in focus_items
        ] + ["处置建议", "人工评审"]

        if self.tbl_compare.columnCount() != len(col_headers):
            self.tbl_compare.setColumnCount(len(col_headers))
        self.tbl_compare.setHorizontalHeaderLabels(col_headers)

        recs = list(self.controller.records.values())
        self._compare_row_sids = [r.sample_id for r in recs]
        self.tbl_compare.setRowCount(len(recs))
        disp_col = len(col_headers) - 2
        review_col = len(col_headers) - 1

        for row, r in enumerate(recs):
            self.tbl_compare.setRowHeight(row, 42)
            steep_s = f"{r.steep_actual_s:.0f}s" if r.steep_actual_s > 0 else "--"
            short_status = "已完成" if "完成" in r.status else ("待检测" if r.status == "待检测" else "进行中")
            disp_s = r.manual_disposition or (r.ai_review.disposition if r.ai_review else "待审评")

            vals = [
                f"{r.sample_id} ({'参照' if r.is_reference else '盲样'})",
                short_status,
                steep_s,
            ]
            for it in focus_items:
                vals.append(self._format_rule_cell(r, it))
            vals.append(disp_s)

            for col, val in enumerate(vals):
                item = QTableWidgetItem(val)
                item.setTextAlignment(Qt.AlignCenter)
                if col == disp_col and disp_s != "待审评":
                    if disp_s in ("参照基准", "转人工审评", "人工确认通过"):
                        item.setForeground(QColor("#34d399"))
                    elif "超限" in disp_s or "不合格" in disp_s:
                        item.setForeground(QColor("#f87171"))
                    else:
                        item.setForeground(QColor("#fbbf24"))
                self.tbl_compare.setItem(row, col, item)

            # 最后一列：可点击「待评审 / 已评审」按钮，弹窗查看/输入/修改人工评审
            btn_rev = QPushButton("已评审" if r.manual_reviewed else "待评审")
            btn_rev.setCursor(Qt.PointingHandCursor)
            if r.manual_reviewed:
                btn_rev.setStyleSheet(
                    "QPushButton { background:#065f46; color:#a7f3d0; border:1px solid #10b981; "
                    "border-radius:6px; padding:4px 10px; font-weight:700; }"
                    "QPushButton:hover { background:#047857; color:#ffffff; }"
                )
            else:
                btn_rev.setStyleSheet(
                    "QPushButton { background:#1e293b; color:#fbbf24; border:1px solid #d97706; "
                    "border-radius:6px; padding:4px 10px; font-weight:700; }"
                    "QPushButton:hover { background:#b45309; color:#ffffff; }"
                )
            btn_rev.clicked.connect(lambda _=False, sid=r.sample_id: self._open_manual_review(sid))
            cell_box = QWidget()
            cl = QHBoxLayout(cell_box)
            cl.setContentsMargins(6, 4, 6, 4)
            cl.addWidget(btn_rev)
            self.tbl_compare.setCellWidget(row, review_col, cell_box)

        # 高亮当前正在展示图像的茶样行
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
        """按勾选的检测规则项返回该茶样在对照表中的简明显示值。"""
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
            if r.is_reference:
                return f"基准(L{sf.lab_l:.0f})"
            if sf.delta_e is not None:
                return f"ΔE {sf.delta_e:.2f}"
            return f"L{sf.lab_l:.0f}"
        if rule_name == "叶底":
            if not sf:
                return "--"
            return sf.leaf_base_desc or "待人工"
        if rule_name == "香气":
            return r.manual_aroma or ("待人工审评" if (df or sf) else "--")
        if rule_name == "滋味":
            return r.manual_taste or ("待人工审评" if (df or sf) else "--")
        return "--"

    def toggle_fullscreen(self) -> None:
        if self.isFullScreen():
            self.showNormal()
        else:
            self.showFullScreen()

    def keyPressEvent(self, event) -> None:
        if event.key() == Qt.Key_F11:
            self.toggle_fullscreen()
        elif event.key() == Qt.Key_Escape and self.isFullScreen():
            self.showNormal()
        else:
            super().keyPressEvent(event)
