"""显示 UI 窗口（面向观众与评委的大屏/智慧屏展示端 — 清爽高对比视觉布局）。"""

from __future__ import annotations

from typing import List
from qtpy.QtCore import Qt, QTimer
from qtpy.QtGui import QColor
from qtpy.QtWidgets import (
    QFrame,
    QHBoxLayout,
    QHeaderView,
    QLabel,
    QMainWindow,
    QPushButton,
    QTableWidget,
    QTableWidgetItem,
    QTextEdit,
    QVBoxLayout,
    QWidget,
)

from tea_review_robot.config.models import CameraRole
from tea_review_robot.ui.styles import DISPLAY_UI_STYLE, bgr_to_qpixmap, load_image_to_qpixmap
from tea_review_robot.vision.camera_manager import CameraManager
from tea_review_robot.workflow.controller import WorkflowController, WorkflowStage


class DisplayWindow(QMainWindow):
    """观众大屏展示窗口：5段式清晰步骤条、实时画面、原茶/茶汤对照、AI 审评与 R/A/B 汇总表。"""

    MACRO_STEPS = [
        "1. 原茶拍摄与分析",
        "2. 臂1 识码与投茶",
        "3. 臂2 注水与静泡",
        "4. 成品茶汤拍摄",
        "5. AI 智能审评",
    ]

    def __init__(self, controller: WorkflowController, cam_mgr: CameraManager):
        super().__init__()
        self.controller = controller
        self.cam_mgr = cam_mgr
        self._active_live_role = CameraRole.RAW

        self.setWindowTitle("珠茶智能辅助审评机器人 — 智慧屏展示端")
        self.resize(1380, 840)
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

        # ---- 3. 中部三栏视觉展示 ----
        mid_row = QHBoxLayout()
        mid_row.setSpacing(14)

        # 3.1 实时工位画面
        live_card = QFrame()
        live_card.setObjectName("card")
        live_l = QVBoxLayout(live_card)
        live_l.setContentsMargins(14, 12, 14, 12)
        live_l.setSpacing(10)

        live_top = QHBoxLayout()
        self.lbl_live_title = QLabel("实时工位画面 · 原料摄像头")
        self.lbl_live_title.setObjectName("cardTitle")
        live_top.addWidget(self.lbl_live_title)
        live_top.addStretch()
        for label_txt, role in (("原茶", CameraRole.RAW), ("腕部", CameraRole.WRIST), ("成品", CameraRole.BREW)):
            b = QPushButton(label_txt)
            b.setObjectName("subtleBtn")
            b.clicked.connect(lambda _=False, r=role: self._switch_live_role(r))
            live_top.addWidget(b)

        self.lbl_live_img = QLabel("等待视频流...")
        self.lbl_live_img.setAlignment(Qt.AlignCenter)
        self.lbl_live_img.setMinimumSize(360, 260)
        self.lbl_live_img.setStyleSheet("background:#020617; border-radius:8px; color:#64748b;")
        self.lbl_live_stage = QLabel("当前状态：就绪 / 等待开始")
        self.lbl_live_stage.setObjectName("kpiPill")
        live_l.addLayout(live_top)
        live_l.addWidget(self.lbl_live_img, 1)
        live_l.addWidget(self.lbl_live_stage)

        # 3.2 原茶干茶图
        raw_card = QFrame()
        raw_card.setObjectName("card")
        raw_l = QVBoxLayout(raw_card)
        raw_l.setContentsMargins(14, 12, 14, 12)
        raw_l.setSpacing(10)
        t_raw = QLabel("原茶干茶形态分析")
        t_raw.setObjectName("cardTitle")
        self.lbl_raw_img = QLabel("尚未拍摄原茶")
        self.lbl_raw_img.setAlignment(Qt.AlignCenter)
        self.lbl_raw_img.setMinimumSize(360, 260)
        self.lbl_raw_img.setStyleSheet("background:#020617; border-radius:8px; color:#64748b;")
        self.lbl_raw_metrics = QLabel("颗粒数：--  |  疑似碎片：--  |  圆整度：--")
        self.lbl_raw_metrics.setObjectName("kpiPill")
        raw_l.addWidget(t_raw)
        raw_l.addWidget(self.lbl_raw_img, 1)
        raw_l.addWidget(self.lbl_raw_metrics)

        # 3.3 泡好茶汤图
        brew_card = QFrame()
        brew_card.setObjectName("card")
        brew_l = QVBoxLayout(brew_card)
        brew_l.setContentsMargins(14, 12, 14, 12)
        brew_l.setSpacing(10)
        t_brew = QLabel("成品茶汤颜色与色差分析")
        t_brew.setObjectName("cardTitle")
        self.lbl_brew_img = QLabel("尚未拍摄泡好的茶")
        self.lbl_brew_img.setAlignment(Qt.AlignCenter)
        self.lbl_brew_img.setMinimumSize(360, 260)
        self.lbl_brew_img.setStyleSheet("background:#020617; border-radius:8px; color:#64748b;")
        self.lbl_brew_metrics = QLabel("Lab：--  |  色差 ΔE*ab：--  |  偏色：--")
        self.lbl_brew_metrics.setObjectName("kpiPill")
        brew_l.addWidget(t_brew)
        brew_l.addWidget(self.lbl_brew_img, 1)
        brew_l.addWidget(self.lbl_brew_metrics)

        mid_row.addWidget(live_card, 1)
        mid_row.addWidget(raw_card, 1)
        mid_row.addWidget(brew_card, 1)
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
        t_cmp = QLabel("本轮茶样对照汇总（以成交样 R 为基准）")
        t_cmp.setObjectName("cardTitle")
        self.tbl_compare = QTableWidget(0, 7)
        self.tbl_compare.setHorizontalHeaderLabels(
            ["样号", "当前状态", "识码", "碎片占比", "静泡", "色差 ΔE", "处置建议"]
        )
        self.tbl_compare.horizontalHeader().setSectionResizeMode(QHeaderView.Stretch)
        self.tbl_compare.verticalHeader().setVisible(False)
        self.tbl_compare.setAlternatingRowColors(True)
        self.tbl_compare.setEditTriggers(QTableWidget.NoEditTriggers)
        cmp_l.addWidget(t_cmp)
        cmp_l.addWidget(self.tbl_compare, 1)

        bot_row.addWidget(ai_card, 2)
        bot_row.addWidget(cmp_card, 3)
        root.addLayout(bot_row, 2)

    def _connect_signals(self) -> None:
        self.controller.stage_changed.connect(self._on_stage_changed)
        self.controller.sample_changed.connect(lambda _: self._refresh_all_data())
        self.controller.records_updated.connect(self._refresh_all_data)
        self.controller.countdown_updated.connect(self._on_countdown_updated)
        self.controller.raw_image_updated.connect(lambda _r, _a: self._refresh_all_data())
        self.controller.brew_image_updated.connect(lambda _b, _a: self._refresh_all_data())

    def _switch_live_role(self, role: CameraRole) -> None:
        self._active_live_role = role
        self.lbl_live_title.setText(f"实时工位画面 · {role.display_name}")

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

        if stage in (WorkflowStage.ASK_RAW_CAPTURE, WorkflowStage.CONFIRM_RAW_IMAGE):
            self._switch_live_role(CameraRole.RAW)
        elif stage == WorkflowStage.ARM1_RUNNING:
            self._switch_live_role(CameraRole.WRIST)
        elif stage in (WorkflowStage.ARM2_OBSERVE_RUNNING, WorkflowStage.ASK_BREW_CAPTURE, WorkflowStage.CONFIRM_BREW_IMAGE):
            self._switch_live_role(CameraRole.BREW)

        if stage not in (WorkflowStage.WAIT_WATER, WorkflowStage.WAIT_STEEP):
            short = stage_name.split("（")[0]
            self.lbl_countdown.setText(short if len(short) <= 10 else short[:10] + "…")

    def _on_countdown_updated(self, label: str, remaining: int, _total: int) -> None:
        mins, secs = divmod(max(0, remaining), 60)
        self.lbl_countdown.setText(f"{label}  {mins:02d}:{secs:02d}")

    def _refresh_live_view(self) -> None:
        frame = self.cam_mgr.get_frame(self._active_live_role)
        if frame is not None:
            pix = bgr_to_qpixmap(frame, self.lbl_live_img.width() - 8, self.lbl_live_img.height() - 8)
            if not pix.isNull():
                self.lbl_live_img.setPixmap(pix)

    def _refresh_all_data(self) -> None:
        rec = self.controller.current_record
        if rec is not None:
            self.lbl_sample_badge.setText(f"第 {self.controller.round_no} 轮 · 当前茶样：{rec.sample_id}（{rec.label}）")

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

            if rec.soup_features:
                sf = rec.soup_features
                de_s = f"{sf.delta_e:.2f}" if sf.delta_e is not None else "基准"
                self.lbl_brew_metrics.setText(
                    f"Lab({sf.lab_l:.1f}, {sf.lab_a:.1f}, {sf.lab_b:.1f})   |   ΔE*ab：{de_s}   |   {sf.color_shift_desc}"
                )
            else:
                self.lbl_brew_metrics.setText("Lab：--   |   ΔE*ab：--   |   偏色：--")

            if rec.ai_review:
                ar = rec.ai_review
                self.lbl_disposition.setText(ar.disposition)
                bg = "#059669" if ar.disposition in ("参照基准", "转人工审评") else "#d97706"
                if "超限" in ar.disposition:
                    bg = "#dc2626"
                self.lbl_disposition.setStyleSheet(
                    f"background:{bg}; color:#ffffff; padding:4px 14px; border-radius:8px; font-weight:700;"
                )
                self.txt_ai_report.setPlainText(ar.detailed_report)
            else:
                self.lbl_disposition.setText("待审评")
                self.lbl_disposition.setStyleSheet(
                    "background:#1e293b; color:#cbd5e1; padding:4px 14px; border-radius:8px; font-weight:700;"
                )
                self.txt_ai_report.setPlainText("")

        recs = list(self.controller.records.values())
        self.tbl_compare.setRowCount(len(recs))
        for row, r in enumerate(recs):
            self.tbl_compare.setRowHeight(row, 40)
            frag_s = f"{r.dry_features.fragment_ratio_pct:.2f}%" if r.dry_features else "--"
            steep_s = f"{r.steep_actual_s:.0f}s" if r.steep_actual_s > 0 else "--"
            if r.soup_features:
                de_s = "基准" if r.is_reference else (f"{r.soup_features.delta_e:.2f}" if r.soup_features.delta_e is not None else "--")
            else:
                de_s = "--"
            disp_s = r.ai_review.disposition if r.ai_review else "待审评"
            vals = [
                f"{r.sample_id} ({'参照' if r.is_reference else '盲样'})",
                r.status,
                r.scanned_code or "--",
                frag_s,
                steep_s,
                de_s,
                disp_s,
            ]
            for col, val in enumerate(vals):
                item = QTableWidgetItem(val)
                item.setTextAlignment(Qt.AlignCenter)
                if col == 6 and r.ai_review:
                    if r.ai_review.disposition in ("参照基准", "转人工审评"):
                        item.setForeground(QColor("#34d399"))
                    elif "超限" in r.ai_review.disposition:
                        item.setForeground(QColor("#f87171"))
                    else:
                        item.setForeground(QColor("#fbbf24"))
                self.tbl_compare.setItem(row, col, item)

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
