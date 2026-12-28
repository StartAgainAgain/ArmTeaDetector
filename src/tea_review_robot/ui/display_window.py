"""显示 UI 窗口（面向观众与评委的大屏/智慧屏展示端，与控制 UI 分屏运行）。"""

from __future__ import annotations

from qtpy.QtCore import Qt, QTimer
from qtpy.QtWidgets import (
    QFrame,
    QHBoxLayout,
    QHeaderView,
    QLabel,
    QMainWindow,
    QProgressBar,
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
    """观众大屏展示窗口：实时画面、流程进度、倒计时、原茶/茶汤对照、AI 审评与 R/A/B 汇总表。"""

    def __init__(self, controller: WorkflowController, cam_mgr: CameraManager):
        super().__init__()
        self.controller = controller
        self.cam_mgr = cam_mgr
        self._active_live_role = CameraRole.RAW

        self.setWindowTitle("珠茶智能辅助审评机器人 — 智慧屏展示端")
        self.resize(1360, 820)
        self.setStyleSheet(DISPLAY_UI_STYLE)

        self._build_ui()
        self._connect_signals()

        self._live_timer = QTimer(self)
        self._live_timer.timeout.connect(self._refresh_live_view)
        self._live_timer.start(100)  # 10Hz 平滑刷新大屏实时画面

        self._refresh_all_data()

    def _build_ui(self) -> None:
        central = QWidget()
        self.setCentralWidget(central)
        root = QVBoxLayout(central)
        root.setContentsMargins(14, 12, 14, 12)
        root.setSpacing(12)

        # ---- 1. 顶部横幅 ----
        header = QFrame()
        header.setObjectName("headerBar")
        h_layout = QHBoxLayout(header)
        h_layout.setContentsMargins(16, 10, 16, 10)

        self.lbl_title = QLabel("珠茶智能辅助审评机器人系统")
        self.lbl_title.setObjectName("titleLabel")

        self.lbl_sample_badge = QLabel("第 1 轮 | 当前茶样：R")
        self.lbl_sample_badge.setObjectName("sampleBadge")

        self.lbl_countdown = QLabel("状态：就绪")
        self.lbl_countdown.setObjectName("countdownLabel")

        self.btn_fullscreen = QPushButton("全屏 (F11)")
        self.btn_fullscreen.clicked.connect(self.toggle_fullscreen)

        h_layout.addWidget(self.lbl_title)
        h_layout.addStretch()
        h_layout.addWidget(self.lbl_sample_badge)
        h_layout.addSpacing(12)
        h_layout.addWidget(self.lbl_countdown)
        h_layout.addSpacing(8)
        h_layout.addWidget(self.btn_fullscreen)
        root.addWidget(header)

        # ---- 2. 流程进度条 ----
        prog_row = QHBoxLayout()
        self.lbl_stage = QLabel("当前阶段：就绪 / 选择茶样")
        self.lbl_stage.setObjectName("stageLabel")
        self.progress_bar = QProgressBar()
        self.progress_bar.setRange(0, 13)
        self.progress_bar.setValue(0)
        prog_row.addWidget(self.lbl_stage, 2)
        prog_row.addWidget(self.progress_bar, 3)
        root.addLayout(prog_row)

        # ---- 3. 中部三栏视觉展示 ----
        mid_row = QHBoxLayout()
        mid_row.setSpacing(12)

        # 3.1 实时镜头
        live_card = QFrame()
        live_card.setObjectName("card")
        live_l = QVBoxLayout(live_card)
        live_top = QHBoxLayout()
        self.lbl_live_title = QLabel("实时工位画面（原料摄像头）")
        self.lbl_live_title.setObjectName("cardTitle")
        btn_raw_v = QPushButton("原茶")
        btn_wrist_v = QPushButton("腕部")
        btn_brew_v = QPushButton("成品")
        btn_raw_v.clicked.connect(lambda: self._switch_live_role(CameraRole.RAW))
        btn_wrist_v.clicked.connect(lambda: self._switch_live_role(CameraRole.WRIST))
        btn_brew_v.clicked.connect(lambda: self._switch_live_role(CameraRole.BREW))
        live_top.addWidget(self.lbl_live_title)
        live_top.addStretch()
        live_top.addWidget(btn_raw_v)
        live_top.addWidget(btn_wrist_v)
        live_top.addWidget(btn_brew_v)

        self.lbl_live_img = QLabel("等待视频流...")
        self.lbl_live_img.setAlignment(Qt.AlignCenter)
        self.lbl_live_img.setMinimumSize(360, 260)
        self.lbl_live_img.setStyleSheet("background:#020617; border-radius:6px;")
        live_l.addLayout(live_top)
        live_l.addWidget(self.lbl_live_img, 1)

        # 3.2 原茶干茶图 + 指标
        raw_card = QFrame()
        raw_card.setObjectName("card")
        raw_l = QVBoxLayout(raw_card)
        t_raw = QLabel("原茶干茶图像与形态分析")
        t_raw.setObjectName("cardTitle")
        self.lbl_raw_img = QLabel("尚未拍摄原茶")
        self.lbl_raw_img.setAlignment(Qt.AlignCenter)
        self.lbl_raw_img.setMinimumSize(360, 240)
        self.lbl_raw_img.setStyleSheet("background:#020617; border-radius:6px;")
        self.lbl_raw_metrics = QLabel("颗粒数：-- | 疑似碎片占比：-- | 圆整度：--")
        self.lbl_raw_metrics.setObjectName("metricLabel")
        self.lbl_raw_metrics.setWordWrap(True)
        raw_l.addWidget(t_raw)
        raw_l.addWidget(self.lbl_raw_img, 1)
        raw_l.addWidget(self.lbl_raw_metrics)

        # 3.3 泡好茶汤图 + 指标
        brew_card = QFrame()
        brew_card.setObjectName("card")
        brew_l = QVBoxLayout(brew_card)
        t_brew = QLabel("成品茶汤图像与色差分析")
        t_brew.setObjectName("cardTitle")
        self.lbl_brew_img = QLabel("尚未拍摄泡好的茶")
        self.lbl_brew_img.setAlignment(Qt.AlignCenter)
        self.lbl_brew_img.setMinimumSize(360, 240)
        self.lbl_brew_img.setStyleSheet("background:#020617; border-radius:6px;")
        self.lbl_brew_metrics = QLabel("CIE Lab：-- | 相对色差 ΔE*ab：-- | 偏色：--")
        self.lbl_brew_metrics.setObjectName("metricLabel")
        self.lbl_brew_metrics.setWordWrap(True)
        brew_l.addWidget(t_brew)
        brew_l.addWidget(self.lbl_brew_img, 1)
        brew_l.addWidget(self.lbl_brew_metrics)

        mid_row.addWidget(live_card, 1)
        mid_row.addWidget(raw_card, 1)
        mid_row.addWidget(brew_card, 1)
        root.addLayout(mid_row, 3)

        # ---- 4. 底部：AI 审评结论 + R/A/B 三样对照表 ----
        bot_row = QHBoxLayout()
        bot_row.setSpacing(12)

        ai_card = QFrame()
        ai_card.setObjectName("card")
        ai_l = QVBoxLayout(ai_card)
        ai_head = QHBoxLayout()
        t_ai = QLabel("AI (DeepSeek) 智能辅助审评报告")
        t_ai.setObjectName("cardTitle")
        self.lbl_disposition = QLabel("待审评")
        self.lbl_disposition.setStyleSheet(
            "background:#334155; color:#f8fafc; padding:3px 10px; border-radius:6px; font-weight:bold;"
        )
        ai_head.addWidget(t_ai)
        ai_head.addStretch()
        ai_head.addWidget(self.lbl_disposition)

        self.txt_ai_report = QTextEdit()
        self.txt_ai_report.setObjectName("aiReport")
        self.txt_ai_report.setReadOnly(True)
        self.txt_ai_report.setPlaceholderText("完成泡茶与成品拍摄后，此处自动展示 DeepSeek 标准术语辅助审评结论...")
        ai_l.addLayout(ai_head)
        ai_l.addWidget(self.txt_ai_report, 1)

        cmp_card = QFrame()
        cmp_card.setObjectName("card")
        cmp_l = QVBoxLayout(cmp_card)
        t_cmp = QLabel("本轮茶样三样对照汇总（以成交样 R 为参照）")
        t_cmp.setObjectName("cardTitle")
        self.tbl_compare = QTableWidget(0, 7)
        self.tbl_compare.setHorizontalHeaderLabels(
            ["样号", "状态", "识码", "碎片占比", "静泡(秒)", "相对色差 ΔE", "处置建议"]
        )
        self.tbl_compare.horizontalHeader().setSectionResizeMode(QHeaderView.Stretch)
        self.tbl_compare.verticalHeader().setVisible(False)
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
        self.lbl_live_title.setText(f"实时工位画面（{role.display_name}）")

    def _on_stage_changed(self, stage_val: str, stage_name: str) -> None:
        stage = WorkflowStage(stage_val)
        self.lbl_stage.setText(f"当前阶段：{stage_name}")
        self.progress_bar.setValue(stage.step_index)

        # 自动切换最贴合当前阶段的实时镜头
        if stage in (WorkflowStage.ASK_RAW_CAPTURE, WorkflowStage.CONFIRM_RAW_IMAGE):
            self._switch_live_role(CameraRole.RAW)
        elif stage in (WorkflowStage.ARM1_RUNNING,):
            self._switch_live_role(CameraRole.WRIST)
        elif stage in (WorkflowStage.ARM2_OBSERVE_RUNNING, WorkflowStage.ASK_BREW_CAPTURE, WorkflowStage.CONFIRM_BREW_IMAGE):
            self._switch_live_role(CameraRole.BREW)

        if stage not in (WorkflowStage.WAIT_WATER, WorkflowStage.WAIT_STEEP):
            self.lbl_countdown.setText(f"状态：{stage_name.split(' ')[0]}")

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
            self.lbl_sample_badge.setText(f"第 {self.controller.round_no} 轮 | 当前茶样：{rec.sample_id}（{rec.label}）")

            # 原茶图与指标
            raw_show = (rec.dry_features.annotated_image_path if rec.dry_features and rec.dry_features.annotated_image_path else rec.raw_image_path)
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
                    f"颗粒数：{df.particle_count} | 疑似碎片占比：{df.fragment_ratio_pct:.2f}% | 圆整度：{df.avg_roundness:.2f}"
                )
            else:
                self.lbl_raw_metrics.setText("颗粒数：-- | 疑似碎片占比：-- | 圆整度：--")

            # 泡好茶图与指标
            brew_show = (rec.soup_features.annotated_image_path if rec.soup_features and rec.soup_features.annotated_image_path else rec.brew_image_path)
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
                    f"CIE Lab：({sf.lab_l:.1f}, {sf.lab_a:.1f}, {sf.lab_b:.1f}) | 相对色差 ΔE*ab：{de_s} | {sf.color_shift_desc}"
                )
            else:
                self.lbl_brew_metrics.setText("CIE Lab：-- | 相对色差 ΔE*ab：-- | 偏色：--")

            # AI 报告
            if rec.ai_review:
                ar = rec.ai_review
                self.lbl_disposition.setText(ar.disposition)
                bg = "#059669" if ar.disposition in ("参照基准", "转人工审评") else "#d97706"
                if "超限" in ar.disposition:
                    bg = "#dc2626"
                self.lbl_disposition.setStyleSheet(
                    f"background:{bg}; color:#ffffff; padding:3px 10px; border-radius:6px; font-weight:bold;"
                )
                self.txt_ai_report.setPlainText(ar.detailed_report)
            else:
                self.lbl_disposition.setText("待审评")
                self.lbl_disposition.setStyleSheet(
                    "background:#334155; color:#f8fafc; padding:3px 10px; border-radius:6px; font-weight:bold;"
                )
                self.txt_ai_report.setPlainText("")

        # 更新三样对照表
        recs = list(self.controller.records.values())
        self.tbl_compare.setRowCount(len(recs))
        for row, r in enumerate(recs):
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
