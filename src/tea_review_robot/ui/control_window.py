"""控制 UI 窗口（操作端 — 清爽卡片式分步引导 + 录制模式切换 + 3路 D405 实时预览）。"""

from __future__ import annotations

from typing import Dict, List
import copy
import threading
import time

from qtpy.QtCore import Qt, QTimer
from qtpy.QtWidgets import (
    QCheckBox,
    QComboBox,
    QDoubleSpinBox,
    QFileDialog,
    QFormLayout,
    QFrame,
    QGridLayout,
    QGroupBox,
    QHBoxLayout,
    QHeaderView,
    QInputDialog,
    QLabel,
    QLineEdit,
    QListWidget,
    QMainWindow,
    QMessageBox,
    QPlainTextEdit,
    QPushButton,
    QScrollArea,
    QSlider,
    QSpinBox,
    QSplitter,
    QStackedWidget,
    QTableWidget,
    QTableWidgetItem,
    QTabWidget,
    QTextEdit,
    QVBoxLayout,
    QWidget,
)

from tea_review_robot.config.models import (
    ArmId,
    CameraRole,
    EndEffectorType,
    OperationSlot,
    StepType,
    Trajectory,
    TrajectoryMode,
    TrajectoryStep,
)
from tea_review_robot.config.settings import ConfigManager
from tea_review_robot.robot.arm_driver import DualArmManager
from tea_review_robot.robot.trajectory_manager import TrajectoryManager
from tea_review_robot.ui.display_window import DisplayWindow
from tea_review_robot.ui.hud_widgets import (
    ROLE_A_HEX,
    ROLE_B_HEX,
    ROLE_C_HEX,
    ArmTelemetryWidget,
    BionicHandWidget,
    CircularCountdownWidget,
    DualArmDigitalTwinWidget,
    HudCard,
    HudGridBackdrop,
    RoleRelayBar,
    make_hud_header,
)
from tea_review_robot.ui.styles import CONTROL_UI_STYLE, bgr_to_qpixmap
from tea_review_robot.ui.water_roi_dialog import WaterRoiDialog
from tea_review_robot.vision.barcode_scanner import BarcodeScanner
from tea_review_robot.vision.camera_manager import (
    CameraManager,
    list_connected_d405_devices,
    list_connected_usb_cameras,
)
from tea_review_robot.workflow.controller import WorkflowController, WorkflowStage


class ControlWindow(QMainWindow):
    """操作端控制窗口。"""

    def __init__(
        self,
        config_mgr: ConfigManager,
        arm_mgr: DualArmManager,
        traj_mgr: TrajectoryManager,
        cam_mgr: CameraManager,
        scanner: BarcodeScanner,
        controller: WorkflowController,
        display_win: DisplayWindow,
    ):
        super().__init__()
        self.config_mgr = config_mgr
        self.arm_mgr = arm_mgr
        self.traj_mgr = traj_mgr
        self.cam_mgr = cam_mgr
        self.scanner = scanner
        self.controller = controller
        self.display_win = display_win

        self._wp_steps: List[TrajectoryStep] = []
        self._last_wrist_code: str = ""
        self._hand_slider_suppress = False
        self._hand_follow_timer = QTimer(self)
        self._hand_follow_timer.setSingleShot(True)
        self._hand_follow_timer.setInterval(120)
        self._hand_follow_timer.timeout.connect(self._on_hand_slider_commit)

        self.setWindowTitle("珠茶智能辅助审评机器人 — 控制终端")
        self.resize(1460, 880)
        self.setStyleSheet(CONTROL_UI_STYLE)

        self._build_ui()
        self._connect_signals()
        self._refresh_sample_combos()
        self._refresh_trajectory_list()
        self._refresh_binding_table()
        self._load_settings_to_ui()
        self._sync_stage_view(self.controller.stage)

        self._ui_timer = QTimer(self)
        self._ui_timer.timeout.connect(self._on_ui_tick)
        self._ui_timer.start(120)

    # ==================================================================
    # 整体骨架
    # ==================================================================
    def _build_ui(self) -> None:
        central = HudGridBackdrop()
        self.setCentralWidget(central)
        root = QVBoxLayout(central)
        root.setContentsMargins(12, 10, 12, 10)
        root.setSpacing(10)

        # ---- 1. 顶部深空科幻导航指挥栏 ----
        nav = QFrame()
        nav.setObjectName("topNavBar")
        nav_l = QHBoxLayout(nav)
        nav_l.setContentsMargins(14, 8, 14, 8)
        nav_l.setSpacing(10)

        brand = QLabel("◈ 珠茶审评 · 具身智能控制终端")
        brand.setObjectName("navBrand")

        self.lbl_arm1_status = QLabel("● 1号臂 RM65: 检测中")
        self.lbl_arm1_status.setObjectName("statusPillOff")
        self.lbl_arm2_status = QLabel("● 2号臂 RM75: 检测中")
        self.lbl_arm2_status.setObjectName("statusPillOff")
        self.lbl_cam_status = QLabel("● 相机: 0/6")
        self.lbl_cam_status.setObjectName("statusPillInfo")
        self.lbl_wrist_code = QLabel("识码: --")
        self.lbl_wrist_code.setObjectName("statusPillInfo")

        btn_connect = QPushButton("连接双臂")
        btn_connect.setObjectName("btnSuccess")
        btn_connect.clicked.connect(self._on_connect_arms)

        btn_home = QPushButton("回初始位")
        btn_home.setObjectName("btnGhost")
        btn_home.clicked.connect(self.controller.move_arms_to_home)

        btn_clear_err = QPushButton("清报错")
        btn_clear_err.setObjectName("btnGhost")
        btn_clear_err.clicked.connect(self._on_clear_errors)

        btn_wrist_snap = QPushButton("腕部拍照")
        btn_wrist_snap.setObjectName("btnGhost")
        btn_wrist_snap.clicked.connect(self._on_manual_wrist_snapshot)

        btn_show_disp = QPushButton("大屏窗口")
        btn_show_disp.setObjectName("btnGhost")
        btn_show_disp.clicked.connect(self._on_show_display_window)

        btn_estop = QPushButton("🛑 紧急停止")
        btn_estop.setObjectName("btnDanger")
        btn_estop.clicked.connect(self.controller.emergency_stop)

        nav_l.addWidget(brand)
        nav_l.addWidget(self.lbl_arm1_status)
        nav_l.addWidget(self.lbl_arm2_status)
        nav_l.addWidget(self.lbl_cam_status)
        nav_l.addWidget(self.lbl_wrist_code)
        nav_l.addStretch()
        nav_l.addWidget(btn_connect)
        nav_l.addWidget(btn_home)
        nav_l.addWidget(btn_clear_err)
        nav_l.addWidget(btn_wrist_snap)
        nav_l.addWidget(btn_show_disp)
        nav_l.addWidget(btn_estop)
        root.addWidget(nav)

        # ---- 2. 主体工作区：左侧科幻任务导航舱 + 右侧全宽核心工位 ----
        body_row = QHBoxLayout()
        body_row.setSpacing(10)

        rail = HudCard(accent=ROLE_B_HEX, corner_len=12, animated_chase=False)
        rail.setFixedWidth(226)
        rl = QVBoxLayout(rail)
        rl.setContentsMargins(10, 12, 10, 12)
        rl.setSpacing(7)

        rail_hdr = QLabel("◈ 任务站导航")
        rail_hdr.setStyleSheet("color:#00f0ff; font-size:12px; font-weight:800; letter-spacing:1px;")
        rl.addWidget(rail_hdr)

        self._nav_station_btns: List[QPushButton] = []
        station_specs = [
            ("▶ 主流程协同舱\n   A · C · B 实时接力", 0),
            ("◈ 双臂示教工坊\n   角色 C · 灵巧手/路径", 1),
            ("✦ 规则视觉中枢\n   角色 A/B · 规则/相机", 2),
        ]
        for text, tab_idx in station_specs:
            b = QPushButton(text)
            b.setObjectName("navStationBtn")
            b.setCursor(Qt.PointingHandCursor)
            b.setProperty("active", "true" if tab_idx == 0 else "false")
            b.clicked.connect(lambda _=False, i=tab_idx: self._switch_station(i))
            self._nav_station_btns.append(b)
            rl.addWidget(b)

        rl.addSpacing(4)
        role_card = QFrame()
        role_card.setStyleSheet("background:#040b18; border:1px solid #183056; border-radius:7px;")
        rcl = QVBoxLayout(role_card)
        rcl.setContentsMargins(9, 7, 9, 7)
        rcl.setSpacing(5)
        rt = QLabel("◈ 三角色战位色标")
        rt.setStyleSheet("color:#94a3b8; font-size:10px; font-weight:800; border:none;")
        rcl.addWidget(rt)
        for badge_txt, col_hex in (
            ("● 角色 A · 评茶规范/终审", ROLE_A_HEX),
            ("● 角色 C · 双臂控制/示教", ROLE_C_HEX),
            ("● 角色 B · 6路视觉/AI审评", ROLE_B_HEX),
        ):
            lb = QLabel(badge_txt)
            lb.setStyleSheet(f"color:{col_hex}; font-size:11px; font-weight:700; border:none;")
            rcl.addWidget(lb)
        rl.addWidget(role_card)
        rl.addStretch()

        btn_rail_disp = QPushButton("⊞ 唤醒智慧大屏")
        btn_rail_disp.setObjectName("btnGhost")
        btn_rail_disp.setFixedHeight(34)
        btn_rail_disp.clicked.connect(self._on_show_display_window)
        btn_rail_estop = QPushButton("■ 紧急停止")
        btn_rail_estop.setObjectName("btnDanger")
        btn_rail_estop.setFixedHeight(38)
        btn_rail_estop.clicked.connect(self.controller.emergency_stop)
        rl.addWidget(btn_rail_disp)
        rl.addWidget(btn_rail_estop)

        self.tabs = QTabWidget()
        self.tabs.tabBar().hide()
        self.tabs.addTab(self._build_workflow_tab(), "⚡ 主流程协同控制（A/B/C 接力）")
        self.tabs.addTab(self._build_trajectory_tab(), "🦾 双臂示教与路径工坊（角色 C）")
        self.tabs.addTab(self._build_settings_tab(), "🔬 审评规则与视觉配置（角色 A / B）")
        self.tabs.currentChanged.connect(self._sync_station_buttons)

        body_row.addWidget(rail)
        body_row.addWidget(self.tabs, 1)
        root.addLayout(body_row, 1)

    def _switch_station(self, idx: int) -> None:
        self.tabs.setCurrentIndex(idx)

    def _sync_station_buttons(self, idx: int) -> None:
        for i, btn in enumerate(self._nav_station_btns):
            btn.setProperty("active", "true" if i == idx else "false")
            btn.style().unpolish(btn)
            btn.style().polish(btn)

    # ------------------------------------------------------------------
    # Tab 1: 流程控制（三角色接力 + 分步引导卡片）
    # ------------------------------------------------------------------
    def _build_workflow_tab(self) -> QWidget:
        w = QWidget()
        layout = QVBoxLayout(w)
        layout.setContentsMargins(2, 4, 2, 2)
        layout.setSpacing(10)

        # 0) 三角色实时接力舱（与智慧屏同步点亮）
        self.role_relay_bar = RoleRelayBar(compact=True)
        layout.addWidget(self.role_relay_bar)

        # 1) 顶部茶样选择卡片（角色 A）
        card_sample = HudCard(accent=ROLE_A_HEX, corner_len=10)
        sl = QHBoxLayout(card_sample)
        sl.setContentsMargins(16, 12, 16, 12)
        sl.setSpacing(10)

        self.lbl_round = QLabel("第 1 轮")
        self.lbl_round.setStyleSheet(
            "background:rgba(245,158,11,36); color:#fbbf24; border:1px solid #f59e0b; "
            "font-weight:800; padding:5px 12px; border-radius:6px;"
        )
        self.cmb_sample = QComboBox()
        self.cmb_sample.setMinimumWidth(190)

        btn_switch = QPushButton("切换/开始检测该茶样")
        btn_switch.setObjectName("btnSuccess")
        btn_switch.clicked.connect(self._on_start_selected_sample)

        btn_add = QPushButton("+ 新增茶样")
        btn_add.setObjectName("btnSecondary")
        btn_add.clicked.connect(self._on_add_sample)

        btn_del_sample = QPushButton("- 删除茶样")
        btn_del_sample.setObjectName("btnDanger")
        btn_del_sample.setToolTip("删除当前下拉框选中的非参照茶样")
        btn_del_sample.clicked.connect(self._on_delete_sample)

        btn_round = QPushButton("开启新一轮复做")
        btn_round.setObjectName("btnWarning")
        btn_round.clicked.connect(self._on_new_round)

        sl.addWidget(self.lbl_round)
        sl.addWidget(QLabel("当前茶样："))
        sl.addWidget(self.cmb_sample)
        sl.addWidget(btn_switch)
        sl.addWidget(btn_add)
        sl.addWidget(btn_del_sample)
        sl.addStretch()
        sl.addWidget(btn_round)
        layout.addWidget(card_sample)

        # 2) 核心分步引导卡片（Hero HUD Card + 环形科技倒计时仪表）
        self.hero_card = HudCard(accent=ROLE_C_HEX, corner_len=15)
        hl = QVBoxLayout(self.hero_card)
        hl.setContentsMargins(22, 16, 22, 18)
        hl.setSpacing(12)

        head_row = QHBoxLayout()
        title_box = QVBoxLayout()
        title_box.setSpacing(5)
        self.lbl_wf_stage = QLabel("就绪 / 请选择茶样开始检测")
        self.lbl_wf_stage.setObjectName("heroStageTitle")
        self.lbl_wf_hint = QLabel("系统将按 UML 流程图逐步引导完成：原茶拍摄 → 双臂投茶注水静泡 → 成品拍摄 → AI 审评。")
        self.lbl_wf_hint.setObjectName("heroHint")
        self.lbl_wf_hint.setWordWrap(True)
        title_box.addWidget(self.lbl_wf_stage)
        title_box.addWidget(self.lbl_wf_hint)

        self.lbl_wf_countdown = QLabel("00:00")
        self.lbl_wf_countdown.setObjectName("heroCountdown")
        self.lbl_wf_countdown.setFixedHeight(42)
        self.lbl_wf_countdown.setVisible(False)
        self.wf_countdown_gauge = CircularCountdownWidget(size=102)

        head_row.addLayout(title_box, 1)
        head_row.addWidget(self.lbl_wf_countdown, 0, Qt.AlignVCenter)
        head_row.addWidget(self.wf_countdown_gauge, 0, Qt.AlignVCenter)
        hl.addLayout(head_row)

        # 动态操作区：每个阶段只展示当前需要点击的 1~2 个按钮
        self.stage_stack = QStackedWidget()
        self.stage_stack.setMinimumHeight(76)

        # Page 0: IDLE
        p_idle = QWidget()
        l0 = QHBoxLayout(p_idle)
        l0.setContentsMargins(0, 6, 0, 0)
        b_start = QPushButton("▶  开始检测当前所选茶样")
        b_start.setObjectName("btnPrimaryLg")
        b_start.clicked.connect(self._on_start_selected_sample)
        l0.addWidget(b_start)
        l0.addStretch()
        self.stage_stack.addWidget(p_idle)

        # Page 1: ASK_RAW_CAPTURE
        p_raw_ask = QWidget()
        l1 = QHBoxLayout(p_raw_ask)
        l1.setContentsMargins(0, 6, 0, 0)
        l1.setSpacing(12)
        b_raw_y = QPushButton("📷  拍摄原茶 (Yes)")
        b_raw_y.setObjectName("btnPrimaryLg")
        b_raw_y.clicked.connect(lambda: self.controller.answer_capture_raw(True))
        b_raw_n = QPushButton("暂不拍摄，返回 (No)")
        b_raw_n.setObjectName("btnSecondaryLg")
        b_raw_n.clicked.connect(lambda: self.controller.answer_capture_raw(False))
        l1.addWidget(b_raw_y)
        l1.addWidget(b_raw_n)
        l1.addStretch()
        self.stage_stack.addWidget(p_raw_ask)

        # Page 2: CONFIRM_RAW_IMAGE
        p_raw_cfm = QWidget()
        l2 = QHBoxLayout(p_raw_cfm)
        l2.setContentsMargins(0, 6, 0, 0)
        l2.setSpacing(12)
        b_rc_ok = QPushButton("✓  原茶图像清晰，确认通过")
        b_rc_ok.setObjectName("btnPrimaryLg")
        b_rc_ok.clicked.connect(lambda: self.controller.answer_confirm_raw(True))
        b_rc_re = QPushButton("↻  重新拍摄原茶")
        b_rc_re.setObjectName("btnWarningLg")
        b_rc_re.clicked.connect(lambda: self.controller.answer_confirm_raw(False))
        l2.addWidget(b_rc_ok)
        l2.addWidget(b_rc_re)
        l2.addStretch()
        self.stage_stack.addWidget(p_raw_cfm)

        # Page 3: ASK_FEED_TEA
        p_feed = QWidget()
        l3 = QHBoxLayout(p_feed)
        l3.setContentsMargins(0, 6, 0, 0)
        l3.setSpacing(12)
        b_feed_y = QPushButton("🤖  确认投茶并启动双臂自动制样")
        b_feed_y.setObjectName("btnPrimaryLg")
        b_feed_y.clicked.connect(lambda: self.controller.answer_feed_tea(True))
        b_feed_w = QPushButton("暂不投茶 (继续等待)")
        b_feed_w.setObjectName("btnSecondaryLg")
        b_feed_w.clicked.connect(lambda: self.controller.answer_feed_tea(False))
        l3.addWidget(b_feed_y)
        l3.addWidget(b_feed_w)
        l3.addStretch()
        self.stage_stack.addWidget(p_feed)

        # Page 4: RUNNING / WAITING
        p_run = QWidget()
        l4 = QHBoxLayout(p_run)
        l4.setContentsMargins(0, 6, 0, 0)
        l4.setSpacing(12)
        self.lbl_running_tip = QLabel("双臂自动运行中，请注意工作区安全...")
        self.lbl_running_tip.setStyleSheet("font-size:14px; font-weight:700; color:#00e5ff;")
        self.btn_skip_wait = QPushButton("⏭  跳过当前等待（调试/演示）")
        self.btn_skip_wait.setObjectName("btnWarningLg")
        self.btn_skip_wait.setVisible(False)
        self.btn_skip_wait.clicked.connect(self.controller.skip_current_wait)
        l4.addWidget(self.lbl_running_tip)
        l4.addSpacing(12)
        l4.addWidget(self.btn_skip_wait)
        l4.addStretch()
        self.stage_stack.addWidget(p_run)

        # Page 5: ASK_BREW_CAPTURE
        p_brew_ask = QWidget()
        l5 = QHBoxLayout(p_brew_ask)
        l5.setContentsMargins(0, 6, 0, 0)
        l5.setSpacing(12)
        b_bw_y = QPushButton("📷  拍摄泡好的茶并同步大屏")
        b_bw_y.setObjectName("btnPrimaryLg")
        b_bw_y.clicked.connect(lambda: self.controller.answer_capture_brew(True))
        b_bw_n = QPushButton("暂不拍摄 (等待)")
        b_bw_n.setObjectName("btnSecondaryLg")
        b_bw_n.clicked.connect(lambda: self.controller.answer_capture_brew(False))
        l5.addWidget(b_bw_y)
        l5.addWidget(b_bw_n)
        l5.addStretch()
        self.stage_stack.addWidget(p_brew_ask)

        # Page 6: CONFIRM_BREW_IMAGE
        p_brew_cfm = QWidget()
        l6 = QHBoxLayout(p_brew_cfm)
        l6.setContentsMargins(0, 6, 0, 0)
        l6.setSpacing(12)
        b_ai_go = QPushButton("✨  确认成品并调用 AI (DeepSeek) 审评")
        b_ai_go.setObjectName("btnPrimaryLg")
        b_ai_go.clicked.connect(lambda: self.controller.answer_retake_brew(False))
        b_bw_re = QPushButton("↻  重新拍摄成品茶")
        b_bw_re.setObjectName("btnWarningLg")
        b_bw_re.clicked.connect(lambda: self.controller.answer_retake_brew(True))
        l6.addWidget(b_ai_go)
        l6.addWidget(b_bw_re)
        l6.addStretch()
        self.stage_stack.addWidget(p_brew_cfm)

        # Page 7: COMPLETED
        p_done = QWidget()
        l7 = QHBoxLayout(p_done)
        l7.setContentsMargins(0, 6, 0, 0)
        l7.setSpacing(12)
        b_next = QPushButton("▶  切换到下一茶样继续检测")
        b_next.setObjectName("btnPrimaryLg")
        b_next.clicked.connect(self._on_next_sample)
        b_again = QPushButton("↻  重新检测当前茶样")
        b_again.setObjectName("btnSecondaryLg")
        b_again.clicked.connect(self._on_start_selected_sample)
        l7.addWidget(b_next)
        l7.addWidget(b_again)
        l7.addStretch()
        self.stage_stack.addWidget(p_done)

        hl.addWidget(self.stage_stack)
        layout.addWidget(self.hero_card)

        # 3) 底部双舱：左侧 3D 双臂实时孪生 + 右侧暗色赛博终端日志
        bot_split = QHBoxLayout()
        bot_split.setSpacing(10)

        twin_card = HudCard(accent=ROLE_C_HEX, corner_len=12)
        tw_l = QVBoxLayout(twin_card)
        tw_l.setContentsMargins(12, 10, 12, 10)
        tw_l.setSpacing(6)
        lbl_tw = QLabel("◈ 3D 双臂实时具身数字孪生（角色 C · 同步遥测）")
        lbl_tw.setStyleSheet("color:#00ff9d; font-size:13px; font-weight:800;")
        self.ctrl_digital_twin = DualArmDigitalTwinWidget()
        tw_l.addWidget(lbl_tw)
        tw_l.addWidget(self.ctrl_digital_twin, 1)

        card_log = HudCard(accent=ROLE_B_HEX, corner_len=12)
        ll = QVBoxLayout(card_log)
        ll.setContentsMargins(14, 10, 14, 12)
        ll.setSpacing(8)
        log_head = QHBoxLayout()
        lbl_lt = QLabel("◈ 系统实时运行日志终端")
        lbl_lt.setObjectName("sectionTitle")
        btn_clr_log = QPushButton("清空")
        btn_clr_log.setObjectName("btnSecondary")
        btn_clr_log.clicked.connect(lambda: self.txt_log.clear())
        log_head.addWidget(lbl_lt)
        log_head.addStretch()
        log_head.addWidget(btn_clr_log)

        self.txt_log = QPlainTextEdit()
        self.txt_log.setObjectName("logBox")
        self.txt_log.setReadOnly(True)
        ll.addLayout(log_head)
        ll.addWidget(self.txt_log, 1)

        bot_split.addWidget(twin_card, 5)
        bot_split.addWidget(card_log, 6)
        layout.addLayout(bot_split, 1)

        return w

    # ------------------------------------------------------------------
    # Tab 2: 路径示教与操作绑定（录制模式切换 + 右侧双子页签）
    # ------------------------------------------------------------------
    def _build_trajectory_tab(self) -> QWidget:
        w = QWidget()
        root = QHBoxLayout(w)
        root.setContentsMargins(2, 4, 2, 2)
        root.setSpacing(12)

        # --- 左列：机械臂控制 + 录制工作台 ---
        left_col = QVBoxLayout()
        left_col.setSpacing(10)

        # 机械臂与末端控制卡（角色 C · 斜切 HudCard）
        grp_arm = HudCard(accent=ROLE_C_HEX, corner_len=12, animated_chase=False)
        vl_arm = QVBoxLayout(grp_arm)
        vl_arm.setContentsMargins(14, 12, 14, 12)
        vl_arm.setSpacing(7)
        vl_arm.addWidget(make_hud_header("ROLE C", "1. 机械臂拖动示教与末端控制（傲意灵巧手 / 知行夹爪）", ROLE_C_HEX))

        r1 = QHBoxLayout()
        self.cmb_teach_arm = QComboBox()
        self.cmb_teach_arm.addItem(ArmId.ARM1_RM65.display_name, ArmId.ARM1_RM65.value)
        self.cmb_teach_arm.addItem(ArmId.ARM2_RM75.display_name, ArmId.ARM2_RM75.value)
        self.cmb_teach_arm.currentIndexChanged.connect(self._sync_end_effector_panel)
        self.btn_drag_toggle = QPushButton("开启拖动示教")
        self.btn_drag_toggle.setObjectName("btnWarning")
        self.btn_drag_toggle.clicked.connect(self._on_toggle_drag_teach)
        r1.addWidget(self.cmb_teach_arm, 1)
        r1.addWidget(self.btn_drag_toggle)
        vl_arm.addLayout(r1)

        self.arm_telemetry = ArmTelemetryWidget()
        vl_arm.addWidget(self.arm_telemetry)

        self.lbl_joints = QLabel("关节角：--")
        self.lbl_joints.setVisible(False)  # 保留属性兼容，由 ArmTelemetryWidget 实时图形化显示

        r2 = QHBoxLayout()
        btn_set_home = QPushButton("设为初始位置")
        btn_set_home.setObjectName("btnSuccess")
        btn_set_home.clicked.connect(self._on_set_home_pos)
        btn_clr_home = QPushButton("清除初始位")
        btn_clr_home.setObjectName("btnSecondary")
        btn_clr_home.clicked.connect(self._on_clear_home_pos)
        r2.addWidget(btn_set_home)
        r2.addWidget(btn_clr_home)
        r2.addStretch()
        vl_arm.addLayout(r2)

        # 通用速度与力度设置
        spd_row = QHBoxLayout()
        spd_row.addWidget(QLabel("末端速度%:"))
        self.spn_gp_speed = QSpinBox()
        self.spn_gp_speed.setRange(1, 100)
        self.spn_gp_speed.setValue(50)
        spd_row.addWidget(self.spn_gp_speed)
        spd_row.addWidget(QLabel("力度%:"))
        self.spn_gp_force = QSpinBox()
        self.spn_gp_force.setRange(1, 100)
        self.spn_gp_force.setValue(40)
        spd_row.addWidget(self.spn_gp_force)
        spd_row.addStretch()
        vl_arm.addLayout(spd_row)

        # 末端切换堆叠面板：Page 0 = 知行夹爪，Page 1 = 傲意灵巧手 RH-A001
        self.ee_stack = QStackedWidget()

        # Page 0: 知行夹爪
        p_zx = QWidget()
        v_zx = QVBoxLayout(p_zx)
        v_zx.setContentsMargins(0, 2, 0, 0)
        v_zx.setSpacing(6)
        r3 = QHBoxLayout()
        r3.addWidget(QLabel("开合度(0闭~1000开):"))
        self.sld_gp_pos = QSlider(Qt.Horizontal)
        self.sld_gp_pos.setRange(0, 1000)
        self.sld_gp_pos.setValue(500)
        self.spn_gp_pos = QSpinBox()
        self.spn_gp_pos.setRange(0, 1000)
        self.spn_gp_pos.setValue(500)
        self.sld_gp_pos.valueChanged.connect(self.spn_gp_pos.setValue)
        self.spn_gp_pos.valueChanged.connect(self.sld_gp_pos.setValue)
        r3.addWidget(self.sld_gp_pos, 1)
        r3.addWidget(self.spn_gp_pos)
        v_zx.addLayout(r3)

        r4 = QHBoxLayout()
        btn_gp_pick = QPushButton("夹紧(0)")
        btn_gp_pick.clicked.connect(self._on_gripper_pick)
        btn_gp_rel = QPushButton("松开(1000)")
        btn_gp_rel.clicked.connect(self._on_gripper_release)
        btn_gp_pos = QPushButton("执行开合度")
        btn_gp_pos.setObjectName("btnSuccess")
        btn_gp_pos.clicked.connect(self._on_gripper_set_pos)
        r4.addWidget(btn_gp_pick)
        r4.addWidget(btn_gp_rel)
        r4.addWidget(btn_gp_pos)
        r4.addStretch()
        v_zx.addLayout(r4)
        self.ee_stack.addWidget(p_zx)

        # Page 1: 傲意灵巧手 RH-A001 (6 自由度 + 快捷手势)
        p_roh = QWidget()
        v_roh = QVBoxLayout(p_roh)
        v_roh.setContentsMargins(0, 2, 0, 0)
        v_roh.setSpacing(6)

        preset_row = QHBoxLayout()
        preset_row.setSpacing(5)
        preset_row.addWidget(QLabel("快捷手势:"))
        self.cmb_hand_preset = QComboBox()
        self.cmb_hand_preset.currentIndexChanged.connect(self._on_hand_preset_selected)
        btn_run_preset = QPushButton("执行")
        btn_run_preset.setObjectName("btnSuccess")
        btn_run_preset.clicked.connect(self._on_run_hand_preset)
        btn_open_hand = QPushButton("全张开")
        btn_open_hand.clicked.connect(lambda: self._execute_hand_pose([0, 0, 0, 0, 0, 0], "全张开"))
        preset_row.addWidget(self.cmb_hand_preset, 1)
        preset_row.addWidget(btn_run_preset)
        preset_row.addWidget(btn_open_hand)
        v_roh.addLayout(preset_row)

        preset_mgr_row = QHBoxLayout()
        preset_mgr_row.setSpacing(5)
        btn_update_preset = QPushButton("保存修改")
        btn_update_preset.setObjectName("btnWarning")
        btn_update_preset.setToolTip("用当前 6 个滑块的数值覆盖更新选中的手势")
        btn_update_preset.clicked.connect(self._on_update_hand_preset)
        btn_new_preset = QPushButton("+ 新建手势")
        btn_new_preset.setObjectName("btnSecondary")
        btn_new_preset.clicked.connect(self._on_save_hand_preset)
        btn_rename_preset = QPushButton("改名")
        btn_rename_preset.setObjectName("btnSecondary")
        btn_rename_preset.clicked.connect(self._on_rename_hand_preset)
        btn_del_preset = QPushButton("删除")
        btn_del_preset.setObjectName("btnDanger")
        btn_del_preset.clicked.connect(self._on_delete_hand_preset)
        preset_mgr_row.addWidget(btn_update_preset)
        preset_mgr_row.addWidget(btn_new_preset)
        preset_mgr_row.addWidget(btn_rename_preset)
        preset_mgr_row.addWidget(btn_del_preset)
        preset_mgr_row.addStretch()
        v_roh.addLayout(preset_mgr_row)

        finger_names = ["拇指弯", "食指", "中指", "无名指", "小指", "拇指旋"]
        self.hand_spinboxes: List[QSpinBox] = []
        self.hand_sliders: List[QSlider] = []
        f_grid = QGridLayout()
        f_grid.setHorizontalSpacing(10)
        f_grid.setVerticalSpacing(5)
        for idx, fname in enumerate(finger_names):
            r_i = idx // 2
            c_base = (idx % 2) * 3
            sld = QSlider(Qt.Horizontal)
            sld.setRange(0, 1000)
            sld.setSingleStep(10)
            sld.setPageStep(50)
            sld.setValue(0)
            spn = QSpinBox()
            spn.setRange(0, 1000)
            spn.setSingleStep(20)
            spn.setValue(0)
            spn.setFixedWidth(68)

            sld.valueChanged.connect(spn.setValue)
            spn.valueChanged.connect(sld.setValue)
            sld.valueChanged.connect(self._on_hand_slider_changed)

            self.hand_sliders.append(sld)
            self.hand_spinboxes.append(spn)
            f_grid.addWidget(QLabel(f"{fname}:"), r_i, c_base)
            f_grid.addWidget(sld, r_i, c_base + 1)
            f_grid.addWidget(spn, r_i, c_base + 2)
        f_grid.setColumnStretch(1, 1)
        f_grid.setColumnStretch(4, 1)

        hand_body = QHBoxLayout()
        hand_body.setSpacing(8)
        self.bionic_hand = BionicHandWidget()
        self.bionic_hand.setFixedWidth(168)
        hand_body.addLayout(f_grid, 1)
        hand_body.addWidget(self.bionic_hand)
        v_roh.addLayout(hand_body)

        h_act_row = QHBoxLayout()
        self.chk_hand_live = QCheckBox("拖动实时跟随")
        self.chk_hand_live.setChecked(True)
        btn_hand_exec = QPushButton("执行 6 指姿态 (0伸~1000弯)")
        btn_hand_exec.setObjectName("btnSuccess")
        btn_hand_exec.clicked.connect(self._on_execute_custom_hand_pose)
        btn_hand_read = QPushButton("读取当前手势")
        btn_hand_read.setObjectName("btnSecondary")
        btn_hand_read.clicked.connect(self._on_read_hand_pose)
        h_act_row.addWidget(self.chk_hand_live)
        h_act_row.addWidget(btn_hand_exec, 1)
        h_act_row.addWidget(btn_hand_read)
        v_roh.addLayout(h_act_row)
        self.ee_stack.addWidget(p_roh)

        vl_arm.addWidget(self.ee_stack)
        left_col.addWidget(grp_arm)
        self._reload_hand_preset_combo()
        self._sync_end_effector_panel()

        # 录制模式切换卡（角色 C · 斜切 HudCard）
        grp_rec = HudCard(accent=ROLE_C_HEX, corner_len=12, animated_chase=False)
        vl_rec = QVBoxLayout(grp_rec)
        vl_rec.setContentsMargins(14, 12, 14, 12)
        vl_rec.setSpacing(8)
        vl_rec.addWidget(make_hud_header("ROLE C", "2. 路径录制与二次编辑（连续采样 / 关键路点）", ROLE_C_HEX))

        mode_row = QHBoxLayout()
        mode_row.addWidget(QLabel("录制方式："))
        self.cmb_rec_mode = QComboBox()
        self.cmb_rec_mode.addItem("模式 1：连续轨迹拖拽采样（推荐）")
        self.cmb_rec_mode.addItem("模式 2：关键路点（Waypoint）逐点录制")
        mode_row.addWidget(self.cmb_rec_mode, 1)
        vl_rec.addLayout(mode_row)

        self.rec_stack = QStackedWidget()
        self.cmb_rec_mode.currentIndexChanged.connect(self.rec_stack.setCurrentIndex)

        # 子页 0：连续采样
        p_cont = QWidget()
        vc = QVBoxLayout(p_cont)
        vc.setContentsMargins(0, 4, 0, 0)
        vc.setSpacing(10)
        tip_c = QLabel("提示：点击「开始连续录制」后拖动机械臂，途中点击上方「夹紧/松开」会自动插入夹爪动作节点。")
        tip_c.setWordWrap(True)
        tip_c.setStyleSheet("color:#94a3b8; font-size:12px;")
        vc.addWidget(tip_c)

        c1 = QHBoxLayout()
        c1.addWidget(QLabel("采样频率(Hz):"))
        self.spn_rec_hz = QSpinBox()
        self.spn_rec_hz.setRange(5, 50)
        self.spn_rec_hz.setValue(20)
        c1.addWidget(self.spn_rec_hz)
        c1.addStretch()
        vc.addLayout(c1)

        self.edt_cont_name = QLineEdit()
        self.edt_cont_name.setPlaceholderText("输入轨迹名称（如：茶样R_投茶）")
        vc.addWidget(self.edt_cont_name)

        c2 = QHBoxLayout()
        self.btn_cont_start = QPushButton("● 开始连续录制")
        self.btn_cont_start.setObjectName("btnSuccess")
        self.btn_cont_start.clicked.connect(self._on_cont_start)
        self.btn_cont_stop = QPushButton("■ 停止并保存轨迹")
        self.btn_cont_stop.setObjectName("btnDanger")
        self.btn_cont_stop.setEnabled(False)
        self.btn_cont_stop.clicked.connect(self._on_cont_stop)
        c2.addWidget(self.btn_cont_start)
        c2.addWidget(self.btn_cont_stop)
        vc.addLayout(c2)
        self.lbl_cont_stats = QLabel("未录制（录制中点击上方「夹紧/松开/执行开合度」会自动写入轨迹）")
        self.lbl_cont_stats.setStyleSheet("color:#00e5ff; font-size:12px; font-weight:700;")
        vc.addWidget(self.lbl_cont_stats)
        vc.addStretch()
        self.rec_stack.addWidget(p_cont)

        # 子页 1：关键路点
        p_wp = QWidget()
        vw = QVBoxLayout(p_wp)
        vw.setContentsMargins(0, 4, 0, 0)
        vw.setSpacing(8)

        wb1 = QHBoxLayout()
        wb1.addWidget(QLabel("臂速%:"))
        self.spn_wp_arm_speed = QSpinBox()
        self.spn_wp_arm_speed.setRange(1, 100)
        self.spn_wp_arm_speed.setValue(self.config_mgr.config.arm.default_speed)
        wb1.addWidget(self.spn_wp_arm_speed)
        btn_wp_add = QPushButton("+ 记录路点(臂+末端)")
        btn_wp_add.setObjectName("btnSuccess")
        btn_wp_add.clicked.connect(self._on_wp_add_joint)
        self.chk_wp_with_gripper = QCheckBox("含末端")
        self.chk_wp_with_gripper.setChecked(True)
        btn_wp_gp_pos = QPushButton("+ 仅末端")
        btn_wp_gp_pos.setObjectName("btnSecondary")
        btn_wp_gp_pos.clicked.connect(self._on_wp_add_gripper_pos)
        self.spn_wp_wait = QDoubleSpinBox()
        self.spn_wp_wait.setRange(0.1, 60.0)
        self.spn_wp_wait.setValue(0.5)
        btn_wp_wait = QPushButton("+ 等待s")
        btn_wp_wait.setObjectName("btnSecondary")
        btn_wp_wait.clicked.connect(self._on_wp_add_wait)
        for item in (btn_wp_add, self.chk_wp_with_gripper, btn_wp_gp_pos, self.spn_wp_wait, btn_wp_wait):
            wb1.addWidget(item)
        vw.addLayout(wb1)

        self.lst_wp_steps = QListWidget()
        self.lst_wp_steps.itemDoubleClicked.connect(lambda _item: self._on_wp_edit_step_param())
        vw.addWidget(self.lst_wp_steps, 1)

        wb_edit = QHBoxLayout()
        wb_edit.setSpacing(6)
        btn_wp_goto = QPushButton("▶ 到该点")
        btn_wp_goto.setObjectName("btnSuccess")
        btn_wp_goto.setToolTip("单独执行选中的这一步，便于移动到旧点位后拖动微调")
        btn_wp_goto.clicked.connect(self._on_wp_goto_step)
        btn_wp_replace = QPushButton("↻ 覆盖此步")
        btn_wp_replace.setObjectName("btnWarning")
        btn_wp_replace.setToolTip("用当前机械臂位置与末端姿态覆盖选中的步骤")
        btn_wp_replace.clicked.connect(self._on_wp_replace_step)
        btn_wp_insert = QPushButton("＋ 下方插入")
        btn_wp_insert.setObjectName("btnSecondary")
        btn_wp_insert.setToolTip("在当前选中步骤之后插入一条新路点")
        btn_wp_insert.clicked.connect(self._on_wp_insert_joint)
        btn_wp_up = QPushButton("↑")
        btn_wp_up.setObjectName("btnSecondary")
        btn_wp_up.setFixedWidth(34)
        btn_wp_up.setToolTip("上移选中步骤")
        btn_wp_up.clicked.connect(lambda: self._on_wp_move_step(-1))
        btn_wp_down = QPushButton("↓")
        btn_wp_down.setObjectName("btnSecondary")
        btn_wp_down.setFixedWidth(34)
        btn_wp_down.setToolTip("下移选中步骤")
        btn_wp_down.clicked.connect(lambda: self._on_wp_move_step(1))
        btn_wp_param = QPushButton("改参数")
        btn_wp_param.setObjectName("btnSecondary")
        btn_wp_param.setToolTip("微调选中步骤的臂速 / 等待时长 / 夹爪开合度（也可双击步骤）")
        btn_wp_param.clicked.connect(self._on_wp_edit_step_param)
        for item in (btn_wp_goto, btn_wp_replace, btn_wp_insert, btn_wp_up, btn_wp_down, btn_wp_param):
            wb_edit.addWidget(item)
        wb_edit.addStretch()
        vw.addLayout(wb_edit)

        wb2 = QHBoxLayout()
        self.edt_wp_name = QLineEdit()
        self.edt_wp_name.setPlaceholderText("输入路点轨迹名称")
        btn_wp_del = QPushButton("删步")
        btn_wp_del.setObjectName("btnSecondary")
        btn_wp_del.clicked.connect(self._on_wp_delete_step)
        btn_wp_clr = QPushButton("清空")
        btn_wp_clr.setObjectName("btnSecondary")
        btn_wp_clr.clicked.connect(self._on_wp_clear)
        btn_wp_save = QPushButton("保存轨迹")
        btn_wp_save.setObjectName("btnSuccess")
        btn_wp_save.clicked.connect(self._on_wp_save)
        wb2.addWidget(self.edt_wp_name, 1)
        wb2.addWidget(btn_wp_del)
        wb2.addWidget(btn_wp_clr)
        wb2.addWidget(btn_wp_save)
        vw.addLayout(wb2)
        self.rec_stack.addWidget(p_wp)

        vl_rec.addWidget(self.rec_stack, 1)
        left_col.addWidget(grp_rec, 1)

        # --- 右列：斜切 HudCard 包装的双子页签（操作绑定 / 轨迹管理） ---
        right_card = HudCard(accent=ROLE_B_HEX, corner_len=12, animated_chase=False)
        rc_l = QVBoxLayout(right_card)
        rc_l.setContentsMargins(12, 12, 12, 12)
        rc_l.setSpacing(6)
        rc_l.addWidget(make_hud_header("ROLE C", "3. 业务操作槽位绑定与已保存轨迹库", ROLE_B_HEX))
        right_tabs = QTabWidget()

        # 子页 A：业务操作与路径绑定
        tab_bind = QWidget()
        vb = QVBoxLayout(tab_bind)
        vb.setContentsMargins(6, 8, 6, 6)
        vb.setSpacing(10)

        b_top = QHBoxLayout()
        b_top.addWidget(QLabel("配置范围："))
        self.cmb_bind_scope = QComboBox()
        self.cmb_bind_scope.setMinimumWidth(200)
        self.cmb_bind_scope.currentIndexChanged.connect(self._refresh_binding_table)
        b_top.addWidget(self.cmb_bind_scope)
        b_top.addStretch()
        vb.addLayout(b_top)

        self.tbl_bindings = QTableWidget(0, 4)
        self.tbl_bindings.setHorizontalHeaderLabels(["业务操作槽位", "当前绑定", "选择轨迹", "操作"])
        self.tbl_bindings.horizontalHeader().setSectionResizeMode(0, QHeaderView.Stretch)
        self.tbl_bindings.horizontalHeader().setSectionResizeMode(1, QHeaderView.ResizeToContents)
        self.tbl_bindings.horizontalHeader().setSectionResizeMode(2, QHeaderView.Stretch)
        self.tbl_bindings.horizontalHeader().setSectionResizeMode(3, QHeaderView.ResizeToContents)
        self.tbl_bindings.verticalHeader().setVisible(False)
        self.tbl_bindings.setAlternatingRowColors(True)
        vb.addWidget(self.tbl_bindings, 1)
        right_tabs.addTab(tab_bind, "操作与路径绑定")

        # 子页 B：已保存轨迹列表管理
        tab_list = QWidget()
        vl = QVBoxLayout(tab_list)
        vl.setContentsMargins(6, 8, 6, 6)
        vl.setSpacing(10)

        self.tbl_trajs = QTableWidget(0, 4)
        self.tbl_trajs.setHorizontalHeaderLabels(["轨迹名称", "所属机械臂", "录制模式", "步数"])
        self.tbl_trajs.horizontalHeader().setSectionResizeMode(QHeaderView.Stretch)
        self.tbl_trajs.setSelectionBehavior(QTableWidget.SelectRows)
        self.tbl_trajs.setEditTriggers(QTableWidget.NoEditTriggers)
        self.tbl_trajs.verticalHeader().setVisible(False)
        self.tbl_trajs.setAlternatingRowColors(True)
        self.tbl_trajs.itemDoubleClicked.connect(lambda _item: self._on_edit_selected_traj())
        vl.addWidget(self.tbl_trajs, 1)

        l_btns = QHBoxLayout()
        btn_edit_traj = QPushButton("✎ 编辑轨迹")
        btn_edit_traj.setToolTip("将选中轨迹加载到左侧路点编辑器进行点位微调（也可双击轨迹行）")
        btn_edit_traj.clicked.connect(self._on_edit_selected_traj)
        btn_test_traj = QPushButton("▶ 试运行选中轨迹")
        btn_test_traj.setObjectName("btnSuccess")
        btn_test_traj.clicked.connect(self._on_test_selected_traj)
        btn_speed_traj = QPushButton("调整臂速")
        btn_speed_traj.setObjectName("btnSecondary")
        btn_speed_traj.clicked.connect(self._on_adjust_selected_traj_speed)
        btn_rename_traj = QPushButton("重命名")
        btn_rename_traj.setObjectName("btnSecondary")
        btn_rename_traj.clicked.connect(self._on_rename_selected_traj)
        btn_del_traj = QPushButton("删除")
        btn_del_traj.setObjectName("btnDanger")
        btn_del_traj.clicked.connect(self._on_delete_selected_traj)
        btn_demo_traj = QPushButton("生成演示路径")
        btn_demo_traj.setObjectName("btnWarning")
        btn_demo_traj.clicked.connect(self._on_create_demo_trajs)
        l_btns.addWidget(btn_edit_traj)
        l_btns.addWidget(btn_test_traj)
        l_btns.addWidget(btn_speed_traj)
        l_btns.addWidget(btn_rename_traj)
        l_btns.addWidget(btn_del_traj)
        l_btns.addStretch()
        l_btns.addWidget(btn_demo_traj)
        vl.addLayout(l_btns)
        right_tabs.addTab(tab_list, "已保存轨迹库")
        rc_l.addWidget(right_tabs, 1)

        root.addLayout(left_col, 5)
        root.addWidget(right_card, 6)
        return w

    # ------------------------------------------------------------------
    # Tab 3: 检测规则与系统配置（全斜切 HudCard + 透明 ScrollArea + 置顶保存栏）
    # ------------------------------------------------------------------
    def _build_settings_tab(self) -> QWidget:
        outer = QWidget()
        outer.setObjectName("transparentPane")
        outer_l = QVBoxLayout(outer)
        outer_l.setContentsMargins(2, 2, 2, 2)
        outer_l.setSpacing(10)

        # 顶部固定指挥保存栏（任何缩放下永不被底边裁切）
        top_bar = HudCard(accent=ROLE_B_HEX, corner_len=11, animated_chase=False)
        tb_l = QHBoxLayout(top_bar)
        tb_l.setContentsMargins(16, 9, 14, 9)
        tb_l.setSpacing(10)
        tb_title = QLabel("◈ 审评规则 · 6路混合视觉 · 双臂通信配置中枢（角色 A / B / C 分区管理）")
        tb_title.setStyleSheet("color:#00f0ff; font-size:14px; font-weight:800;")
        btn_save_cfg = QPushButton("✓ 保存并立即应用全部配置")
        btn_save_cfg.setObjectName("btnPrimaryLg")
        btn_save_cfg.setFixedHeight(38)
        btn_save_cfg.clicked.connect(self._on_save_settings)
        tb_l.addWidget(tb_title)
        tb_l.addStretch()
        tb_l.addWidget(btn_save_cfg)
        outer_l.addWidget(top_bar)

        scroll = QScrollArea()
        scroll.setWidgetResizable(True)
        scroll.setFrameShape(QFrame.NoFrame)
        scroll.viewport().setObjectName("transparentPane")

        container = QWidget()
        container.setObjectName("transparentPane")
        cols = QHBoxLayout(container)
        cols.setContentsMargins(2, 2, 6, 4)
        cols.setSpacing(12)

        # 左列：角色 A（国标规则 + 计时）+ 角色 C（双臂 TCP）
        left_col = QVBoxLayout()
        left_col.setSpacing(12)

        # 1. 检测规则（角色 A）
        grp_rules = HudCard(accent=ROLE_A_HEX, corner_len=12, animated_chase=False)
        vl_r = QVBoxLayout(grp_rules)
        vl_r.setContentsMargins(16, 12, 16, 14)
        vl_r.setSpacing(10)
        vl_r.addWidget(make_hud_header("ROLE A", "精制珠茶检测规则与阈值（GB/T 23776-2018 与 GB/T 14487-2017）", ROLE_A_HEX))

        chk_row = QHBoxLayout()
        chk_row.setSpacing(10)
        self.rule_checks: Dict[str, QCheckBox] = {}
        for item in ["形状", "色泽", "整碎", "净度", "汤色", "香气", "滋味", "叶底"]:
            cb = QCheckBox(item)
            self.rule_checks[item] = cb
            chk_row.addWidget(cb)
        chk_row.addStretch()
        vl_r.addLayout(chk_row)

        th_row = QHBoxLayout()
        th_row.setSpacing(8)
        self.spn_frag_th = QDoubleSpinBox()
        self.spn_frag_th.setRange(0.1, 50.0)
        self.spn_frag_th.setDecimals(1)
        self.spn_de_th = QDoubleSpinBox()
        self.spn_de_th.setRange(0.5, 30.0)
        self.spn_de_th.setDecimals(2)
        self.spn_steep_tol = QSpinBox()
        self.spn_steep_tol.setRange(1, 120)
        th_row.addWidget(QLabel("碎片差告警(%):"))
        th_row.addWidget(self.spn_frag_th)
        th_row.addSpacing(6)
        th_row.addWidget(QLabel("汤色 ΔE 告警:"))
        th_row.addWidget(self.spn_de_th)
        th_row.addSpacing(6)
        th_row.addWidget(QLabel("静泡容差(±秒):"))
        th_row.addWidget(self.spn_steep_tol)
        th_row.addStretch()
        vl_r.addLayout(th_row)

        self.txt_rule_note = QTextEdit()
        self.txt_rule_note.setMaximumHeight(74)
        vl_r.addWidget(self.txt_rule_note)
        left_col.addWidget(grp_rules)

        # 2. 制样计时参数（角色 A / C）
        grp_timer = HudCard(accent=ROLE_A_HEX, corner_len=12, animated_chase=False)
        vl_t = QVBoxLayout(grp_timer)
        vl_t.setContentsMargins(16, 12, 16, 14)
        vl_t.setSpacing(8)
        vl_t.addWidget(make_hud_header("ROLE A/C", "制样定量取水与静泡等待计时参数", ROLE_A_HEX))
        fl_t = QFormLayout()
        fl_t.setSpacing(10)
        self.spn_water_s = QSpinBox()
        self.spn_water_s.setRange(1, 600)
        self.spn_steep_s = QSpinBox()
        self.spn_steep_s.setRange(1, 1200)
        fl_t.addRow("取水等待时长 (秒):", self.spn_water_s)
        fl_t.addRow("静泡等待时长 (秒):", self.spn_steep_s)
        vl_t.addLayout(fl_t)
        left_col.addWidget(grp_timer)

        # 3. 双臂 TCP 配置（角色 C）
        grp_arms = HudCard(accent=ROLE_C_HEX, corner_len=12, animated_chase=False)
        vl_a = QVBoxLayout(grp_arms)
        vl_a.setContentsMargins(16, 12, 16, 14)
        vl_a.setSpacing(8)
        vl_a.addWidget(make_hud_header("ROLE C", "异构双臂 TCP 直连配置（睿尔曼三代控制器 SDK）", ROLE_C_HEX))
        fl_arm = QFormLayout()
        fl_arm.setSpacing(10)
        self.edt_arm1_ip = QLineEdit()
        self.edt_arm2_ip = QLineEdit()
        self.spn_arm_speed = QSpinBox()
        self.spn_arm_speed.setRange(5, 80)
        self.chk_arm_mock = QCheckBox("开启机械臂模拟模式（无实机离线调试）")
        fl_arm.addRow("1号臂 RM65 IP:", self.edt_arm1_ip)
        fl_arm.addRow("2号臂 RM75 IP:", self.edt_arm2_ip)
        fl_arm.addRow("默认关节速度(%):", self.spn_arm_speed)
        fl_arm.addRow(self.chk_arm_mock)
        vl_a.addLayout(fl_arm)
        left_col.addWidget(grp_arms)
        left_col.addStretch()

        # 右列：角色 B（DeepSeek AI + 6 路混合摄像头 + AI/AR 视觉增强）
        right_col = QVBoxLayout()
        right_col.setSpacing(12)

        # 4. DeepSeek AI 配置（角色 B）
        grp_ai = HudCard(accent=ROLE_B_HEX, corner_len=12, animated_chase=False)
        vl_ai = QVBoxLayout(grp_ai)
        vl_ai.setContentsMargins(16, 12, 16, 14)
        vl_ai.setSpacing(8)
        vl_ai.addWidget(make_hud_header("ROLE B", "DeepSeek AI 文本审评引擎配置（断网自动本地降级）", ROLE_B_HEX))
        fl_a = QFormLayout()
        fl_a.setSpacing(10)
        self.edt_ai_url = QLineEdit()
        self.edt_ai_key = QLineEdit()
        self.edt_ai_key.setEchoMode(QLineEdit.Password)
        self.edt_ai_key.setPlaceholderText("留空则自动使用本地量化规则降级输出")
        self.edt_ai_model = QLineEdit()
        fl_a.addRow("API Base URL:", self.edt_ai_url)
        fl_a.addRow("API Key:", self.edt_ai_key)
        fl_a.addRow("模型名称:", self.edt_ai_model)
        vl_ai.addLayout(fl_a)
        right_col.addWidget(grp_ai)

        # 5. 6 路混合摄像头配置（角色 B）
        grp_cam = HudCard(accent=ROLE_B_HEX, corner_len=12, animated_chase=False)
        vl_c = QVBoxLayout(grp_cam)
        vl_c.setContentsMargins(16, 12, 16, 14)
        vl_c.setSpacing(8)
        vl_c.addWidget(make_hud_header("ROLE B", "6 路混合视觉采集配置（4 USB CAP_DSHOW + 2 D405）", ROLE_B_HEX))
        fl_cam = QFormLayout()
        fl_cam.setSpacing(8)
        scan_row = QHBoxLayout()
        btn_scan_usb = QPushButton("◈ 扫描 USB 摄像头")
        btn_scan_usb.clicked.connect(self._on_scan_usb)
        btn_scan_d405 = QPushButton("◈ 扫描 D405 序列号")
        btn_scan_d405.clicked.connect(self._on_scan_d405)
        scan_row.addWidget(btn_scan_usb)
        scan_row.addWidget(btn_scan_d405)
        fl_cam.addRow(scan_row)

        self.cmb_raw_usb = QComboBox()
        self.cmb_raw_usb.setEditable(True)
        self.cmb_brew1_usb = QComboBox()
        self.cmb_brew1_usb.setEditable(True)
        self.cmb_brew2_usb = QComboBox()
        self.cmb_brew2_usb.setEditable(True)
        self.cmb_overview_usb = QComboBox()
        self.cmb_overview_usb.setEditable(True)
        self.cmb_rm65_sn = QComboBox()
        self.cmb_rm65_sn.setEditable(True)
        self.cmb_rm75_sn = QComboBox()
        self.cmb_rm75_sn.setEditable(True)

        self.chk_lock_exp = QCheckBox("D405 锁定曝光(μs)")
        self.spn_exp_val = QSpinBox()
        self.spn_exp_val.setRange(100, 100000)
        self.spn_exp_val.setSingleStep(500)
        self.chk_lock_wb = QCheckBox("D405 锁定白平衡(K)")
        self.spn_wb_val = QSpinBox()
        self.spn_wb_val.setRange(2800, 6500)
        self.spn_wb_val.setSingleStep(100)
        self.chk_cam_mock = QCheckBox("开启摄像头模拟模式（无实机离线调试）")

        fl_cam.addRow("原料摄像头 (USB):", self.cmb_raw_usb)
        fl_cam.addRow("成品摄像头 1 (USB):", self.cmb_brew1_usb)
        fl_cam.addRow("成品摄像头 2 (USB):", self.cmb_brew2_usb)
        fl_cam.addRow("全局场景摄像头 (USB):", self.cmb_overview_usb)
        fl_cam.addRow("RM65 腕部 (D405 SN):", self.cmb_rm65_sn)
        fl_cam.addRow("RM75 腕部 (D405 SN):", self.cmb_rm75_sn)
        exp_h = QHBoxLayout()
        exp_h.addWidget(self.chk_lock_exp)
        exp_h.addWidget(self.spn_exp_val)
        fl_cam.addRow(exp_h)
        wb_h = QHBoxLayout()
        wb_h.addWidget(self.chk_lock_wb)
        wb_h.addWidget(self.spn_wb_val)
        fl_cam.addRow(wb_h)
        fl_cam.addRow(self.chk_cam_mock)
        vl_c.addLayout(fl_cam)
        right_col.addWidget(grp_cam)

        # 6. AI / AR 视觉增强插件配置（原茶 YOLO + RM75 D405 取水断流监测）
        grp_vai = HudCard(accent=ROLE_B_HEX, corner_len=12, animated_chase=False)
        vl_v = QVBoxLayout(grp_vai)
        vl_v.setContentsMargins(16, 12, 16, 14)
        vl_v.setSpacing(8)
        vl_v.addWidget(make_hud_header("ROLE B", "AI / AR 视觉增强（原茶 YOLO 物体识别 & 取水断流自动识别）", ROLE_B_HEX))
        fl_v = QFormLayout()
        fl_v.setSpacing(8)

        self.chk_enable_yolo_ar = QCheckBox("启用原茶阶段 YOLO / 通用 AR 物体识别（实时标注茶球）")
        fl_v.addRow(self.chk_enable_yolo_ar)

        m_row = QHBoxLayout()
        m_row.setSpacing(6)
        self.edt_yolo_model = QLineEdit()
        self.edt_yolo_model.setPlaceholderText("留空使用内置通用茶球模型；支持加载 .onnx / .pt")
        btn_browse_yolo = QPushButton("浏览模型")
        btn_browse_yolo.setObjectName("btnSecondary")
        btn_browse_yolo.clicked.connect(self._on_browse_yolo_model)
        btn_reset_yolo = QPushButton("通用模型")
        btn_reset_yolo.setObjectName("btnGhost")
        btn_reset_yolo.clicked.connect(lambda: self.edt_yolo_model.clear())
        m_row.addWidget(self.edt_yolo_model, 1)
        m_row.addWidget(btn_browse_yolo)
        m_row.addWidget(btn_reset_yolo)
        fl_v.addRow("YOLO 权重:", m_row)

        y_opt = QHBoxLayout()
        self.spn_yolo_conf = QDoubleSpinBox()
        self.spn_yolo_conf.setRange(0.10, 0.95)
        self.spn_yolo_conf.setSingleStep(0.05)
        self.spn_yolo_conf.setDecimals(2)
        self.edt_yolo_classes = QLineEdit()
        self.edt_yolo_classes.setPlaceholderText("茶球,碎片,茶梗,茶盘")
        y_opt.addWidget(QLabel("置信度:"))
        y_opt.addWidget(self.spn_yolo_conf)
        y_opt.addSpacing(8)
        y_opt.addWidget(QLabel("类别名:"))
        y_opt.addWidget(self.edt_yolo_classes, 1)
        fl_v.addRow("识别参数:", y_opt)

        self.chk_enable_water_ai = QCheckBox("启用取水断流 AI/AR 检测（断流确认后自动移杯至静泡区，原倒计时兜底）")
        fl_v.addRow(self.chk_enable_water_ai)

        w_cam_row = QHBoxLayout()
        w_cam_row.setSpacing(6)
        self.cmb_water_cam = QComboBox()
        for r_role in CameraRole:
            self.cmb_water_cam.addItem(r_role.display_name, r_role.value)
        btn_roi = QPushButton("⊞ 标定出水口 ROI")
        btn_roi.setObjectName("btnSuccess")
        btn_roi.clicked.connect(self._on_calibrate_water_roi)
        w_cam_row.addWidget(self.cmb_water_cam, 1)
        w_cam_row.addWidget(btn_roi)
        fl_v.addRow("盯水流镜头:", w_cam_row)

        self._water_roi_cache: List[float] = [0.28, 0.16, 0.44, 0.66]
        self.lbl_water_roi = QLabel("ROI: [0.28, 0.16, 0.44, 0.66]")
        self.lbl_water_roi.setStyleSheet("color:#67e8f9; font-family:Consolas; font-size:11px;")
        fl_v.addRow("出水口区域:", self.lbl_water_roi)

        w_prm = QHBoxLayout()
        self.spn_water_guard = QDoubleSpinBox()
        self.spn_water_guard.setRange(0.5, 30.0)
        self.spn_water_guard.setDecimals(1)
        self.spn_water_stop_s = QDoubleSpinBox()
        self.spn_water_stop_s.setRange(0.5, 15.0)
        self.spn_water_stop_s.setDecimals(1)
        self.spn_water_th = QDoubleSpinBox()
        self.spn_water_th.setRange(3.0, 80.0)
        self.spn_water_th.setDecimals(1)
        w_prm.addWidget(QLabel("保护期(s):"))
        w_prm.addWidget(self.spn_water_guard)
        w_prm.addWidget(QLabel("断流确认(s):"))
        w_prm.addWidget(self.spn_water_stop_s)
        w_prm.addWidget(QLabel("水流阈值:"))
        w_prm.addWidget(self.spn_water_th)
        fl_v.addRow("断流防抖:", w_prm)

        vl_v.addLayout(fl_v)
        right_col.addWidget(grp_vai)
        right_col.addStretch()

        cols.addLayout(left_col, 5)
        cols.addLayout(right_col, 5)
        scroll.setWidget(container)
        outer_l.addWidget(scroll, 1)
        return outer

    # ------------------------------------------------------------------
    # 右侧：3 路 D405 深色实时监控卡片
    # ------------------------------------------------------------------
    def _build_camera_preview_panel(self) -> QWidget:
        panel = QWidget()
        vl = QVBoxLayout(panel)
        vl.setContentsMargins(2, 0, 0, 0)
        vl.setSpacing(10)

        self.preview_labels: Dict[CameraRole, QLabel] = {}
        for role in (CameraRole.RAW, CameraRole.WRIST, CameraRole.BREW):
            card = QFrame()
            card.setObjectName("camCard")
            cl = QVBoxLayout(card)
            cl.setContentsMargins(10, 8, 10, 10)
            cl.setSpacing(6)

            hdr = QHBoxLayout()
            t_lbl = QLabel(f"● {role.display_name}")
            t_lbl.setObjectName("camTitle")
            hdr.addWidget(t_lbl)
            hdr.addStretch()

            if role == CameraRole.WRIST:
                self.lbl_wrist_code = QLabel("未识码")
                self.lbl_wrist_code.setStyleSheet(
                    "background:#064e3b; color:#6ee7b7; border-radius:4px; padding:2px 8px; font-size:11px; font-weight:700;"
                )
                btn_snap = QPushButton("拍照")
                btn_snap.setObjectName("btnGhost")
                btn_snap.setStyleSheet("padding:2px 8px; font-size:11px;")
                btn_snap.clicked.connect(self._on_manual_wrist_snapshot)
                hdr.addWidget(self.lbl_wrist_code)
                hdr.addWidget(btn_snap)

            img_lbl = QLabel("等待 D405 视频流...")
            img_lbl.setAlignment(Qt.AlignCenter)
            img_lbl.setMinimumSize(300, 195)
            img_lbl.setStyleSheet("background:#020617; color:#64748b; border-radius:6px;")

            cl.addLayout(hdr)
            cl.addWidget(img_lbl, 1)
            self.preview_labels[role] = img_lbl
            vl.addWidget(card, 1)

        return panel

    # ==================================================================
    # 信号绑定与状态同步
    # ==================================================================
    def _connect_signals(self) -> None:
        self.controller.stage_changed.connect(self._on_stage_changed)
        self.controller.countdown_updated.connect(self._on_countdown_updated)
        self.controller.log_message.connect(self._append_log)
        self.controller.error_occurred.connect(self._on_error)
        self.controller.records_updated.connect(self._refresh_sample_combos)
        self.controller.barcode_detected.connect(lambda code: self.lbl_wrist_code.setText(f"码: {code}"))

    def _append_log(self, text: str) -> None:
        self.txt_log.appendPlainText(text)

    def _on_error(self, msg: str) -> None:
        QMessageBox.warning(self, "操作提示", msg)

    def _on_stage_changed(self, stage_val: str, _stage_name: str) -> None:
        self._sync_stage_view(WorkflowStage(stage_val))

    def _sync_stage_view(self, stage: WorkflowStage) -> None:
        self.lbl_wf_stage.setText(stage.display_name)
        self.lbl_round.setText(f"第 {self.controller.round_no} 轮")
        self.role_relay_bar.set_stage(stage)

        # 动态切换主引导卡的角标角色霓虹色
        if stage in (WorkflowStage.AI_ANALYZING, WorkflowStage.CONFIRM_BREW_IMAGE):
            self.hero_card.set_accent(ROLE_B_HEX)
        elif stage in (
            WorkflowStage.ARM1_RUNNING,
            WorkflowStage.ARM2_WATER_RUNNING,
            WorkflowStage.WAIT_WATER,
            WorkflowStage.ARM2_STEEP_RUNNING,
            WorkflowStage.WAIT_STEEP,
            WorkflowStage.ARM2_OBSERVE_RUNNING,
        ):
            self.hero_card.set_accent(ROLE_C_HEX)
        else:
            self.hero_card.set_accent(ROLE_A_HEX)

        is_waiting_init = stage in (WorkflowStage.WAIT_WATER, WorkflowStage.WAIT_STEEP)
        if not is_waiting_init:
            busy = stage in (
                WorkflowStage.ARM1_RUNNING,
                WorkflowStage.ARM2_WATER_RUNNING,
                WorkflowStage.ARM2_STEEP_RUNNING,
                WorkflowStage.ARM2_OBSERVE_RUNNING,
                WorkflowStage.AI_ANALYZING,
            )
            self.wf_countdown_gauge.set_standby("执行中" if busy else "就绪", busy=busy)

        hints = {
            WorkflowStage.IDLE: "请选择茶样后点击「开始检测」，系统将按 UML 流程逐步引导。",
            WorkflowStage.ASK_RAW_CAPTURE: "请将原茶薄摊在 01 台评茶盘内，确认画面无遮挡后点击「拍摄原茶」。",
            WorkflowStage.CONFIRM_RAW_IMAGE: "请在大屏或预览中核对刚拍摄的原茶图像及颗粒分割效果。",
            WorkflowStage.ASK_FEED_TEA: "确认交界区与双臂运动范围内无障碍后，点击启动双臂自动制样。",
            WorkflowStage.ARM1_RUNNING: "双臂回初始位后，1 号臂 (RM65) 正在执行：识码 → 投茶 → 放至交界处。",
            WorkflowStage.ARM2_WATER_RUNNING: "2 号臂 (RM75) 移杯至热水器 → 1 号臂 (RM65) 点击热水器取水。",
            WorkflowStage.WAIT_WATER: "等待定量热水器取水完成，演示调试时可点击「跳过当前等待」。",
            WorkflowStage.ARM2_STEEP_RUNNING: "2 号臂 (RM75) 正在将茶杯移至静泡区。",
            WorkflowStage.WAIT_STEEP: "茶样静泡计时中，演示调试时可点击「跳过当前等待」。",
            WorkflowStage.ARM2_OBSERVE_RUNNING: "2 号臂 (RM75) 正在将茶杯移至 04 台观察区镜头下方。",
            WorkflowStage.ASK_BREW_CAPTURE: "请确认茶杯已放稳且液面平稳，点击拍摄泡好的茶并推送至大屏。",
            WorkflowStage.CONFIRM_BREW_IMAGE: "请核对大屏茶汤图像，无误后点击调用 AI (DeepSeek) 输出审评报告。",
            WorkflowStage.AI_ANALYZING: "正在综合干茶特征、茶汤色差与过程计时调用 DeepSeek 审评...",
            WorkflowStage.COMPLETED: "当前茶样审评与归档已完成！大屏已更新三样对照汇总表。",
        }
        self.lbl_wf_hint.setText(hints.get(stage, ""))

        is_waiting = stage in (WorkflowStage.WAIT_WATER, WorkflowStage.WAIT_STEEP)
        self.lbl_wf_countdown.setVisible(is_waiting)
        self.btn_skip_wait.setVisible(is_waiting)

        if stage == WorkflowStage.IDLE:
            self.stage_stack.setCurrentIndex(0)
        elif stage == WorkflowStage.ASK_RAW_CAPTURE:
            self.stage_stack.setCurrentIndex(1)
        elif stage == WorkflowStage.CONFIRM_RAW_IMAGE:
            self.stage_stack.setCurrentIndex(2)
        elif stage == WorkflowStage.ASK_FEED_TEA:
            self.stage_stack.setCurrentIndex(3)
        elif stage in (
            WorkflowStage.ARM1_RUNNING,
            WorkflowStage.ARM2_WATER_RUNNING,
            WorkflowStage.WAIT_WATER,
            WorkflowStage.ARM2_STEEP_RUNNING,
            WorkflowStage.WAIT_STEEP,
            WorkflowStage.ARM2_OBSERVE_RUNNING,
            WorkflowStage.AI_ANALYZING,
        ):
            self.lbl_running_tip.setText(stage.display_name)
            self.stage_stack.setCurrentIndex(4)
        elif stage == WorkflowStage.ASK_BREW_CAPTURE:
            self.stage_stack.setCurrentIndex(5)
        elif stage == WorkflowStage.CONFIRM_BREW_IMAGE:
            self.stage_stack.setCurrentIndex(6)
        elif stage == WorkflowStage.COMPLETED:
            self.stage_stack.setCurrentIndex(7)

    def _on_countdown_updated(self, label: str, remain: int, total: int) -> None:
        m, s = divmod(max(0, remain), 60)
        self.lbl_wf_countdown.setText(f"{label} {m:02d}:{s:02d}")
        self.wf_countdown_gauge.set_countdown(label, remain, total)

    def _set_pill_style(self, lbl: QLabel, ok: bool) -> None:
        target = "statusPillOk" if ok else "statusPillOff"
        if lbl.objectName() != target:
            lbl.setObjectName(target)
            lbl.style().unpolish(lbl)
            lbl.style().polish(lbl)

    def _on_ui_tick(self) -> None:
        a1 = self.arm_mgr.get_arm(ArmId.ARM1_RM65)
        a2 = self.arm_mgr.get_arm(ArmId.ARM2_RM75)
        tag = "模拟" if self.config_mgr.config.arm.mock_mode else "实机"
        self.lbl_arm1_status.setText(f"● RM65({tag}): {'在线' if a1.is_connected else '离线'}")
        self.lbl_arm2_status.setText(f"● RM75({tag}): {'在线' if a2.is_connected else '离线'}")
        self._set_pill_style(self.lbl_arm1_status, a1.is_connected)
        self._set_pill_style(self.lbl_arm2_status, a2.is_connected)

        cam_ok = sum(1 for r in CameraRole if self.cam_mgr.get_status(r)[0])
        self.lbl_cam_status.setText(f"● 相机: {cam_ok}/{len(CameraRole)} 在线")

        # Tab 0 同步刷新控制端 3D 双臂数字孪生（严格非阻塞）
        if self.tabs.currentIndex() == 0:
            ok1, j1 = a1.get_joint_degrees(non_blocking=True)
            ok2, j2 = a2.get_joint_degrees(non_blocking=True)
            self.ctrl_digital_twin.update_state(
                a1_online=bool(ok1 and a1.is_connected),
                j1=j1,
                a2_online=bool(ok2 and a2.is_connected),
                j2=j2,
                stage=self.controller.stage,
            )

        # 仅在「路径示教与绑定」页签时非阻塞读取关节角，绝不卡死 Qt 主线程
        if self.tabs.currentIndex() == 1:
            arm_id = ArmId(self.cmb_teach_arm.currentData())
            drv = self.arm_mgr.get_arm(arm_id)
            ok, joints = drv.get_joint_degrees(non_blocking=True)
            self.arm_telemetry.update_telemetry(
                arm_name=arm_id.display_name,
                dof=arm_id.dof,
                connected=bool(ok and drv.is_connected),
                joints=joints if ok else [],
                drag=drv.is_drag_teaching,
            )
            if ok:
                self.lbl_joints.setText("关节角: " + "  ".join(f"J{i+1}:{j:6.2f}°" for i, j in enumerate(joints)))
            else:
                self.lbl_joints.setText("关节角: 机械臂未连接")
            self.btn_drag_toggle.setText("关闭拖动示教" if drv.is_drag_teaching else "开启拖动示教")
            if self.traj_mgr.is_continuous_recording:
                tot, gcnt = self.traj_mgr.get_recording_stats()
                self.lbl_cont_stats.setText(f"● 正在连续录制：已记录 {tot} 步（含 {gcnt} 个夹爪开合动作）")
            else:
                self.lbl_cont_stats.setText("未录制（录制中点击上方「夹紧/松开/执行开合度」会自动写入轨迹）")

    # ==================================================================
    # 按钮事件处理
    # ==================================================================
    def _on_connect_arms(self) -> None:
        res = self.arm_mgr.connect_all()
        for _arm_id, (_ok, msg) in res.items():
            self._append_log(msg)

    def _on_clear_errors(self) -> None:
        res = self.arm_mgr.clear_all_errors()
        for _arm_id, (_ok, msg) in res.items():
            self._append_log(msg)

    def _on_show_display_window(self) -> None:
        self.display_win.show()
        self.display_win.raise_()
        self.display_win.activateWindow()

    def _refresh_sample_combos(self) -> None:
        cur_s = self.cmb_sample.currentData() or self.controller.current_sample_id
        self.cmb_sample.blockSignals(True)
        self.cmb_sample.clear()
        for sid, rec in self.controller.records.items():
            self.cmb_sample.addItem(f"{sid} - {rec.label}", sid)
        idx = self.cmb_sample.findData(cur_s)
        if idx >= 0:
            self.cmb_sample.setCurrentIndex(idx)
        self.cmb_sample.blockSignals(False)

        cur_scope = self.cmb_bind_scope.currentData() or TrajectoryManager.GLOBAL_KEY
        self.cmb_bind_scope.blockSignals(True)
        self.cmb_bind_scope.clear()
        self.cmb_bind_scope.addItem("全局默认（所有茶样通用）", TrajectoryManager.GLOBAL_KEY)
        for sid, rec in self.controller.records.items():
            self.cmb_bind_scope.addItem(f"茶样专属：{sid} ({rec.label})", sid)
        s_idx = self.cmb_bind_scope.findData(cur_scope)
        if s_idx >= 0:
            self.cmb_bind_scope.setCurrentIndex(s_idx)
        self.cmb_bind_scope.blockSignals(False)

    def _on_start_selected_sample(self) -> None:
        sid = self.cmb_sample.currentData()
        if sid:
            self.controller.select_sample(sid)

    def _on_next_sample(self) -> None:
        keys = list(self.controller.records.keys())
        if not keys:
            return
        cur = self.controller.current_sample_id
        nxt = keys[(keys.index(cur) + 1) % len(keys)] if cur in keys else keys[0]
        idx = self.cmb_sample.findData(nxt)
        if idx >= 0:
            self.cmb_sample.setCurrentIndex(idx)
        self.controller.select_sample(nxt)

    def _on_add_sample(self) -> None:
        sid, ok = QInputDialog.getText(self, "新增茶样", "请输入茶样编号（如 C、No.4）：")
        if not ok or not sid.strip():
            return
        label, ok2 = QInputDialog.getText(self, "新增茶样", "请输入茶样名称：", text=f"生产样 {sid.strip()}")
        if not ok2:
            return
        res_ok, msg = self.controller.add_custom_sample(sid, label)
        if not res_ok:
            QMessageBox.warning(self, "提示", msg)

    def _on_delete_sample(self) -> None:
        sid = self.cmb_sample.currentData()
        if not sid:
            return
        rec = self.controller.records.get(sid)
        if rec is None:
            return
        if rec.is_reference:
            QMessageBox.warning(self, "无法删除", f"茶样「{sid}」为成交参照样，不可删除。")
            return
        ans = QMessageBox.question(
            self,
            "删除茶样",
            f"确认删除茶样「{sid}」（{rec.label}）？\n将同步移除配置及该茶样的专属路径绑定。",
        )
        if ans != QMessageBox.Yes:
            return
        res_ok, msg = self.controller.remove_sample(sid)
        if not res_ok:
            QMessageBox.warning(self, "删除失败", msg)
            return
        self._refresh_sample_combos()
        self._refresh_binding_table()

    def _on_new_round(self) -> None:
        if QMessageBox.question(self, "开启新一轮复做", "确认归档当前轮次记录并开启新一轮复做？") == QMessageBox.Yes:
            self.controller.start_new_round()

    def _on_manual_wrist_snapshot(self) -> None:
        ts = time.strftime("%Y%m%d_%H%M%S")
        path = self.config_mgr.captures_dir / f"wrist_rm65_manual_{ts}.png"
        ok, msg, _ = self.cam_mgr.capture_image(CameraRole.WRIST_RM65, path)
        self._append_log(msg)
        if not ok:
            QMessageBox.warning(self, "拍照失败", msg)

    # ---- Tab 2 ----
    def _current_teach_arm_id(self) -> ArmId:
        return ArmId(self.cmb_teach_arm.currentData())

    def _on_toggle_drag_teach(self) -> None:
        arm_id = self._current_teach_arm_id()
        drv = self.arm_mgr.get_arm(arm_id)
        ok, msg = drv.stop_drag_teach() if drv.is_drag_teaching else drv.start_drag_teach()
        self._append_log(msg)
        if not ok:
            QMessageBox.warning(self, "拖动示教", msg)

    def _on_set_home_pos(self) -> None:
        ok, msg = self.traj_mgr.record_home_position(
            self._current_teach_arm_id(),
            gripper_speed=self.spn_gp_speed.value(),
            gripper_force=self.spn_gp_force.value(),
        )
        self._append_log(msg)
        if ok:
            self._refresh_trajectory_list()
            self._refresh_binding_table()
        else:
            QMessageBox.warning(self, "设置初始位", msg)

    def _on_clear_home_pos(self) -> None:
        _, msg = self.traj_mgr.clear_home_position(self._current_teach_arm_id())
        self._append_log(msg)
        self._refresh_binding_table()

    def _on_gripper_pick(self) -> None:
        arm_id = self._current_teach_arm_id()
        spd = self.spn_gp_speed.value()
        frc = self.spn_gp_force.value()
        self.spn_gp_pos.setValue(0)
        ok, msg = self.arm_mgr.get_arm(arm_id).gripper_pick(spd, frc, block=False)
        self._append_log(msg)
        if ok and self.traj_mgr.is_continuous_recording:
            _, imsg = self.traj_mgr.insert_recording_step(
                TrajectoryStep(StepType.GRIPPER_POS.value, position=0, speed=spd, force=frc, note="夹紧(0)")
            )
            self._append_log(imsg)

    def _on_gripper_release(self) -> None:
        arm_id = self._current_teach_arm_id()
        spd = self.spn_gp_speed.value()
        self.spn_gp_pos.setValue(1000)
        ok, msg = self.arm_mgr.get_arm(arm_id).gripper_release(spd, block=False)
        self._append_log(msg)
        if ok and self.traj_mgr.is_continuous_recording:
            _, imsg = self.traj_mgr.insert_recording_step(
                TrajectoryStep(StepType.GRIPPER_POS.value, position=1000, speed=spd, force=50, note="松开(1000)")
            )
            self._append_log(imsg)

    def _on_gripper_set_pos(self) -> None:
        arm_id = self._current_teach_arm_id()
        pos = self.spn_gp_pos.value()
        spd = self.spn_gp_speed.value()
        frc = self.spn_gp_force.value()
        ok, msg = self.arm_mgr.get_arm(arm_id).gripper_set_position(pos, speed=spd, force=frc, block=False)
        self._append_log(msg)
        if ok and self.traj_mgr.is_continuous_recording:
            _, imsg = self.traj_mgr.insert_recording_step(
                TrajectoryStep(StepType.GRIPPER_POS.value, position=pos, speed=spd, force=frc, note=f"开合度{pos}")
            )
            self._append_log(imsg)

    def _on_cont_start(self) -> None:
        ok, msg = self.traj_mgr.start_continuous_recording(
            self._current_teach_arm_id(), sample_rate_hz=float(self.spn_rec_hz.value())
        )
        self._append_log(msg)
        if ok:
            self.btn_cont_start.setEnabled(False)
            self.btn_cont_stop.setEnabled(True)
        else:
            QMessageBox.warning(self, "连续录制", msg)

    def _on_cont_stop(self) -> None:
        name = self.edt_cont_name.text().strip()
        if not name:
            name, ok = QInputDialog.getText(self, "保存连续轨迹", "请输入轨迹名称：")
            if not ok or not name.strip():
                name = f"连续轨迹_{time.strftime('%H%M%S')}"
        ok, msg, _ = self.traj_mgr.stop_continuous_recording(name)
        self.btn_cont_start.setEnabled(True)
        self.btn_cont_stop.setEnabled(False)
        self._append_log(msg)
        if ok:
            self.edt_cont_name.clear()
            self._refresh_trajectory_list()
            self._refresh_binding_table()
        else:
            QMessageBox.warning(self, "保存失败", msg)

    def _sync_end_effector_panel(self) -> None:
        arm_id = self._current_teach_arm_id()
        drv = self.arm_mgr.get_arm(arm_id)
        if drv.end_effector == EndEffectorType.OYMOTION_ROHAND:
            self.ee_stack.setCurrentIndex(1)
        else:
            self.ee_stack.setCurrentIndex(0)

    def _reload_hand_preset_combo(self, select_name: str = "") -> None:
        cur = select_name or self.cmb_hand_preset.currentText()
        self.cmb_hand_preset.blockSignals(True)
        self.cmb_hand_preset.clear()
        for name in self.config_mgr.config.arm.hand_presets.keys():
            self.cmb_hand_preset.addItem(name)
        idx = self.cmb_hand_preset.findText(cur)
        if idx >= 0:
            self.cmb_hand_preset.setCurrentIndex(idx)
        self.cmb_hand_preset.blockSignals(False)
        self._on_hand_preset_selected()

    def _on_hand_preset_selected(self) -> None:
        """选中手势时自动将其 6 指数值回填到滑块，便于直接查看和再次编辑（不主动触发实机运动）。"""
        name = self.cmb_hand_preset.currentText()
        pose = self.config_mgr.config.arm.hand_presets.get(name)
        if pose and hasattr(self, "hand_sliders") and self.hand_sliders:
            self._set_hand_ui_pose(pose)

    def _current_hand_ui_pose(self) -> List[int]:
        return [spn.value() for spn in self.hand_spinboxes]

    def _set_hand_ui_pose(self, pose: List[int]) -> None:
        self._hand_slider_suppress = True
        try:
            for spn, sld, val in zip(self.hand_spinboxes, self.hand_sliders, pose[:6]):
                v = max(0, min(1000, int(val)))
                spn.setValue(v)
                sld.setValue(v)
        finally:
            self._hand_slider_suppress = False
        if hasattr(self, "bionic_hand"):
            self.bionic_hand.set_pose(self._current_hand_ui_pose())

    def _on_hand_slider_changed(self, _val: int) -> None:
        if hasattr(self, "bionic_hand"):
            self.bionic_hand.set_pose(self._current_hand_ui_pose())
        if self._hand_slider_suppress or not self.chk_hand_live.isChecked():
            return
        self._hand_follow_timer.start()

    def _on_hand_slider_commit(self) -> None:
        if self._hand_slider_suppress or not self.chk_hand_live.isChecked():
            return
        arm_id = self._current_teach_arm_id()
        drv = self.arm_mgr.get_arm(arm_id)
        if drv.end_effector != EndEffectorType.OYMOTION_ROHAND or not drv.is_connected:
            return
        pose = self._current_hand_ui_pose()
        spd = self.spn_gp_speed.value()
        frc = self.spn_gp_force.value()
        # 后台非阻塞下发，保证滑块拖动绝对顺滑不卡顿
        threading.Thread(
            target=drv.set_hand_pose,
            args=(pose, spd, frc, False),
            daemon=True,
        ).start()

    def _execute_hand_pose(self, pose: List[int], label: str = "") -> None:
        arm_id = self._current_teach_arm_id()
        spd = self.spn_gp_speed.value()
        frc = self.spn_gp_force.value()
        self._set_hand_ui_pose(pose)
        ok, msg = self.arm_mgr.get_arm(arm_id).set_hand_pose(pose, speed=spd, force=frc, block=False)
        self._append_log(msg)
        if ok and self.traj_mgr.is_continuous_recording:
            _, imsg = self.traj_mgr.insert_recording_step(
                TrajectoryStep(
                    StepType.HAND_POSE.value,
                    hand_pos=list(pose),
                    hand_posture=label,
                    speed=spd,
                    force=frc,
                    note=label or "灵巧手姿态",
                )
            )
            self._append_log(imsg)

    def _on_run_hand_preset(self) -> None:
        name = self.cmb_hand_preset.currentText()
        pose = self.config_mgr.config.arm.hand_presets.get(name)
        if pose:
            self._execute_hand_pose(pose, label=name)

    def _on_execute_custom_hand_pose(self) -> None:
        self._execute_hand_pose(self._current_hand_ui_pose(), label="自定义手势")

    def _on_read_hand_pose(self) -> None:
        arm_id = self._current_teach_arm_id()
        ok, pose = self.arm_mgr.get_arm(arm_id).get_hand_pose()
        if ok:
            self._set_hand_ui_pose(pose)
            self._append_log(f"已读取 {arm_id.display_name} 灵巧手当前姿态: {pose}")
        else:
            QMessageBox.warning(self, "读取灵巧手", "未能读取灵巧手当前姿态，请检查连接")

    def _on_save_hand_preset(self) -> None:
        name, ok = QInputDialog.getText(self, "新建手势预设", "请输入新手势名称（如：抓料杯2）：")
        if not ok or not name.strip():
            return
        pname = name.strip()
        if pname in self.config_mgr.config.arm.hand_presets:
            if QMessageBox.question(self, "手势已存在", f"手势「{pname}」已存在，是否覆盖？") != QMessageBox.Yes:
                return
        pose = self._current_hand_ui_pose()
        self.config_mgr.config.arm.hand_presets[pname] = pose
        self.config_mgr.save()
        self._reload_hand_preset_combo(select_name=pname)
        self._append_log(f"已新建灵巧手预设手势「{pname}」: {pose}")

    def _on_update_hand_preset(self) -> None:
        name = self.cmb_hand_preset.currentText().strip()
        if not name:
            QMessageBox.information(self, "保存修改", "当前没有选中的手势，请先点击「+ 新建手势」")
            return
        pose = self._current_hand_ui_pose()
        self.config_mgr.config.arm.hand_presets[name] = pose
        self.config_mgr.save()
        self._append_log(f"✓ 已更新手势「{name}」的参数为: {pose}")

    def _on_rename_hand_preset(self) -> None:
        old_name = self.cmb_hand_preset.currentText().strip()
        if not old_name:
            return
        new_name, ok = QInputDialog.getText(self, "修改手势名称", "请输入新的手势名称：", text=old_name)
        if not ok or not new_name.strip():
            return
        new_name = new_name.strip()
        if new_name == old_name:
            return
        presets = self.config_mgr.config.arm.hand_presets
        if new_name in presets:
            QMessageBox.warning(self, "改名失败", f"手势名称「{new_name}」已存在，请换一个名称")
            return
        # 保持字典顺序替换键名
        updated = {}
        for k, v in presets.items():
            updated[new_name if k == old_name else k] = v
        self.config_mgr.config.arm.hand_presets = updated
        self.config_mgr.save()
        self._reload_hand_preset_combo(select_name=new_name)
        self._append_log(f"已将手势「{old_name}」重命名为「{new_name}」")

    def _on_delete_hand_preset(self) -> None:
        name = self.cmb_hand_preset.currentText().strip()
        if not name:
            return
        if QMessageBox.question(self, "删除手势", f"确认删除快捷手势「{name}」？") != QMessageBox.Yes:
            return
        self.config_mgr.config.arm.hand_presets.pop(name, None)
        self.config_mgr.save()
        self._reload_hand_preset_combo()
        self._append_log(f"已删除灵巧手预设手势「{name}」")

    def _format_wp_step(self, idx: int, step: TrajectoryStep) -> str:
        st = step.step_type
        if st == StepType.JOINT_MOVE.value:
            j_str = str([round(float(j), 1) for j in step.joints])
            if step.hand_pos is not None:
                return f"[{idx}] 路点(臂速{step.speed}%): {j_str} | 灵巧手:{step.hand_pos}"
            if step.gripper_pos is not None:
                return (
                    f"[{idx}] 路点(臂速{step.speed}%): {j_str} | "
                    f"夹爪:{step.gripper_pos} (速{step.gripper_speed}%,力{step.gripper_force}%)"
                )
            return f"[{idx}] 路点(臂速{step.speed}%): {j_str} (无末端动作)"
        if st == StepType.JOINT_CANFD.value:
            j_str = str([round(float(j), 1) for j in step.joints])
            return f"[{idx}] 连续点({step.duration:.2f}s): {j_str}"
        if st == StepType.HAND_POSE.value:
            return f"[{idx}] 灵巧手姿态: {step.hand_pos} (速{step.speed}%, 力{step.force}%)"
        if st == StepType.GRIPPER_POS.value:
            return f"[{idx}] 夹爪开合度: {step.position} (速度{step.speed}%, 力度{step.force}%)"
        if st == StepType.GRIPPER_PICK.value:
            return f"[{idx}] 夹爪夹紧 (速{step.speed}%, 力{step.force}%)"
        if st == StepType.GRIPPER_RELEASE.value:
            return f"[{idx}] 夹爪松开 (速{step.speed}%)"
        if st == StepType.WAIT.value:
            return f"[{idx}] 等待 {step.duration} 秒"
        return f"[{idx}] {st}"

    def _refresh_wp_list(self, select_row: int = -1) -> None:
        self.lst_wp_steps.clear()
        for i, step in enumerate(self._wp_steps, start=1):
            self.lst_wp_steps.addItem(self._format_wp_step(i, step))
        if 0 <= select_row < len(self._wp_steps):
            self.lst_wp_steps.setCurrentRow(select_row)

    def _capture_current_joint_step(self, note: str = "") -> TrajectoryStep | None:
        arm_id = self._current_teach_arm_id()
        drv = self.arm_mgr.get_arm(arm_id)
        ok, joints = drv.get_joint_degrees()
        if not ok:
            QMessageBox.warning(self, "记录路点", f"无法读取 {arm_id.display_name} 关节角，请先连接机械臂")
            return None

        g_pos = None
        h_pos = None
        g_spd = self.spn_gp_speed.value()
        g_frc = self.spn_gp_force.value()
        if self.chk_wp_with_gripper.isChecked():
            if drv.end_effector == EndEffectorType.OYMOTION_ROHAND:
                h_ok, cur_h = drv.get_hand_pose()
                h_pos = cur_h if h_ok else self._current_hand_ui_pose()
                self._set_hand_ui_pose(h_pos)
            elif drv.end_effector == EndEffectorType.ZHIXING_GRIPPER:
                g_ok, cur_pos = drv.get_gripper_position()
                if g_ok:
                    g_pos = cur_pos
                    self.spn_gp_pos.setValue(cur_pos)

        arm_spd = self.spn_wp_arm_speed.value()
        return TrajectoryStep(
            step_type=StepType.JOINT_MOVE.value,
            joints=joints,
            speed=arm_spd,
            note=note or f"路点{len(self._wp_steps) + 1}",
            gripper_pos=g_pos,
            gripper_speed=g_spd,
            gripper_force=g_frc,
            hand_pos=h_pos,
        )

    def _on_wp_add_joint(self) -> None:
        step = self._capture_current_joint_step()
        if step is None:
            return
        self._wp_steps.append(step)
        self._refresh_wp_list(select_row=len(self._wp_steps) - 1)

    def _on_wp_insert_joint(self) -> None:
        step = self._capture_current_joint_step()
        if step is None:
            return
        row = self.lst_wp_steps.currentRow()
        insert_idx = row + 1 if 0 <= row < len(self._wp_steps) else len(self._wp_steps)
        self._wp_steps.insert(insert_idx, step)
        self._refresh_wp_list(select_row=insert_idx)
        self._append_log(f"已在第 {insert_idx + 1} 步插入新路点")

    def _on_wp_replace_step(self) -> None:
        row = self.lst_wp_steps.currentRow()
        if not (0 <= row < len(self._wp_steps)):
            QMessageBox.information(self, "覆盖步骤", "请先在左侧路点列表中选中要修改的步骤")
            return
        old = self._wp_steps[row]
        if old.step_type == StepType.WAIT.value:
            sec = round(self.spn_wp_wait.value(), 2)
            self._wp_steps[row] = TrajectoryStep(step_type=StepType.WAIT.value, duration=sec, note=old.note)
            self._refresh_wp_list(select_row=row)
            self._append_log(f"已更新第 {row + 1} 步为等待 {sec} 秒")
            return
        if old.step_type in (StepType.HAND_POSE.value, StepType.GRIPPER_POS.value, StepType.GRIPPER_PICK.value, StepType.GRIPPER_RELEASE.value):
            arm_id = self._current_teach_arm_id()
            drv = self.arm_mgr.get_arm(arm_id)
            spd = self.spn_gp_speed.value()
            frc = self.spn_gp_force.value()
            if drv.end_effector == EndEffectorType.OYMOTION_ROHAND:
                pose = self._current_hand_ui_pose()
                self._wp_steps[row] = TrajectoryStep(
                    step_type=StepType.HAND_POSE.value,
                    hand_pos=pose,
                    speed=spd,
                    force=frc,
                    note=old.note or "灵巧手姿态",
                )
            else:
                pos = self.spn_gp_pos.value()
                self._wp_steps[row] = TrajectoryStep(
                    step_type=StepType.GRIPPER_POS.value,
                    position=pos,
                    speed=spd,
                    force=frc,
                    note=old.note or f"开合度{pos}",
                )
            self._refresh_wp_list(select_row=row)
            self._append_log(f"已用当前末端参数覆盖第 {row + 1} 步")
            return

        new_step = self._capture_current_joint_step(note=old.note)
        if new_step is None:
            return
        self._wp_steps[row] = new_step
        self._refresh_wp_list(select_row=row)
        self._append_log(f"已用当前机械臂位置与末端姿态覆盖第 {row + 1} 步")

    def _on_wp_move_step(self, delta: int) -> None:
        row = self.lst_wp_steps.currentRow()
        target = row + delta
        if not (0 <= row < len(self._wp_steps) and 0 <= target < len(self._wp_steps)):
            return
        self._wp_steps[row], self._wp_steps[target] = self._wp_steps[target], self._wp_steps[row]
        self._refresh_wp_list(select_row=target)

    def _on_wp_edit_step_param(self) -> None:
        row = self.lst_wp_steps.currentRow()
        if not (0 <= row < len(self._wp_steps)):
            QMessageBox.information(self, "修改参数", "请先选中要修改参数的步骤")
            return
        step = self._wp_steps[row]
        if step.step_type == StepType.JOINT_MOVE.value:
            new_spd, ok = QInputDialog.getInt(
                self,
                f"修改第 {row + 1} 步臂速",
                "机械臂运动速度百分比（1~100%）：",
                int(step.speed or self.config_mgr.config.arm.default_speed),
                1,
                100,
                1,
            )
            if ok:
                step.speed = new_spd
                self._refresh_wp_list(select_row=row)
        elif step.step_type == StepType.WAIT.value:
            new_sec, ok = QInputDialog.getDouble(
                self,
                f"修改第 {row + 1} 步等待时长",
                "等待秒数（0.1~60.0 秒）：",
                float(step.duration or 0.5),
                0.1,
                60.0,
                2,
            )
            if ok:
                step.duration = round(new_sec, 2)
                self._refresh_wp_list(select_row=row)
        elif step.step_type == StepType.GRIPPER_POS.value:
            new_pos, ok = QInputDialog.getInt(
                self,
                f"修改第 {row + 1} 步夹爪开合度",
                "目标开合度（0=全闭 ~ 1000=全开）：",
                int(step.position),
                0,
                1000,
                10,
            )
            if ok:
                step.position = new_pos
                self._refresh_wp_list(select_row=row)
        else:
            QMessageBox.information(
                self,
                "修改参数",
                "该类型步骤请先在上方调整机械臂/末端姿态后，点击「↻ 覆盖此步」更新。",
            )

    def _on_wp_goto_step(self) -> None:
        row = self.lst_wp_steps.currentRow()
        if not (0 <= row < len(self._wp_steps)):
            QMessageBox.information(self, "单步到达", "请先在左侧路点列表中选中要到达的步骤")
            return
        step = copy.deepcopy(self._wp_steps[row])
        arm_id = self._current_teach_arm_id()
        drv = self.arm_mgr.get_arm(arm_id)
        if not drv.is_connected:
            QMessageBox.warning(self, "单步到达", f"{arm_id.display_name} 未连接")
            return

        def _run_one():
            if drv.is_drag_teaching:
                drv.stop_drag_teach()
            st = step.step_type
            ok, msg = True, ""
            if st in (StepType.JOINT_MOVE.value, StepType.JOINT_CANFD.value):
                spd = step.speed or self.config_mgr.config.arm.default_speed
                ok, msg = drv.move_j(step.joints, speed=spd, block=True)
                if ok and step.hand_pos is not None:
                    ok, msg = drv.set_hand_pose(
                        step.hand_pos,
                        speed=step.gripper_speed or 50,
                        force=step.gripper_force or 40,
                        block=True,
                    )
                elif ok and step.gripper_pos is not None:
                    ok, msg = drv.gripper_set_position(
                        position=step.gripper_pos,
                        speed=step.gripper_speed or 50,
                        force=step.gripper_force or 40,
                        block=True,
                    )
            elif st == StepType.HAND_POSE.value and step.hand_pos is not None:
                ok, msg = drv.set_hand_pose(step.hand_pos, speed=step.speed or 50, force=step.force or 40, block=True)
            elif st == StepType.GRIPPER_POS.value:
                ok, msg = drv.gripper_set_position(step.position, speed=step.speed or 50, force=step.force or 40, block=True)
            elif st == StepType.GRIPPER_PICK.value:
                ok, msg = drv.gripper_pick(speed=step.speed or 50, force=step.force or 40, block=True)
            elif st == StepType.GRIPPER_RELEASE.value:
                ok, msg = drv.gripper_release(speed=step.speed or 50, block=True)
            elif st == StepType.WAIT.value:
                time.sleep(max(0.0, float(step.duration)))
                ok, msg = True, f"等待 {step.duration}s 完成"

            if ok:
                self.controller._log(f"单步执行第 {row + 1} 步完成: {msg}")
            else:
                self.controller.error_occurred.emit(f"单步执行第 {row + 1} 步失败: {msg}")

        threading.Thread(target=_run_one, daemon=True).start()

    def _on_wp_add_gripper(self, st: StepType) -> None:
        spd = self.spn_gp_speed.value()
        frc = self.spn_gp_force.value()
        pos = 0 if st == StepType.GRIPPER_PICK else 1000
        step = TrajectoryStep(step_type=StepType.GRIPPER_POS.value, position=pos, speed=spd, force=frc)
        self._wp_steps.append(step)
        self._refresh_wp_list(select_row=len(self._wp_steps) - 1)

    def _on_wp_add_gripper_pos(self) -> None:
        arm_id = self._current_teach_arm_id()
        drv = self.arm_mgr.get_arm(arm_id)
        spd = self.spn_gp_speed.value()
        frc = self.spn_gp_force.value()
        if drv.end_effector == EndEffectorType.OYMOTION_ROHAND:
            pose = self._current_hand_ui_pose()
            step = TrajectoryStep(
                step_type=StepType.HAND_POSE.value,
                hand_pos=pose,
                speed=spd,
                force=frc,
                note="灵巧手姿态",
            )
            self._wp_steps.append(step)
            self._refresh_wp_list(select_row=len(self._wp_steps) - 1)
            return
        pos = self.spn_gp_pos.value()
        step = TrajectoryStep(
            step_type=StepType.GRIPPER_POS.value,
            position=pos,
            speed=spd,
            force=frc,
            note=f"开合度{pos}",
        )
        self._wp_steps.append(step)
        self._refresh_wp_list(select_row=len(self._wp_steps) - 1)

    def _on_wp_add_wait(self) -> None:
        sec = round(self.spn_wp_wait.value(), 2)
        self._wp_steps.append(TrajectoryStep(step_type=StepType.WAIT.value, duration=sec))
        self._refresh_wp_list(select_row=len(self._wp_steps) - 1)

    def _on_wp_delete_step(self) -> None:
        row = self.lst_wp_steps.currentRow()
        if 0 <= row < len(self._wp_steps):
            self._wp_steps.pop(row)
            next_row = min(row, len(self._wp_steps) - 1)
            self._refresh_wp_list(select_row=next_row)

    def _on_wp_clear(self) -> None:
        self._wp_steps.clear()
        self.lst_wp_steps.clear()

    def _on_wp_save(self) -> None:
        name = self.edt_wp_name.text().strip()
        if not name:
            QMessageBox.warning(self, "保存路点轨迹", "请先输入轨迹名称")
            return
        if not self._wp_steps:
            QMessageBox.warning(self, "保存路点轨迹", "当前尚未记录任何路点或夹爪动作")
            return
        arm_id = self._current_teach_arm_id()
        for idx, s in enumerate(self._wp_steps, start=1):
            if s.step_type in (StepType.JOINT_MOVE.value, StepType.JOINT_CANFD.value) and len(s.joints) != arm_id.dof:
                QMessageBox.warning(
                    self,
                    "自由度不匹配",
                    f"第 {idx} 步包含 {len(s.joints)} 个关节角，但当前选中的 {arm_id.display_name} 为 {arm_id.dof} 轴。\n"
                    "请确认上方选择的机械臂与轨迹所属机械臂一致！",
                )
                return

        existing = self.traj_mgr.get_trajectory(name)
        has_canfd = any(s.step_type == StepType.JOINT_CANFD.value for s in self._wp_steps)
        traj = Trajectory(
            name=name,
            arm_id=arm_id.value,
            dof=arm_id.dof,
            mode=TrajectoryMode.CONTINUOUS.value if has_canfd else TrajectoryMode.WAYPOINT.value,
            sample_rate_hz=existing.sample_rate_hz if existing else 20.0,
            steps=copy.deepcopy(self._wp_steps),
            description=existing.description if existing else "",
            created_at=existing.created_at if existing else time.time(),
        )
        ok, msg = self.traj_mgr.save_trajectory(traj)
        self._append_log(msg)
        if ok:
            self.edt_wp_name.clear()
            self._on_wp_clear()
            self._refresh_trajectory_list()
            self._refresh_binding_table()
        else:
            QMessageBox.warning(self, "保存失败", msg)

    def _on_edit_selected_traj(self) -> None:
        name = self._selected_traj_name()
        if not name:
            QMessageBox.information(self, "编辑轨迹", "请先在「已保存轨迹库」中选中一条轨迹")
            return
        traj = self.traj_mgr.get_trajectory(name)
        if traj is None:
            return
        if self._wp_steps and self.edt_wp_name.text().strip() != name:
            ans = QMessageBox.question(
                self,
                "加载轨迹编辑",
                f"左侧编辑器当前还有 {len(self._wp_steps)} 个未保存步骤，确认加载「{name}」覆盖当前编辑区？",
            )
            if ans != QMessageBox.Yes:
                return

        # 自动切换到该轨迹所属的机械臂与关键路点模式
        arm_idx = self.cmb_teach_arm.findData(traj.arm_id)
        if arm_idx >= 0:
            self.cmb_teach_arm.setCurrentIndex(arm_idx)
        self.cmb_rec_mode.setCurrentIndex(1)

        self._wp_steps = copy.deepcopy(traj.steps)
        self.edt_wp_name.setText(traj.name)
        self._refresh_wp_list(select_row=0 if self._wp_steps else -1)
        self._append_log(
            f"已加载轨迹「{traj.name}」（{ArmId(traj.arm_id).display_name}，共 {len(self._wp_steps)} 步）到左侧编辑器，"
            "微调后点击「保存轨迹」即可原名覆盖更新（既有绑定保持不变）。"
        )

    def _refresh_trajectory_list(self) -> None:
        trajs = self.traj_mgr.list_trajectories()
        self.tbl_trajs.setRowCount(len(trajs))
        for r, t in enumerate(trajs):
            self.tbl_trajs.setRowHeight(r, 36)
            arm_lbl = ArmId(t.arm_id).display_name
            mode_lbl = "连续采样" if t.mode == TrajectoryMode.CONTINUOUS.value else "关键路点"
            for c, val in enumerate([t.name, arm_lbl, mode_lbl, str(len(t.steps))]):
                item = QTableWidgetItem(val)
                item.setTextAlignment(Qt.AlignCenter)
                self.tbl_trajs.setItem(r, c, item)

    def _selected_traj_name(self) -> str:
        row = self.tbl_trajs.currentRow()
        if row < 0:
            return ""
        item = self.tbl_trajs.item(row, 0)
        return item.text() if item else ""

    def _on_test_selected_traj(self) -> None:
        name = self._selected_traj_name()
        if not name:
            QMessageBox.information(self, "试运行", "请先在列表中选中一条轨迹")
            return

        def _run():
            ok, msg = self.traj_mgr.execute_trajectory(name, progress_cb=self.controller._log)
            if not ok:
                self.controller.error_occurred.emit(msg)

        threading.Thread(target=_run, daemon=True).start()

    def _on_adjust_selected_traj_speed(self) -> None:
        name = self._selected_traj_name()
        if not name:
            QMessageBox.information(self, "调整臂速", "请先在列表中选中一条轨迹")
            return
        traj = self.traj_mgr.get_trajectory(name)
        cur_spd = self.config_mgr.config.arm.default_speed
        if traj:
            for s in traj.steps:
                if s.step_type == StepType.JOINT_MOVE.value and s.speed:
                    cur_spd = int(s.speed)
                    break
        new_spd, ok = QInputDialog.getInt(
            self,
            "调整轨迹机械臂速度",
            f"设置轨迹「{name}」所有路点的机械臂速度百分比（1~100%）：",
            cur_spd,
            1,
            100,
            1,
        )
        if ok:
            res_ok, msg = self.traj_mgr.update_trajectory_arm_speed(name, new_spd)
            self._append_log(msg)
            if not res_ok:
                QMessageBox.warning(self, "调整失败", msg)

    def _on_rename_selected_traj(self) -> None:
        old = self._selected_traj_name()
        if not old:
            return
        new_name, ok = QInputDialog.getText(self, "重命名轨迹", "请输入新名称：", text=old)
        if ok and new_name.strip():
            res_ok, msg = self.traj_mgr.rename_trajectory(old, new_name)
            self._append_log(msg)
            if res_ok:
                self._refresh_trajectory_list()
                self._refresh_binding_table()
            else:
                QMessageBox.warning(self, "重命名失败", msg)

    def _on_delete_selected_traj(self) -> None:
        name = self._selected_traj_name()
        if not name:
            return
        if QMessageBox.question(self, "删除轨迹", f"确认删除轨迹「{name}」？") == QMessageBox.Yes:
            _, msg = self.traj_mgr.delete_trajectory(name)
            self._append_log(msg)
            self._refresh_trajectory_list()
            self._refresh_binding_table()

    def _on_create_demo_trajs(self) -> None:
        msg = self.controller.create_demo_mock_trajectories_and_bind()
        self._refresh_trajectory_list()
        self._refresh_binding_table()
        QMessageBox.information(self, "演示路径", msg)

    def _refresh_binding_table(self) -> None:
        scope = self.cmb_bind_scope.currentData() or TrajectoryManager.GLOBAL_KEY
        slots = list(OperationSlot)
        self.tbl_bindings.setRowCount(len(slots))

        for row, slot in enumerate(slots):
            self.tbl_bindings.setRowHeight(row, 42)
            self.tbl_bindings.setItem(row, 0, QTableWidgetItem(slot.display_name))

            direct = self.traj_mgr.get_direct_binding(slot, scope)
            resolved = self.traj_mgr.resolve_binding(slot, scope)
            if direct:
                bound_txt = direct
            elif resolved and scope != TrajectoryManager.GLOBAL_KEY:
                bound_txt = f"(继承) {resolved.name}"
            else:
                bound_txt = "未绑定"
            b_item = QTableWidgetItem(bound_txt)
            b_item.setTextAlignment(Qt.AlignCenter)
            self.tbl_bindings.setItem(row, 1, b_item)

            cmb = QComboBox()
            for t in self.traj_mgr.list_trajectories(arm_id=slot.arm_id):
                cmb.addItem(t.name, t.name)
            if direct:
                idx = cmb.findData(direct)
                if idx >= 0:
                    cmb.setCurrentIndex(idx)
            self.tbl_bindings.setCellWidget(row, 2, cmb)

            btn_box = QWidget()
            hl = QHBoxLayout(btn_box)
            hl.setContentsMargins(4, 3, 4, 3)
            hl.setSpacing(6)
            btn_b = QPushButton("绑定")
            btn_b.setObjectName("btnSuccess")
            btn_u = QPushButton("解绑")
            btn_u.setObjectName("btnSecondary")
            btn_b.clicked.connect(lambda _=False, s=slot, c=cmb, sc=scope: self._bind_slot(s, c, sc))
            btn_u.clicked.connect(lambda _=False, s=slot, sc=scope: self._unbind_slot(s, sc))
            hl.addWidget(btn_b)
            hl.addWidget(btn_u)
            self.tbl_bindings.setCellWidget(row, 3, btn_box)

    def _bind_slot(self, slot: OperationSlot, cmb: QComboBox, scope: str) -> None:
        tname = cmb.currentData()
        if not tname:
            QMessageBox.warning(self, "绑定失败", f"当前没有属于 {slot.arm_id.display_name} 的已保存轨迹")
            return
        ok, msg = self.traj_mgr.bind_operation(slot, tname, sample_id=scope)
        self._append_log(msg)
        if ok:
            self._refresh_binding_table()
        else:
            QMessageBox.warning(self, "绑定失败", msg)

    def _unbind_slot(self, slot: OperationSlot, scope: str) -> None:
        _, msg = self.traj_mgr.unbind_operation(slot, sample_id=scope)
        self._append_log(msg)
        self._refresh_binding_table()

    # ---- Tab 3 ----
    def _load_settings_to_ui(self) -> None:
        cfg = self.config_mgr.config
        for item, cb in self.rule_checks.items():
            cb.setChecked(item in cfg.rules.focus_items)
        self.spn_frag_th.setValue(cfg.rules.fragment_diff_threshold_pct)
        self.spn_de_th.setValue(cfg.rules.delta_e_threshold)
        self.spn_steep_tol.setValue(cfg.rules.steep_tolerance_s)
        self.txt_rule_note.setPlainText(cfg.rules.custom_rule_note)

        self.spn_water_s.setValue(cfg.timer.water_wait_seconds)
        self.spn_steep_s.setValue(cfg.timer.steep_wait_seconds)

        self.edt_ai_url.setText(cfg.ai.api_base_url)
        self.edt_ai_key.setText(cfg.ai.api_key)
        self.edt_ai_model.setText(cfg.ai.model)

        self.edt_arm1_ip.setText(cfg.arm.arm1_ip)
        self.edt_arm2_ip.setText(cfg.arm.arm2_ip)
        self.spn_arm_speed.setValue(cfg.arm.default_speed)
        self.chk_arm_mock.setChecked(cfg.arm.mock_mode)

        self.cmb_raw_usb.setEditText(cfg.camera.raw_usb)
        self.cmb_brew1_usb.setEditText(cfg.camera.brew1_usb)
        self.cmb_brew2_usb.setEditText(cfg.camera.brew2_usb)
        self.cmb_overview_usb.setEditText(cfg.camera.overview_usb)
        self.cmb_rm65_sn.setEditText(cfg.camera.wrist_rm65_serial)
        self.cmb_rm75_sn.setEditText(cfg.camera.wrist_rm75_serial)
        self.chk_lock_exp.setChecked(cfg.camera.lock_exposure)
        self.spn_exp_val.setValue(cfg.camera.exposure_value)
        self.chk_lock_wb.setChecked(cfg.camera.lock_white_balance)
        self.spn_wb_val.setValue(cfg.camera.white_balance_value)
        self.chk_cam_mock.setChecked(cfg.camera.mock_mode)

        vai = cfg.vision_ai
        self.chk_enable_yolo_ar.setChecked(vai.enable_raw_yolo_ar)
        self.edt_yolo_model.setText(vai.yolo_model_path)
        self.spn_yolo_conf.setValue(vai.yolo_conf_threshold)
        self.edt_yolo_classes.setText(vai.yolo_class_names)
        self.chk_enable_water_ai.setChecked(vai.enable_water_cutoff_detect)
        w_idx = self.cmb_water_cam.findData(vai.water_camera_role)
        if w_idx >= 0:
            self.cmb_water_cam.setCurrentIndex(w_idx)
        self._water_roi_cache = list(vai.water_roi) if len(vai.water_roi) == 4 else [0.28, 0.16, 0.44, 0.66]
        self.lbl_water_roi.setText(f"ROI: {[round(x, 3) for x in self._water_roi_cache]}")
        self.spn_water_guard.setValue(vai.water_min_guard_s)
        self.spn_water_stop_s.setValue(vai.water_stop_confirm_s)
        self.spn_water_th.setValue(vai.water_flow_threshold)

    def _on_browse_yolo_model(self) -> None:
        fpath, _ = QFileDialog.getOpenFileName(
            self,
            "选择训练好的 YOLO 模型权重",
            str(self.config_mgr.models_dir),
            "YOLO 模型 (*.onnx *.pt);;所有文件 (*.*)",
        )
        if fpath:
            self.edt_yolo_model.setText(fpath)

    def _on_calibrate_water_roi(self) -> None:
        role_val = self.cmb_water_cam.currentData() or CameraRole.WRIST_RM75.value
        try:
            role = CameraRole(role_val)
        except Exception:
            role = CameraRole.WRIST_RM75
        dlg = WaterRoiDialog(self.cam_mgr, role, self._water_roi_cache, parent=self)
        if dlg.exec_() == WaterRoiDialog.Accepted:
            self._water_roi_cache = dlg.get_roi()
            self.lbl_water_roi.setText(f"ROI: {self._water_roi_cache}")
            self._append_log(f"已更新出水口检测 ROI（{role.display_name}）：{self._water_roi_cache}，请点击「保存并立即应用」生效。")

    def _on_scan_usb(self) -> None:
        devs = list_connected_usb_cameras()
        if not devs:
            QMessageBox.information(self, "扫描 USB 摄像头", "未检测到可用的普通 USB 摄像头（已自动排除 D405 节点）。")
            return
        for cmb in (self.cmb_raw_usb, self.cmb_brew1_usb, self.cmb_brew2_usb, self.cmb_overview_usb):
            cur = cmb.currentText()
            cmb.clear()
            for d in devs:
                cmb.addItem(d["device"])
            cmb.setEditText(cur)
        info = "\n".join(f"- {d['device']} ({d['name']})" for d in devs)
        QMessageBox.information(self, "扫描 USB 摄像头成功", f"检测到 {len(devs)} 台 USB 摄像头：\n{info}")

    def _on_scan_d405(self) -> None:
        devs = list_connected_d405_devices()
        if not devs:
            QMessageBox.information(self, "扫描 D405", "未检测到已接入的 RealSense D405 设备。")
            return
        for cmb in (self.cmb_rm65_sn, self.cmb_rm75_sn):
            cur = cmb.currentText()
            cmb.clear()
            for d in devs:
                cmb.addItem(d["serial"])
            cmb.setEditText(cur)
        info = "\n".join(f"- {d['name']} | SN: {d['serial']} (FW: {d['firmware']})" for d in devs)
        QMessageBox.information(self, "扫描 D405 成功", f"检测到 {len(devs)} 台 RealSense 设备：\n{info}")

    def _on_save_settings(self) -> None:
        cfg = self.config_mgr.config
        cfg.rules.focus_items = [k for k, cb in self.rule_checks.items() if cb.isChecked()]
        cfg.rules.fragment_diff_threshold_pct = float(self.spn_frag_th.value())
        cfg.rules.delta_e_threshold = float(self.spn_de_th.value())
        cfg.rules.steep_tolerance_s = int(self.spn_steep_tol.value())
        cfg.rules.custom_rule_note = self.txt_rule_note.toPlainText().strip()

        cfg.timer.water_wait_seconds = int(self.spn_water_s.value())
        cfg.timer.steep_wait_seconds = int(self.spn_steep_s.value())

        cfg.ai.api_base_url = self.edt_ai_url.text().strip()
        cfg.ai.api_key = self.edt_ai_key.text().strip()
        cfg.ai.model = self.edt_ai_model.text().strip() or "deepseek-chat"

        arm_changed = (
            cfg.arm.arm1_ip != self.edt_arm1_ip.text().strip()
            or cfg.arm.arm2_ip != self.edt_arm2_ip.text().strip()
            or cfg.arm.mock_mode != self.chk_arm_mock.isChecked()
        )
        cfg.arm.arm1_ip = self.edt_arm1_ip.text().strip()
        cfg.arm.arm2_ip = self.edt_arm2_ip.text().strip()
        cfg.arm.default_speed = int(self.spn_arm_speed.value())
        cfg.arm.mock_mode = self.chk_arm_mock.isChecked()

        cfg.camera.raw_usb = self.cmb_raw_usb.currentText().strip()
        cfg.camera.brew1_usb = self.cmb_brew1_usb.currentText().strip()
        cfg.camera.brew2_usb = self.cmb_brew2_usb.currentText().strip()
        cfg.camera.overview_usb = self.cmb_overview_usb.currentText().strip()
        cfg.camera.wrist_rm65_serial = self.cmb_rm65_sn.currentText().strip()
        cfg.camera.wrist_rm75_serial = self.cmb_rm75_sn.currentText().strip()
        cfg.camera.lock_exposure = self.chk_lock_exp.isChecked()
        cfg.camera.exposure_value = int(self.spn_exp_val.value())
        cfg.camera.lock_white_balance = self.chk_lock_wb.isChecked()
        cfg.camera.white_balance_value = int(self.spn_wb_val.value())
        cfg.camera.mock_mode = self.chk_cam_mock.isChecked()

        cfg.vision_ai.enable_raw_yolo_ar = self.chk_enable_yolo_ar.isChecked()
        cfg.vision_ai.yolo_model_path = self.edt_yolo_model.text().strip()
        cfg.vision_ai.yolo_conf_threshold = float(self.spn_yolo_conf.value())
        cfg.vision_ai.yolo_class_names = self.edt_yolo_classes.text().strip() or "茶球,碎片,茶梗,茶盘"
        cfg.vision_ai.enable_water_cutoff_detect = self.chk_enable_water_ai.isChecked()
        cfg.vision_ai.water_camera_role = str(self.cmb_water_cam.currentData() or CameraRole.WRIST_RM75.value)
        cfg.vision_ai.water_roi = list(self._water_roi_cache)
        cfg.vision_ai.water_min_guard_s = float(self.spn_water_guard.value())
        cfg.vision_ai.water_stop_confirm_s = float(self.spn_water_stop_s.value())
        cfg.vision_ai.water_flow_threshold = float(self.spn_water_th.value())

        self.config_mgr.save(cfg)
        self.controller.reviewer.update_config(cfg.ai, cfg.rules)
        self.controller.reconfigure_vision_ai()
        if arm_changed:
            self.arm_mgr.reconfigure(cfg.arm)
        self.cam_mgr.reconfigure(cfg.camera)
        # 通知大屏立即按最新勾选的检测规则刷新对照表列
        self.controller.records_updated.emit()

        self._append_log("✓ 已保存并应用全部系统配置。")
        QMessageBox.information(self, "配置已保存", "规则、计时、AI/AR 视觉增强、双臂与 6 路摄像头配置已保存并生效。")

    def closeEvent(self, event) -> None:
        self._ui_timer.stop()
        self.cam_mgr.stop_all()
        self.arm_mgr.disconnect_all()
        self.display_win.close()
        super().closeEvent(event)
