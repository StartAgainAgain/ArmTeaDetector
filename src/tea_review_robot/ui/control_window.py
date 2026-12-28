"""控制 UI 窗口（操作端：UML 流程控制、双模式拖拽路径示教与操作绑定、规则与设备配置、三路 D405 预览）。"""

from __future__ import annotations

from typing import Dict, List
import threading
import time

from qtpy.QtCore import Qt, QTimer
from qtpy.QtWidgets import (
    QCheckBox,
    QComboBox,
    QDoubleSpinBox,
    QFormLayout,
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
    QSpinBox,
    QSplitter,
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
from tea_review_robot.ui.styles import CONTROL_UI_STYLE, bgr_to_qpixmap
from tea_review_robot.vision.barcode_scanner import BarcodeScanner
from tea_review_robot.vision.camera_manager import CameraManager, list_connected_d405_devices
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

        # 关键路点模式暂存步骤
        self._wp_steps: List[TrajectoryStep] = []
        self._last_wrist_code: str = ""

        self.setWindowTitle("珠茶智能辅助审评机器人 — 控制终端")
        self.resize(1460, 880)
        self.setStyleSheet(CONTROL_UI_STYLE)

        self._build_ui()
        self._connect_signals()
        self._refresh_sample_combos()
        self._refresh_trajectory_list()
        self._refresh_binding_table()
        self._load_settings_to_ui()
        self._update_workflow_buttons(self.controller.stage)

        # 定时刷新 3 路相机预览、关节角与状态栏
        self._ui_timer = QTimer(self)
        self._ui_timer.timeout.connect(self._on_ui_tick)
        self._ui_timer.start(120)

    # ==================================================================
    # UI 构建
    # ==================================================================
    def _build_ui(self) -> None:
        central = QWidget()
        self.setCentralWidget(central)
        root = QVBoxLayout(central)
        root.setContentsMargins(10, 8, 10, 8)
        root.setSpacing(8)

        # ---- 顶部设备状态与安全控制栏 ----
        top_bar = QHBoxLayout()
        self.lbl_arm1_status = QLabel("1号臂 RM65: 未连接")
        self.lbl_arm2_status = QLabel("2号臂 RM75: 未连接")
        self.lbl_cam_status = QLabel("D405相机: 初始化中")
        for lbl in (self.lbl_arm1_status, self.lbl_arm2_status, self.lbl_cam_status):
            lbl.setStyleSheet("padding:4px 8px; background:#e5e7eb; border-radius:4px; font-weight:bold;")

        btn_connect = QPushButton("连接双臂")
        btn_connect.setObjectName("btnSuccess")
        btn_connect.clicked.connect(self._on_connect_arms)

        btn_home = QPushButton("双臂回初始位")
        btn_home.clicked.connect(self.controller.move_arms_to_home)

        btn_clear_err = QPushButton("清除报错")
        btn_clear_err.setObjectName("btnSecondary")
        btn_clear_err.clicked.connect(self._on_clear_errors)

        btn_show_disp = QPushButton("显示/置顶大屏窗口")
        btn_show_disp.setObjectName("btnWarning")
        btn_show_disp.clicked.connect(self._on_show_display_window)

        btn_estop = QPushButton("🛑 紧急停止")
        btn_estop.setObjectName("btnDanger")
        btn_estop.clicked.connect(self.controller.emergency_stop)

        top_bar.addWidget(self.lbl_arm1_status)
        top_bar.addWidget(self.lbl_arm2_status)
        top_bar.addWidget(self.lbl_cam_status)
        top_bar.addStretch()
        top_bar.addWidget(btn_connect)
        top_bar.addWidget(btn_home)
        top_bar.addWidget(btn_clear_err)
        top_bar.addWidget(btn_show_disp)
        top_bar.addWidget(btn_estop)
        root.addLayout(top_bar)

        # ---- 主体左右分栏：左侧功能 Tab，右侧 3 路 D405 实时预览 ----
        splitter = QSplitter(Qt.Horizontal)

        self.tabs = QTabWidget()
        self.tabs.addTab(self._build_workflow_tab(), "1. 流程控制（审评作业）")
        self.tabs.addTab(self._build_trajectory_tab(), "2. 路径示教与操作绑定")
        self.tabs.addTab(self._build_settings_tab(), "3. 检测规则与系统配置")

        cam_panel = self._build_camera_preview_panel()
        splitter.addWidget(self.tabs)
        splitter.addWidget(cam_panel)
        splitter.setStretchFactor(0, 7)
        splitter.setStretchFactor(1, 3)
        root.addWidget(splitter, 1)

    # ------------------------------------------------------------------
    # Tab 1: UML 流程控制
    # ------------------------------------------------------------------
    def _build_workflow_tab(self) -> QWidget:
        w = QWidget()
        layout = QVBoxLayout(w)

        # 茶样选择组
        grp_sample = QGroupBox("茶样选择与轮次管理")
        hl = QHBoxLayout(grp_sample)
        self.lbl_round = QLabel("当前：第 1 轮")
        self.lbl_round.setStyleSheet("font-weight:bold; color:#1d4ed8;")
        self.cmb_sample = QComboBox()
        self.cmb_sample.setMinimumWidth(180)
        btn_start_sample = QPushButton("开始检测所选茶样")
        btn_start_sample.setObjectName("btnSuccess")
        btn_start_sample.clicked.connect(self._on_start_selected_sample)

        btn_add_sample = QPushButton("+ 新增茶样")
        btn_add_sample.setObjectName("btnSecondary")
        btn_add_sample.clicked.connect(self._on_add_sample)

        btn_new_round = QPushButton("开启新一轮复做")
        btn_new_round.setObjectName("btnWarning")
        btn_new_round.clicked.connect(self._on_new_round)

        hl.addWidget(self.lbl_round)
        hl.addWidget(QLabel("选择茶样："))
        hl.addWidget(self.cmb_sample)
        hl.addWidget(btn_start_sample)
        hl.addWidget(btn_add_sample)
        hl.addStretch()
        hl.addWidget(btn_new_round)
        layout.addWidget(grp_sample)

        # 当前阶段与倒计时
        grp_status = QGroupBox("当前流程状态与倒计时")
        vl_st = QVBoxLayout(grp_status)
        st_row = QHBoxLayout()
        self.lbl_wf_stage = QLabel("当前阶段：就绪 / 选择茶样")
        self.lbl_wf_stage.setStyleSheet("font-size:16px; font-weight:bold; color:#0f766e;")
        self.lbl_wf_countdown = QLabel("倒计时：--:--")
        self.lbl_wf_countdown.setStyleSheet("font-size:16px; font-weight:bold; color:#b45309;")
        self.btn_skip_wait = QPushButton("跳过当前等待（调试/演示）")
        self.btn_skip_wait.setObjectName("btnWarning")
        self.btn_skip_wait.setEnabled(False)
        self.btn_skip_wait.clicked.connect(self.controller.skip_current_wait)
        st_row.addWidget(self.lbl_wf_stage, 2)
        st_row.addWidget(self.lbl_wf_countdown, 1)
        st_row.addWidget(self.btn_skip_wait)
        vl_st.addLayout(st_row)
        layout.addWidget(grp_status)

        # UML 人工确认交互节点
        grp_ops = QGroupBox("流程确认与执行指令（按 UML 流程图顺序引导）")
        vl_ops = QVBoxLayout(grp_ops)

        row1 = QHBoxLayout()
        row1.addWidget(QLabel("步骤 A - 原茶拍摄与确认："))
        self.btn_raw_yes = QPushButton("拍摄原茶 (Yes)")
        self.btn_raw_yes.clicked.connect(lambda: self.controller.answer_capture_raw(True))
        self.btn_raw_no = QPushButton("暂不拍摄 (No)")
        self.btn_raw_no.setObjectName("btnSecondary")
        self.btn_raw_no.clicked.connect(lambda: self.controller.answer_capture_raw(False))
        self.btn_raw_confirm = QPushButton("图像确认通过 (Yes)")
        self.btn_raw_confirm.setObjectName("btnSuccess")
        self.btn_raw_confirm.clicked.connect(lambda: self.controller.answer_confirm_raw(True))
        self.btn_raw_retake = QPushButton("重拍原茶 (No)")
        self.btn_raw_retake.setObjectName("btnWarning")
        self.btn_raw_retake.clicked.connect(lambda: self.controller.answer_confirm_raw(False))
        for b in (self.btn_raw_yes, self.btn_raw_no, self.btn_raw_confirm, self.btn_raw_retake):
            row1.addWidget(b)
        row1.addStretch()
        vl_ops.addLayout(row1)

        row2 = QHBoxLayout()
        row2.addWidget(QLabel("步骤 B - 双臂自动制样："))
        self.btn_feed_yes = QPushButton("确认投茶并执行双臂流程（1号臂识码/投茶/交界 → 2号臂接水/静泡/送观察区）")
        self.btn_feed_yes.setObjectName("btnSuccess")
        self.btn_feed_yes.clicked.connect(lambda: self.controller.answer_feed_tea(True))
        self.btn_feed_wait = QPushButton("暂不投茶 (等待)")
        self.btn_feed_wait.setObjectName("btnSecondary")
        self.btn_feed_wait.clicked.connect(lambda: self.controller.answer_feed_tea(False))
        row2.addWidget(self.btn_feed_yes)
        row2.addWidget(self.btn_feed_wait)
        row2.addStretch()
        vl_ops.addLayout(row2)

        row3 = QHBoxLayout()
        row3.addWidget(QLabel("步骤 C - 成品拍摄与 AI 审评："))
        self.btn_brew_yes = QPushButton("拍摄泡好的茶并显示 (是)")
        self.btn_brew_yes.clicked.connect(lambda: self.controller.answer_capture_brew(True))
        self.btn_brew_retake = QPushButton("重拍成品 (是)")
        self.btn_brew_retake.setObjectName("btnWarning")
        self.btn_brew_retake.clicked.connect(lambda: self.controller.answer_retake_brew(True))
        self.btn_brew_ai = QPushButton("确认成品并调用 AI (DeepSeek) 检测 (否重拍)")
        self.btn_brew_ai.setObjectName("btnSuccess")
        self.btn_brew_ai.clicked.connect(lambda: self.controller.answer_retake_brew(False))
        for b in (self.btn_brew_yes, self.btn_brew_retake, self.btn_brew_ai):
            row3.addWidget(b)
        row3.addStretch()
        vl_ops.addLayout(row3)
        layout.addWidget(grp_ops)

        # 运行日志
        grp_log = QGroupBox("系统运行日志")
        vl_log = QVBoxLayout(grp_log)
        self.txt_log = QPlainTextEdit()
        self.txt_log.setReadOnly(True)
        vl_log.addWidget(self.txt_log)
        layout.addWidget(grp_log, 1)

        return w

    # ------------------------------------------------------------------
    # Tab 2: 路径示教与操作绑定
    # ------------------------------------------------------------------
    def _build_trajectory_tab(self) -> QWidget:
        w = QWidget()
        root = QHBoxLayout(w)

        # --- 左半部分：拖拽示教与录制 ---
        left_col = QVBoxLayout()

        grp_arm = QGroupBox("机械臂拖拽示教与夹爪控制")
        vl_arm = QVBoxLayout(grp_arm)

        sel_row = QHBoxLayout()
        sel_row.addWidget(QLabel("目标机械臂："))
        self.cmb_teach_arm = QComboBox()
        self.cmb_teach_arm.addItem(ArmId.ARM1_RM65.display_name, ArmId.ARM1_RM65.value)
        self.cmb_teach_arm.addItem(ArmId.ARM2_RM75.display_name, ArmId.ARM2_RM75.value)
        sel_row.addWidget(self.cmb_teach_arm)

        self.btn_drag_toggle = QPushButton("开启拖动示教")
        self.btn_drag_toggle.setObjectName("btnWarning")
        self.btn_drag_toggle.clicked.connect(self._on_toggle_drag_teach)
        sel_row.addWidget(self.btn_drag_toggle)

        btn_set_home = QPushButton("设为初始位置")
        btn_set_home.setObjectName("btnSuccess")
        btn_set_home.clicked.connect(self._on_set_home_pos)
        sel_row.addWidget(btn_set_home)

        btn_clr_home = QPushButton("清除初始位")
        btn_clr_home.setObjectName("btnSecondary")
        btn_clr_home.clicked.connect(self._on_clear_home_pos)
        sel_row.addWidget(btn_clr_home)
        vl_arm.addLayout(sel_row)

        self.lbl_joints = QLabel("当前关节角：--")
        self.lbl_joints.setStyleSheet("font-family:monospace; background:#f1f5f9; padding:5px; border-radius:4px;")
        vl_arm.addWidget(self.lbl_joints)

        # 知行夹爪控制与插入
        grip_row = QHBoxLayout()
        grip_row.addWidget(QLabel("知行夹爪："))
        btn_gp_pick = QPushButton("夹紧")
        btn_gp_pick.clicked.connect(self._on_gripper_pick)
        btn_gp_rel = QPushButton("松开")
        btn_gp_rel.clicked.connect(self._on_gripper_release)
        self.spn_gp_pos = QSpinBox()
        self.spn_gp_pos.setRange(0, 1000)
        self.spn_gp_pos.setValue(500)
        btn_gp_pos = QPushButton("设位置")
        btn_gp_pos.setObjectName("btnSecondary")
        btn_gp_pos.clicked.connect(self._on_gripper_set_pos)
        grip_row.addWidget(btn_gp_pick)
        grip_row.addWidget(btn_gp_rel)
        grip_row.addWidget(QLabel("开合度:"))
        grip_row.addWidget(self.spn_gp_pos)
        grip_row.addWidget(btn_gp_pos)
        vl_arm.addLayout(grip_row)
        left_col.addWidget(grp_arm)

        # 模式 1：连续轨迹采样录制
        grp_cont = QGroupBox("录制模式 1：连续轨迹拖拽采样（含夹爪动作插入）")
        vl_c = QVBoxLayout(grp_cont)
        c_row1 = QHBoxLayout()
        c_row1.addWidget(QLabel("采样频率(Hz):"))
        self.spn_rec_hz = QSpinBox()
        self.spn_rec_hz.setRange(5, 50)
        self.spn_rec_hz.setValue(20)
        self.btn_cont_start = QPushButton("开始连续录制")
        self.btn_cont_start.setObjectName("btnSuccess")
        self.btn_cont_start.clicked.connect(self._on_cont_start)
        self.btn_cont_stop = QPushButton("停止并保存")
        self.btn_cont_stop.setObjectName("btnDanger")
        self.btn_cont_stop.setEnabled(False)
        self.btn_cont_stop.clicked.connect(self._on_cont_stop)
        c_row1.addWidget(self.spn_rec_hz)
        c_row1.addWidget(self.btn_cont_start)
        c_row1.addWidget(self.btn_cont_stop)
        vl_c.addLayout(c_row1)

        c_row2 = QHBoxLayout()
        self.edt_cont_name = QLineEdit()
        self.edt_cont_name.setPlaceholderText("输入轨迹名称（如：茶样A_投茶）")
        c_row2.addWidget(QLabel("轨迹名称:"))
        c_row2.addWidget(self.edt_cont_name)
        vl_c.addLayout(c_row2)
        left_col.addWidget(grp_cont)

        # 模式 2：关键路点（Waypoint）逐点录制
        grp_wp = QGroupBox("录制模式 2：关键路点（Waypoint）逐点录制")
        vl_w = QVBoxLayout(grp_wp)
        w_btns = QHBoxLayout()
        btn_wp_add = QPushButton("+ 记录当前路点")
        btn_wp_add.clicked.connect(self._on_wp_add_joint)
        btn_wp_pick = QPushButton("+ 夹爪夹紧")
        btn_wp_pick.setObjectName("btnSecondary")
        btn_wp_pick.clicked.connect(lambda: self._on_wp_add_gripper(StepType.GRIPPER_PICK))
        btn_wp_rel = QPushButton("+ 夹爪松开")
        btn_wp_rel.setObjectName("btnSecondary")
        btn_wp_rel.clicked.connect(lambda: self._on_wp_add_gripper(StepType.GRIPPER_RELEASE))
        self.spn_wp_wait = QDoubleSpinBox()
        self.spn_wp_wait.setRange(0.1, 60.0)
        self.spn_wp_wait.setValue(0.5)
        btn_wp_wait = QPushButton("+ 等待(s)")
        btn_wp_wait.setObjectName("btnSecondary")
        btn_wp_wait.clicked.connect(self._on_wp_add_wait)
        for widget in (btn_wp_add, btn_wp_pick, btn_wp_rel, self.spn_wp_wait, btn_wp_wait):
            w_btns.addWidget(widget)
        vl_w.addLayout(w_btns)

        self.lst_wp_steps = QListWidget()
        self.lst_wp_steps.setMaximumHeight(130)
        vl_w.addWidget(self.lst_wp_steps)

        w_save = QHBoxLayout()
        self.edt_wp_name = QLineEdit()
        self.edt_wp_name.setPlaceholderText("输入路点轨迹名称")
        btn_wp_del = QPushButton("删选中步")
        btn_wp_del.setObjectName("btnSecondary")
        btn_wp_del.clicked.connect(self._on_wp_delete_step)
        btn_wp_clr = QPushButton("清空")
        btn_wp_clr.setObjectName("btnSecondary")
        btn_wp_clr.clicked.connect(self._on_wp_clear)
        btn_wp_save = QPushButton("保存路点轨迹")
        btn_wp_save.setObjectName("btnSuccess")
        btn_wp_save.clicked.connect(self._on_wp_save)
        w_save.addWidget(self.edt_wp_name, 1)
        w_save.addWidget(btn_wp_del)
        w_save.addWidget(btn_wp_clr)
        w_save.addWidget(btn_wp_save)
        vl_w.addLayout(w_save)
        left_col.addWidget(grp_wp)

        # --- 右半部分：轨迹列表 + 操作与路径绑定表 ---
        right_col = QVBoxLayout()

        grp_list = QGroupBox("已保存命名轨迹列表")
        vl_l = QVBoxLayout(grp_list)
        self.tbl_trajs = QTableWidget(0, 4)
        self.tbl_trajs.setHorizontalHeaderLabels(["轨迹名称", "机械臂", "模式", "步数"])
        self.tbl_trajs.horizontalHeader().setSectionResizeMode(QHeaderView.Stretch)
        self.tbl_trajs.setSelectionBehavior(QTableWidget.SelectRows)
        self.tbl_trajs.setEditTriggers(QTableWidget.NoEditTriggers)
        self.tbl_trajs.setMaximumHeight(180)
        vl_l.addWidget(self.tbl_trajs)

        l_btns = QHBoxLayout()
        btn_test_traj = QPushButton("试运行选中轨迹")
        btn_test_traj.setObjectName("btnSuccess")
        btn_test_traj.clicked.connect(self._on_test_selected_traj)
        btn_rename_traj = QPushButton("重命名")
        btn_rename_traj.setObjectName("btnSecondary")
        btn_rename_traj.clicked.connect(self._on_rename_selected_traj)
        btn_del_traj = QPushButton("删除轨迹")
        btn_del_traj.setObjectName("btnDanger")
        btn_del_traj.clicked.connect(self._on_delete_selected_traj)
        btn_demo_traj = QPushButton("一键生成模拟演示路径")
        btn_demo_traj.setObjectName("btnWarning")
        btn_demo_traj.clicked.connect(self._on_create_demo_trajs)
        for b in (btn_test_traj, btn_rename_traj, btn_del_traj, btn_demo_traj):
            l_btns.addWidget(b)
        vl_l.addLayout(l_btns)
        right_col.addWidget(grp_list)

        grp_bind = QGroupBox("业务操作与路径绑定 / 解绑")
        vl_b = QVBoxLayout(grp_bind)
        b_top = QHBoxLayout()
        b_top.addWidget(QLabel("配置对象（茶样范围）："))
        self.cmb_bind_scope = QComboBox()
        self.cmb_bind_scope.currentIndexChanged.connect(self._refresh_binding_table)
        b_top.addWidget(self.cmb_bind_scope)
        b_top.addStretch()
        vl_b.addLayout(b_top)

        self.tbl_bindings = QTableWidget(0, 4)
        self.tbl_bindings.setHorizontalHeaderLabels(["业务操作槽位", "当前绑定路径", "选择路径", "操作"])
        self.tbl_bindings.horizontalHeader().setSectionResizeMode(0, QHeaderView.Stretch)
        self.tbl_bindings.horizontalHeader().setSectionResizeMode(1, QHeaderView.ResizeToContents)
        self.tbl_bindings.horizontalHeader().setSectionResizeMode(2, QHeaderView.Stretch)
        self.tbl_bindings.horizontalHeader().setSectionResizeMode(3, QHeaderView.ResizeToContents)
        self.tbl_bindings.verticalHeader().setVisible(False)
        vl_b.addWidget(self.tbl_bindings, 1)
        right_col.addWidget(grp_bind, 1)

        root.addLayout(left_col, 5)
        root.addLayout(right_col, 6)
        return w

    # ------------------------------------------------------------------
    # Tab 3: 检测规则与系统配置
    # ------------------------------------------------------------------
    def _build_settings_tab(self) -> QWidget:
        scroll = QScrollArea()
        scroll.setWidgetResizable(True)
        container = QWidget()
        root = QVBoxLayout(container)

        # 1. 检测规则配置
        grp_rules = QGroupBox("精制珠茶检测规则（GB/T 23776-2018 & GB/T 14487-2017）")
        vl_r = QVBoxLayout(grp_rules)
        chk_row = QHBoxLayout()
        self.rule_checks: Dict[str, QCheckBox] = {}
        for item in ["形状", "色泽", "整碎", "净度", "汤色", "香气", "滋味", "叶底"]:
            cb = QCheckBox(item)
            self.rule_checks[item] = cb
            chk_row.addWidget(cb)
        vl_r.addLayout(chk_row)

        th_row = QHBoxLayout()
        self.spn_frag_th = QDoubleSpinBox()
        self.spn_frag_th.setRange(0.1, 50.0)
        self.spn_frag_th.setDecimals(1)
        self.spn_de_th = QDoubleSpinBox()
        self.spn_de_th.setRange(0.5, 30.0)
        self.spn_de_th.setDecimals(2)
        self.spn_steep_tol = QSpinBox()
        self.spn_steep_tol.setRange(1, 120)
        th_row.addWidget(QLabel("碎片差值告警(%):"))
        th_row.addWidget(self.spn_frag_th)
        th_row.addWidget(QLabel("汤色 ΔE*ab 告警:"))
        th_row.addWidget(self.spn_de_th)
        th_row.addWidget(QLabel("静泡容差(±秒):"))
        th_row.addWidget(self.spn_steep_tol)
        th_row.addStretch()
        vl_r.addLayout(th_row)

        self.txt_rule_note = QTextEdit()
        self.txt_rule_note.setMaximumHeight(68)
        vl_r.addWidget(self.txt_rule_note)
        root.addWidget(grp_rules)

        # 2. 计时与 DeepSeek AI 配置
        row_mid = QHBoxLayout()

        grp_timer = QGroupBox("等待计时参数")
        fl_t = QFormLayout(grp_timer)
        self.spn_water_s = QSpinBox()
        self.spn_water_s.setRange(1, 600)
        self.spn_steep_s = QSpinBox()
        self.spn_steep_s.setRange(1, 1200)
        fl_t.addRow("取水等待时长 (秒，默认120):", self.spn_water_s)
        fl_t.addRow("静泡等待时长 (秒，默认180):", self.spn_steep_s)
        row_mid.addWidget(grp_timer, 1)

        grp_ai = QGroupBox("DeepSeek AI 审评 API 配置")
        fl_a = QFormLayout(grp_ai)
        self.edt_ai_url = QLineEdit()
        self.edt_ai_key = QLineEdit()
        self.edt_ai_key.setEchoMode(QLineEdit.Password)
        self.edt_ai_key.setPlaceholderText("留空则自动使用本地量化规则降级输出")
        self.edt_ai_model = QLineEdit()
        fl_a.addRow("API Base URL:", self.edt_ai_url)
        fl_a.addRow("API Key:", self.edt_ai_key)
        fl_a.addRow("模型名称:", self.edt_ai_model)
        row_mid.addWidget(grp_ai, 2)
        root.addLayout(row_mid)

        # 3. 双臂与 3 路 D405 相机配置
        row_hw = QHBoxLayout()

        grp_arms = QGroupBox("双臂 TCP 直连配置（睿尔曼 Python SDK）")
        fl_arm = QFormLayout(grp_arms)
        self.edt_arm1_ip = QLineEdit()
        self.edt_arm2_ip = QLineEdit()
        self.spn_arm_speed = QSpinBox()
        self.spn_arm_speed.setRange(5, 80)
        self.chk_arm_mock = QCheckBox("开启机械臂模拟模式（无实机调试）")
        fl_arm.addRow("1号臂 (RM65-6轴) IP:", self.edt_arm1_ip)
        fl_arm.addRow("2号臂 (RM75-7轴) IP:", self.edt_arm2_ip)
        fl_arm.addRow("默认关节速度(%):", self.spn_arm_speed)
        fl_arm.addRow(self.chk_arm_mock)
        row_hw.addWidget(grp_arms, 1)

        grp_cam = QGroupBox("3 路 RealSense D405 摄像头配置（pyrealsense2）")
        fl_cam = QFormLayout(grp_cam)
        btn_scan_d405 = QPushButton("扫描已接入的 D405 设备序列号")
        btn_scan_d405.clicked.connect(self._on_scan_d405)
        fl_cam.addRow(btn_scan_d405)
        self.cmb_raw_sn = QComboBox()
        self.cmb_raw_sn.setEditable(True)
        self.cmb_wrist_sn = QComboBox()
        self.cmb_wrist_sn.setEditable(True)
        self.cmb_brew_sn = QComboBox()
        self.cmb_brew_sn.setEditable(True)
        self.chk_lock_exp = QCheckBox("锁定手动曝光 (μs)")
        self.spn_exp_val = QSpinBox()
        self.spn_exp_val.setRange(100, 100000)
        self.spn_exp_val.setSingleStep(500)
        self.chk_lock_wb = QCheckBox("锁定手动白平衡 (K)")
        self.spn_wb_val = QSpinBox()
        self.spn_wb_val.setRange(2800, 6500)
        self.spn_wb_val.setSingleStep(100)
        self.chk_cam_mock = QCheckBox("开启摄像头模拟模式（无实机调试）")
        fl_cam.addRow("原料摄像头 SN:", self.cmb_raw_sn)
        fl_cam.addRow("腕部识码相机 SN:", self.cmb_wrist_sn)
        fl_cam.addRow("成品摄像头 SN:", self.cmb_brew_sn)
        exp_h = QHBoxLayout()
        exp_h.addWidget(self.chk_lock_exp)
        exp_h.addWidget(self.spn_exp_val)
        fl_cam.addRow(exp_h)
        wb_h = QHBoxLayout()
        wb_h.addWidget(self.chk_lock_wb)
        wb_h.addWidget(self.spn_wb_val)
        fl_cam.addRow(wb_h)
        fl_cam.addRow(self.chk_cam_mock)
        row_hw.addWidget(grp_cam, 1)
        root.addLayout(row_hw)

        btn_save_cfg = QPushButton("保存并立即应用所有配置")
        btn_save_cfg.setObjectName("btnSuccess")
        btn_save_cfg.setMinimumHeight(38)
        btn_save_cfg.clicked.connect(self._on_save_settings)
        root.addWidget(btn_save_cfg)
        root.addStretch()

        scroll.setWidget(container)
        return scroll

    # ------------------------------------------------------------------
    # 右侧：3 路 D405 实时预览面板
    # ------------------------------------------------------------------
    def _build_camera_preview_panel(self) -> QWidget:
        panel = QWidget()
        vl = QVBoxLayout(panel)
        vl.setContentsMargins(4, 0, 0, 0)
        vl.setSpacing(6)

        self.preview_labels: Dict[CameraRole, QLabel] = {}
        for role in (CameraRole.RAW, CameraRole.WRIST, CameraRole.BREW):
            grp = QGroupBox(role.display_name)
            g_l = QVBoxLayout(grp)
            lbl = QLabel("等待画面...")
            lbl.setAlignment(Qt.AlignCenter)
            lbl.setMinimumSize(300, 185)
            lbl.setStyleSheet("background:#111827; color:#9ca3af; border-radius:4px;")
            g_l.addWidget(lbl, 1)
            self.preview_labels[role] = lbl

            if role == CameraRole.WRIST:
                wrist_bar = QHBoxLayout()
                self.lbl_wrist_code = QLabel("实时识码：未检出")
                self.lbl_wrist_code.setStyleSheet("color:#047857; font-weight:bold;")
                btn_snap = QPushButton("手动拍照留存")
                btn_snap.setObjectName("btnSecondary")
                btn_snap.clicked.connect(self._on_manual_wrist_snapshot)
                wrist_bar.addWidget(self.lbl_wrist_code, 1)
                wrist_bar.addWidget(btn_snap)
                g_l.addLayout(wrist_bar)

            vl.addWidget(grp, 1)
        return panel

    # ==================================================================
    # 信号连接与刷新逻辑
    # ==================================================================
    def _connect_signals(self) -> None:
        self.controller.stage_changed.connect(self._on_stage_changed)
        self.controller.countdown_updated.connect(self._on_countdown_updated)
        self.controller.log_message.connect(self._append_log)
        self.controller.error_occurred.connect(self._on_error)
        self.controller.records_updated.connect(self._refresh_sample_combos)
        self.controller.barcode_detected.connect(lambda code: self.lbl_wrist_code.setText(f"实时识码：{code}"))

    def _append_log(self, text: str) -> None:
        self.txt_log.appendPlainText(text)

    def _on_error(self, msg: str) -> None:
        QMessageBox.warning(self, "操作提示", msg)

    def _on_stage_changed(self, stage_val: str, stage_name: str) -> None:
        stage = WorkflowStage(stage_val)
        self.lbl_wf_stage.setText(f"当前阶段：{stage_name}")
        self.lbl_round.setText(f"当前：第 {self.controller.round_no} 轮")
        if stage not in (WorkflowStage.WAIT_WATER, WorkflowStage.WAIT_STEEP):
            self.lbl_wf_countdown.setText("倒计时：--:--")
        self._update_workflow_buttons(stage)

    def _update_workflow_buttons(self, stage: WorkflowStage) -> None:
        self.btn_raw_yes.setEnabled(stage in (WorkflowStage.IDLE, WorkflowStage.ASK_RAW_CAPTURE))
        self.btn_raw_no.setEnabled(stage == WorkflowStage.ASK_RAW_CAPTURE)
        self.btn_raw_confirm.setEnabled(stage == WorkflowStage.CONFIRM_RAW_IMAGE)
        self.btn_raw_retake.setEnabled(stage == WorkflowStage.CONFIRM_RAW_IMAGE)
        self.btn_feed_yes.setEnabled(stage == WorkflowStage.ASK_FEED_TEA)
        self.btn_feed_wait.setEnabled(stage == WorkflowStage.ASK_FEED_TEA)
        self.btn_skip_wait.setEnabled(stage in (WorkflowStage.WAIT_WATER, WorkflowStage.WAIT_STEEP))
        self.btn_brew_yes.setEnabled(stage == WorkflowStage.ASK_BREW_CAPTURE)
        self.btn_brew_retake.setEnabled(stage == WorkflowStage.CONFIRM_BREW_IMAGE)
        self.btn_brew_ai.setEnabled(stage == WorkflowStage.CONFIRM_BREW_IMAGE)

    def _on_countdown_updated(self, label: str, remain: int, _total: int) -> None:
        m, s = divmod(max(0, remain), 60)
        self.lbl_wf_countdown.setText(f"{label}：{m:02d}:{s:02d}")

    def _on_ui_tick(self) -> None:
        # 1. 更新顶部硬件状态
        a1 = self.arm_mgr.get_arm(ArmId.ARM1_RM65)
        a2 = self.arm_mgr.get_arm(ArmId.ARM2_RM75)
        mode_tag = "[模拟]" if self.config_mgr.config.arm.mock_mode else "[实机]"
        self.lbl_arm1_status.setText(f"1号臂 RM65{mode_tag}: {'已连接' if a1.is_connected else '未连接'}")
        self.lbl_arm2_status.setText(f"2号臂 RM75{mode_tag}: {'已连接' if a2.is_connected else '未连接'}")
        cam_ok = sum(1 for r in CameraRole if self.cam_mgr.get_status(r)[0])
        self.lbl_cam_status.setText(f"D405相机: {cam_ok}/3 在线")

        # 2. 更新示教页当前关节角
        arm_id = ArmId(self.cmb_teach_arm.currentData())
        drv = self.arm_mgr.get_arm(arm_id)
        ok, joints = drv.get_joint_degrees()
        if ok:
            self.lbl_joints.setText(f"{arm_id.display_name} 关节角: " + ", ".join(f"{j:.2f}°" for j in joints))
        else:
            self.lbl_joints.setText(f"{arm_id.display_name} 关节角: 未连接")
        self.btn_drag_toggle.setText("关闭拖动示教" if drv.is_drag_teaching else "开启拖动示教")

        # 3. 更新三路 D405 实时画面（腕部自动叠加 QR/条码检测）
        for role, lbl in self.preview_labels.items():
            frame = self.cam_mgr.get_frame(role)
            if frame is None:
                continue
            if role == CameraRole.WRIST:
                dets, frame = self.scanner.scan(frame, draw=True)
                if dets and dets[0].data != self._last_wrist_code:
                    self._last_wrist_code = dets[0].data
                    self.lbl_wrist_code.setText(f"实时识码：{self._last_wrist_code}")
            pix = bgr_to_qpixmap(frame, lbl.width() - 6, lbl.height() - 6)
            if not pix.isNull():
                lbl.setPixmap(pix)

    # ==================================================================
    # 顶部与流程按钮事件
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

    def _on_new_round(self) -> None:
        reply = QMessageBox.question(self, "开启新一轮复做", "确认归档当前轮次记录并开启新一轮复做？")
        if reply == QMessageBox.Yes:
            self.controller.start_new_round()

    def _on_manual_wrist_snapshot(self) -> None:
        ts = time.strftime("%Y%m%d_%H%M%S")
        path = self.config_mgr.captures_dir / f"wrist_manual_{ts}.png"
        ok, msg, _ = self.cam_mgr.capture_image(CameraRole.WRIST, path)
        self._append_log(msg)
        if not ok:
            QMessageBox.warning(self, "拍照失败", msg)

    # ==================================================================
    # Tab 2: 路径示教与绑定事件
    # ==================================================================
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
        ok, msg = self.traj_mgr.record_home_position(self._current_teach_arm_id())
        self._append_log(msg)
        if ok:
            self._refresh_trajectory_list()
            self._refresh_binding_table()
        else:
            QMessageBox.warning(self, "设置初始位", msg)

    def _on_clear_home_pos(self) -> None:
        ok, msg = self.traj_mgr.clear_home_position(self._current_teach_arm_id())
        self._append_log(msg)
        self._refresh_binding_table()

    def _on_gripper_pick(self) -> None:
        arm_id = self._current_teach_arm_id()
        cfg = self.config_mgr.config.arm
        ok, msg = self.arm_mgr.get_arm(arm_id).gripper_pick(cfg.gripper_speed, cfg.gripper_force, block=False)
        self._append_log(msg)
        if ok and self.traj_mgr.is_continuous_recording:
            _, imsg = self.traj_mgr.insert_recording_step(
                TrajectoryStep(StepType.GRIPPER_PICK.value, speed=cfg.gripper_speed, force=cfg.gripper_force, note="夹紧")
            )
            self._append_log(imsg)

    def _on_gripper_release(self) -> None:
        arm_id = self._current_teach_arm_id()
        cfg = self.config_mgr.config.arm
        ok, msg = self.arm_mgr.get_arm(arm_id).gripper_release(cfg.gripper_speed, block=False)
        self._append_log(msg)
        if ok and self.traj_mgr.is_continuous_recording:
            _, imsg = self.traj_mgr.insert_recording_step(
                TrajectoryStep(StepType.GRIPPER_RELEASE.value, speed=cfg.gripper_speed, note="松开")
            )
            self._append_log(imsg)

    def _on_gripper_set_pos(self) -> None:
        arm_id = self._current_teach_arm_id()
        pos = self.spn_gp_pos.value()
        ok, msg = self.arm_mgr.get_arm(arm_id).gripper_set_position(pos, block=False)
        self._append_log(msg)
        if ok and self.traj_mgr.is_continuous_recording:
            _, imsg = self.traj_mgr.insert_recording_step(
                TrajectoryStep(StepType.GRIPPER_POS.value, position=pos, note=f"夹爪位置{pos}")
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

    def _on_wp_add_joint(self) -> None:
        arm_id = self._current_teach_arm_id()
        ok, joints = self.arm_mgr.get_arm(arm_id).get_joint_degrees()
        if not ok:
            QMessageBox.warning(self, "记录路点", f"无法读取 {arm_id.display_name} 关节角，请先连接机械臂")
            return
        step = TrajectoryStep(
            step_type=StepType.JOINT_MOVE.value,
            joints=joints,
            speed=self.config_mgr.config.arm.default_speed,
            note=f"路点{len(self._wp_steps) + 1}",
        )
        self._wp_steps.append(step)
        self.lst_wp_steps.addItem(f"[{len(self._wp_steps)}] 关节路点: {[round(j, 1) for j in joints]}")

    def _on_wp_add_gripper(self, st: StepType) -> None:
        cfg = self.config_mgr.config.arm
        step = TrajectoryStep(step_type=st.value, speed=cfg.gripper_speed, force=cfg.gripper_force)
        self._wp_steps.append(step)
        label = "知行夹爪-夹紧" if st == StepType.GRIPPER_PICK else "知行夹爪-松开"
        self.lst_wp_steps.addItem(f"[{len(self._wp_steps)}] {label}")

    def _on_wp_add_wait(self) -> None:
        sec = round(self.spn_wp_wait.value(), 2)
        self._wp_steps.append(TrajectoryStep(step_type=StepType.WAIT.value, duration=sec))
        self.lst_wp_steps.addItem(f"[{len(self._wp_steps)}] 等待 {sec} 秒")

    def _on_wp_delete_step(self) -> None:
        row = self.lst_wp_steps.currentRow()
        if 0 <= row < len(self._wp_steps):
            self._wp_steps.pop(row)
            self.lst_wp_steps.takeItem(row)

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
        traj = Trajectory(
            name=name,
            arm_id=arm_id.value,
            dof=arm_id.dof,
            mode=TrajectoryMode.WAYPOINT.value,
            steps=list(self._wp_steps),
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

    def _refresh_trajectory_list(self) -> None:
        trajs = self.traj_mgr.list_trajectories()
        self.tbl_trajs.setRowCount(len(trajs))
        for r, t in enumerate(trajs):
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
        QMessageBox.information(self, "模拟演示路径", msg)

    def _refresh_binding_table(self) -> None:
        scope = self.cmb_bind_scope.currentData() or TrajectoryManager.GLOBAL_KEY
        slots = list(OperationSlot)
        self.tbl_bindings.setRowCount(len(slots))

        for row, slot in enumerate(slots):
            self.tbl_bindings.setItem(row, 0, QTableWidgetItem(slot.display_name))

            direct = self.traj_mgr.get_direct_binding(slot, scope)
            resolved = self.traj_mgr.resolve_binding(slot, scope)
            if direct:
                bound_txt = direct
            elif resolved and scope != TrajectoryManager.GLOBAL_KEY:
                bound_txt = f"(继承全局) {resolved.name}"
            else:
                bound_txt = "未绑定"
            b_item = QTableWidgetItem(bound_txt)
            b_item.setTextAlignment(Qt.AlignCenter)
            self.tbl_bindings.setItem(row, 1, b_item)

            # 同型号机械臂的可选轨迹下拉框
            cmb = QComboBox()
            for t in self.traj_mgr.list_trajectories(arm_id=slot.arm_id):
                cmb.addItem(t.name, t.name)
            if direct:
                idx = cmb.findData(direct)
                if idx >= 0:
                    cmb.setCurrentIndex(idx)
            self.tbl_bindings.setCellWidget(row, 2, cmb)

            # 绑定 / 解绑按钮
            btn_box = QWidget()
            hl = QHBoxLayout(btn_box)
            hl.setContentsMargins(2, 2, 2, 2)
            hl.setSpacing(4)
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

    # ==================================================================
    # Tab 3: 系统配置事件
    # ==================================================================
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

        self.cmb_raw_sn.setEditText(cfg.camera.raw_serial)
        self.cmb_wrist_sn.setEditText(cfg.camera.wrist_serial)
        self.cmb_brew_sn.setEditText(cfg.camera.brew_serial)
        self.chk_lock_exp.setChecked(cfg.camera.lock_exposure)
        self.spn_exp_val.setValue(cfg.camera.exposure_value)
        self.chk_lock_wb.setChecked(cfg.camera.lock_white_balance)
        self.spn_wb_val.setValue(cfg.camera.white_balance_value)
        self.chk_cam_mock.setChecked(cfg.camera.mock_mode)

    def _on_scan_d405(self) -> None:
        devs = list_connected_d405_devices()
        if not devs:
            QMessageBox.information(self, "扫描 D405", "未检测到已接入的 RealSense D405 设备（请检查 USB 3.0 连接）。")
            return
        for cmb in (self.cmb_raw_sn, self.cmb_wrist_sn, self.cmb_brew_sn):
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

        cfg.camera.raw_serial = self.cmb_raw_sn.currentText().strip()
        cfg.camera.wrist_serial = self.cmb_wrist_sn.currentText().strip()
        cfg.camera.brew_serial = self.cmb_brew_sn.currentText().strip()
        cfg.camera.lock_exposure = self.chk_lock_exp.isChecked()
        cfg.camera.exposure_value = int(self.spn_exp_val.value())
        cfg.camera.lock_white_balance = self.chk_lock_wb.isChecked()
        cfg.camera.white_balance_value = int(self.spn_wb_val.value())
        cfg.camera.mock_mode = self.chk_cam_mock.isChecked()

        self.config_mgr.save(cfg)
        self.controller.reviewer.update_config(cfg.ai, cfg.rules)
        if arm_changed:
            self.arm_mgr.reconfigure(cfg.arm)
        self.cam_mgr.reconfigure(cfg.camera)

        self._append_log("✓ 已保存并应用全部系统配置。")
        QMessageBox.information(self, "配置已保存", "规则、计时、AI、双臂与 3 路 D405 摄像头配置已保存并生效。")

    def closeEvent(self, event) -> None:
        self._ui_timer.stop()
        self.cam_mgr.stop_all()
        self.arm_mgr.disconnect_all()
        self.display_win.close()
        super().closeEvent(event)
