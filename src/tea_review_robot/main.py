"""珠茶智能辅助审评机器人系统主入口：同时启动控制 UI 与显示 UI（支持双屏自动分配）。"""

from __future__ import annotations

import sys
from qtpy.QtCore import Qt
from qtpy.QtGui import QFont
from qtpy.QtWidgets import QApplication

from tea_review_robot.ai.deepseek_reviewer import DeepSeekReviewer
from tea_review_robot.config.settings import ConfigManager
from tea_review_robot.robot.arm_driver import DualArmManager
from tea_review_robot.robot.trajectory_manager import TrajectoryManager
from tea_review_robot.ui.control_window import ControlWindow
from tea_review_robot.ui.display_window import DisplayWindow
from tea_review_robot.vision.barcode_scanner import BarcodeScanner
from tea_review_robot.vision.camera_manager import CameraManager
from tea_review_robot.workflow.controller import WorkflowController


def run_app() -> int:
    if hasattr(Qt, "AA_EnableHighDpiScaling"):
        QApplication.setAttribute(Qt.AA_EnableHighDpiScaling, True)
    if hasattr(Qt, "AA_UseHighDpiPixmaps"):
        QApplication.setAttribute(Qt.AA_UseHighDpiPixmaps, True)
    app = QApplication(sys.argv)
    app.setApplicationName("珠茶智能辅助审评机器人系统")
    # 强制全局使用锐利现代无衬线字体，避免 Windows PyQt5 子控件回退到锯齿宋体
    app_font = QFont("Microsoft YaHei UI", 10)
    app_font.setStyleStrategy(QFont.PreferAntialias)
    app.setFont(app_font)

    config_mgr = ConfigManager()
    arm_mgr = DualArmManager(config_mgr.config.arm)
    traj_mgr = TrajectoryManager(arm_mgr, config_mgr.trajectories_path, config_mgr.bindings_path)
    cam_mgr = CameraManager(config_mgr.config.camera)
    scanner = BarcodeScanner()
    reviewer = DeepSeekReviewer(config_mgr.config.ai, config_mgr.config.rules)

    controller = WorkflowController(
        config_mgr=config_mgr,
        arm_mgr=arm_mgr,
        traj_mgr=traj_mgr,
        cam_mgr=cam_mgr,
        scanner=scanner,
        reviewer=reviewer,
    )

    # 启动 3 路 D405 相机采集线程
    cam_mgr.start_all()

    # 自动尝试连接双臂（连接不会触发机械臂运动）
    connect_results = arm_mgr.connect_all()

    # 创建双窗口：显示 UI + 控制 UI
    display_win = DisplayWindow(controller=controller, cam_mgr=cam_mgr, scanner=scanner)
    control_win = ControlWindow(
        config_mgr=config_mgr,
        arm_mgr=arm_mgr,
        traj_mgr=traj_mgr,
        cam_mgr=cam_mgr,
        scanner=scanner,
        controller=controller,
        display_win=display_win,
    )
    for _arm_id, (_ok, msg) in connect_results.items():
        control_win._append_log(msg)

    # 若检测到多显示器（扩展屏/智慧屏），自动将显示 UI 移动到副屏
    screens = app.screens()
    if len(screens) >= 2:
        geo = screens[1].availableGeometry()
        display_win.move(geo.x(), geo.y())
        display_win.resize(geo.width(), geo.height())

    display_win.show()
    control_win.show()

    return app.exec_()


if __name__ == "__main__":
    sys.exit(run_app())
